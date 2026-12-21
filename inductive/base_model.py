import torch
import numpy as np
import time

from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from transductive.models import MoKGR_trans
from transductive.utils import cal_ranks
from utils import cal_performance
import logging
from tqdm import tqdm

class BaseModel(object):
    def __init__(self, args, loader):
        self.current_epoch = 0

        self.logger = logging.getLogger('BaseModelLogger')
        self.logger.setLevel(logging.INFO)
        self.model = MoKGR_trans(args, loader)
        self.model.cuda()

        self.loader = loader
        self.n_ent = loader.n_ent
        self.n_ent_ind = loader.n_ent_ind
        self.n_batch = args.n_batch

        self.n_train = loader.n_train
        self.n_valid = loader.n_valid
        self.n_test  = loader.n_test
        self.n_layer = args.n_layer
        self.args = args
        if not self.logger.handlers:
            fh = logging.FileHandler(args.log_file)
            fh.setLevel(logging.INFO)
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            fh.setFormatter(formatter)
            ch.setFormatter(formatter)
            self.logger.addHandler(fh)
            self.logger.addHandler(ch)
        self.logger.info('Model initialization is complete.')
        self.optimizer = Adam(self.model.parameters(), lr=args.lr, weight_decay=args.lamb)
        self.scheduler = ExponentialLR(self.optimizer, args.decay_rate)
        self.t_time = 0
        self.lambda_importance = args.lambda_importance
        self.lambda_load = args.lambda_load

    def train_batch(self):
        self.current_epoch += 1
        epoch_loss = 0

        batch_size = self.n_batch
        n_batch = self.loader.n_train // batch_size + (self.loader.n_train % batch_size > 0)

        t_time = time.time()
        self.model.train()
        for i in tqdm(range(n_batch), desc="Training Epoch Progress", unit="batch", disable=None):
            start = i * batch_size
            end = min(self.loader.n_train, (i+1)*batch_size)
            batch_idx = np.arange(start, end)
            triple = self.loader.get_batch(batch_idx)

            self.model.zero_grad()
            scores, G_full, Q, pruning_loss = self.model(triple[:,0], triple[:,1])

            targets = torch.as_tensor(triple[:, 2], device=scores.device)
            # Calculating L_importance and L_load
            L_importance = self.model.moe_for_hops.compute_importance_loss(G_full)
            L_load = self.model.moe_for_hops.compute_load_loss(Q, G_full)
            loss = torch.nn.functional.cross_entropy(scores, targets, reduction="sum")
            total_loss = loss + self.lambda_importance * (L_importance + pruning_loss) + self.lambda_load * L_load
            total_loss.backward()
            # avoid NaN
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10., error_if_nonfinite=True)
            self.optimizer.step()
            epoch_loss += loss.detach()
        self.scheduler.step()
        self.t_time += time.time() - t_time

        self.loader.shuffle_train()
        return epoch_loss.item() / self.n_train

    @torch.inference_mode()
    def evaluate(self, test=False):
        batch_size = self.n_batch

        # Validation
        n_data = 0 if test else self.n_valid
        n_batch = n_data // batch_size + (n_data % batch_size > 0)
        ranking = []
        masks = []
        self.model.eval()
        for i in tqdm(range(n_batch), desc="Validation Progress", unit="batch", disable=None):
            start = i * batch_size
            end = min(n_data, (i+1)*batch_size)
            batch_idx = np.arange(start, end)
            subs, rels, objs = self.loader.get_batch(batch_idx, data='valid')
            scores = self.model(subs, rels, 'transductive').cpu().numpy()  # 使用 'transductive' 模式
            filters = []
            for j in range(len(subs)):
                filt = self.loader.val_filters[(subs[j], rels[j])]
                filt_1hot = np.zeros((self.n_ent, ))  # 使用 self.n_ent
                filt_1hot[np.array(filt)] = 1
                filters.append(filt_1hot)
                masks += [self.n_ent - len(filt)] * int(objs[j].sum())
            filters = np.array(filters)
            ranks = cal_ranks(scores, objs, filters)
            ranking += ranks
        ranking = np.array(ranking)
        if not test:
            return self.report("VALID", ranking, masks)

        # Test
        n_data = self.n_test
        n_batch = n_data // batch_size + (n_data % batch_size > 0)
        ranking = []
        masks = []
        self.model.eval()
        for i in tqdm(range(n_batch), desc="Test Progress", unit="batch", disable=None):
            start = i*batch_size
            end = min(n_data, (i+1)*batch_size)
            batch_idx = np.arange(start, end)
            subs, rels, objs = self.loader.get_batch(batch_idx, data='test')
            scores = self.model(subs, rels, mode='inductive').cpu().numpy()
            filters = []
            for j in range(len(subs)):
                filt = self.loader.tst_filters[(subs[j], rels[j])]
                filt_1hot = np.zeros((self.n_ent_ind, ))  # using n_ent_ind
                filt_1hot[np.array(filt)] = 1
                filters.append(filt_1hot)
                masks += [self.n_ent_ind - len(filt)] * int(objs[j].sum())
            filters = np.array(filters)
            ranks = cal_ranks(scores, objs, filters)
            ranking += ranks
        ranking = np.array(ranking)
        return self.report("TEST", ranking, masks)

    def report(self, split, ranking, masks):
        mrr, mr, h1, h3, h10, h1050 = cal_performance(ranking, masks)
        out_str = (f'[Epoch {self.current_epoch}] [{split}] MRR: {mrr:.6f} H@1: {h1:.6f} '
                   f'H@10: {h10:.6f} H@10@50: {h1050:.6f} n={len(ranking)}')
        self.logger.info(out_str)
        return mrr, out_str
