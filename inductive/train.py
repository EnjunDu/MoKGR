import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from load_data import DataLoader
from base_model import BaseModel

parser = argparse.ArgumentParser(description="Parser for MoKGR")
parser.add_argument('--data_path', type=str, default='./data/WN18RR_v2')
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--message', choices=['add', 'mul', 'query'], default='add')
# gate
parser.add_argument('--filter_known', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--relation_context', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--resample', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--active_gate', action='store_true')
parser.add_argument('--epoch', type=int, default=75)
parser.add_argument('--patience', type=int, default=12)
parser.add_argument('--eval_every', type=int, default=1)
parser.add_argument('--checkpoint', type=str)
evaluation = parser.add_mutually_exclusive_group()
evaluation.add_argument('--test', action='store_true')
evaluation.add_argument('--validate', action='store_true')
parser.add_argument('--tau', type=float, default=1.0)
parser.add_argument('--gate_threshold', type=float, default=0, help='the less the value, the more the layers to be continued')
# PPR
parser.add_argument('--sampling_percentage', type=float, default=1, help='The proportion of sub-images retained by PPR')
parser.add_argument('--PPR_alpha',type=float, default=0.85)
parser.add_argument('--max_iter', type=int, default=100)
parser.add_argument('--pruning_temperature', type=float, default=1, help='temperature of Softmax, The smaller the value, the sharper the distribution.')
parser.add_argument('--lambda_noise_pruning', type=float, default=0)
parser.add_argument('--lr', type=float, default=0.0021)
parser.add_argument('--decay_rate', type=float, default=0.9968)
parser.add_argument('--lamb', type=float, default=0.000018)
parser.add_argument('--hidden_dim', type=int, default=64)
parser.add_argument('--init_dim', type=int, default=64)
parser.add_argument('--attn_dim', type=int, default=3)
parser.add_argument('--n_layer', type=int, default=7)
parser.add_argument('--n_batch', type=int, default=20)
parser.add_argument('--dropout', type=float, default=0.4237)
parser.add_argument('--act', type=str, default='relu')
parser.add_argument('--topk', type=int, default=100)
parser.add_argument('--increase', type=bool, default=True)
parser.add_argument('--max_hop', type=int, default=8)
parser.add_argument('--min_hop', type=int, default=2)
parser.add_argument('--num_experts', type=int, default=5)
parser.add_argument('--lambda_importance', type=float, default=0.001)
parser.add_argument('--lambda_load', type=float, default=0.0001)
parser.add_argument('--lambda_noise', type=float, default=1.0)
parser.add_argument('--temperature', type=float, default=1.0)
parser.add_argument('--K_source', type=int, default=1000)
parser.add_argument('--K_min', type=int, default=750)
parser.add_argument('--K_max', type=int, default=1275)
parser.add_argument('--l_inflection', type=int, default=3)
parser.add_argument('--a', type=float, default=3.5)
parser.add_argument('--num_pruning_experts', type=int, default=2)
parser.add_argument('--log_file', type=str, default='train.log')


def run_model(opts):
    np.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    torch.cuda.set_device(opts.gpu)
    opts.n_layer = opts.max_hop
    if min(opts.epoch, opts.n_batch, opts.eval_every) < 1:
        parser.error("Batch size, validation interval and epochs must be positive")
    opts.hop_temperature = opts.temperature
    loader = DataLoader(os.path.normpath(opts.data_path), n_batch=opts.n_batch,
                        resample=opts.resample and not (opts.test or opts.validate))
    opts.n_ent, opts.n_rel = loader.n_ent, loader.n_rel
    checkpoint = opts.checkpoint or Path(opts.data_path).name + '_best.pt'
    if opts.test or opts.validate:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (state['config']['n_ent'], state['config']['n_rel']) != (opts.n_ent, opts.n_rel):
            raise ValueError('Checkpoint and dataset do not match')
        model = BaseModel(argparse.Namespace(**state['config']), loader)
        model.model.load_state_dict(state['model'])
        model.current_epoch = state['epoch']
        model.evaluate(test=opts.test)
        return
    model = BaseModel(opts, loader)
    best_mrr, stale = -1, 0
    for epoch in range(1, opts.epoch + 1):
        loss = model.train_batch()
        print(f'Epoch {epoch} loss={loss:.6f}')
        if epoch % opts.eval_every and epoch < opts.epoch:
            continue
        mrr, _ = model.evaluate()
        if mrr > best_mrr:
            best_mrr, stale = mrr, 0
            torch.save(dict(model=model.model.state_dict(), epoch=epoch, mrr=float(mrr),
                            config=vars(opts)), checkpoint + '.tmp')
            os.replace(checkpoint + '.tmp', checkpoint)
        else:
            stale += 1
            if opts.patience > 0 and stale >= opts.patience:
                break
    print(f'Best validation MRR {best_mrr:.6f}')


if __name__ == '__main__':
    dataset = Path(parser.parse_known_args()[0].data_path).name
    if dataset in ('WN18RR_v1', 'WN18RR_v2'):
        parser.set_defaults(n_batch=64, min_hop=2, max_hop=7, num_experts=4,
                            K_source=120, K_min=120, K_max=200, attn_dim=16,
                            dropout=0.15, lr=0.003, lambda_noise=0.15, message='query',
                            epoch=60 if dataset == 'WN18RR_v1' else 56,
                            patience=9, eval_every=2, filter_known=True, resample=True)
    run_model(parser.parse_args())
