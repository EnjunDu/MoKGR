import argparse
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def vocabulary_id(directory):
    digest = hashlib.sha256()
    for filename in ('entities.txt', 'relations.txt'):
        for name in (Path(directory) / filename).read_text().splitlines():
            digest.update(name.strip().encode() + b'\0')
    return digest.hexdigest()


class SemanticScorer(nn.Module):
    def combine(self, paths, heads, relations, weights):
        scores = self(heads, relations)
        if not torch.is_tensor(weights):
            return torch.lerp(paths, scores, weights)
        if weights.ndim == 1:
            return torch.lerp(paths, scores, weights[relations, None])
        weight, temperature = weights[relations].split(1, dim=-1)
        scale = temperature.clamp_min(1.)
        probabilities = torch.lerp((paths / scale).softmax(-1), (scores / scale).softmax(-1), weight)
        return torch.where(temperature > 0, probabilities, torch.lerp(paths, scores, weight))


class SemanticEnsemble(SemanticScorer):
    def __init__(self, experts):
        super().__init__()
        self.experts = nn.ModuleList(experts)

    def forward(self, heads, relations):
        scores = self.experts[0](heads, relations)
        for i in range(1, len(self.experts)):
            scores = scores + self.experts[i](heads, relations)
        return scores / len(self.experts)


class SemanticExpert(SemanticScorer):
    def __init__(self, n_ent, n_rel, rank, dropout=0., reciprocal=0., target_bias=False):
        super().__init__()
        self.entities = nn.Embedding(n_ent, 2 * rank)
        self.relations = nn.Embedding(2 * n_rel, 2 * rank)
        self.dropout = nn.Dropout(dropout)
        self.reciprocal = reciprocal
        nn.init.normal_(self.entities.weight, std=0.001)
        nn.init.normal_(self.relations.weight, std=0.001)
        self.target = nn.Embedding(2 * n_rel, 2 * rank) if target_bias else None
        if self.target is not None:
            nn.init.zeros_(self.target.weight)

    def forward(self, heads, relations):
        a, b = self.entities(heads).chunk(2, dim=-1)
        c, d = self.relations(relations).chunk(2, dim=-1)
        if self.reciprocal:
            size = self.relations.num_embeddings
            opposite = (relations + size // 2) % size
            u, v = self.relations(opposite).chunk(2, dim=-1)
            c = torch.lerp(c, u, self.reciprocal)
            d = torch.lerp(d, -v, self.reciprocal)
        query = torch.cat((a * c - b * d, a * d + b * c), dim=-1)
        if self.target is not None:
            query = query + self.target(relations)
        return F.linear(self.dropout(query), self.entities.weight)

    def loss(self, batch, regularization):
        h, r, t = batch.unbind(1)
        loss = F.cross_entropy(self(h, r), t)
        if self.target is not None:
            loss = loss + regularization * self.target(r).square().sum() / len(batch)
        for embedding in (self.entities(h), self.relations(r), self.entities(t)):
            real, imag = embedding.chunk(2, dim=-1)
            norm = (real.square() + imag.square()).pow(1.5)
            loss = loss + regularization * norm.sum() / len(batch)
        return loss

    @staticmethod
    def read(paths):
        states = []
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        for path in paths:
            state = torch.load(path, map_location='cpu', weights_only=True)
            semantic = state.get('semantic', state)
            states.extend(semantic if isinstance(semantic, list) else [semantic])
        return states[0] if len(states) == 1 else states

    @classmethod
    def load(cls, path, loader):
        return cls.from_state(cls.read(path), loader)

    @classmethod
    def from_state(cls, state, loader):
        if isinstance(state, list):
            return SemanticEnsemble([cls.from_state(item, loader) for item in state]).eval()
        if state['vocabulary'] != vocabulary_id(loader.task_dir):
            raise ValueError('Incompatible entity or relation vocabulary')
        cfg = state.get('config', {})
        expert = cls(loader.n_ent, loader.n_rel, state['rank'],
                     cfg.get('dropout', 0.), cfg.get('reciprocal', 0.), cfg.get('target_bias', False))
        expert.load_state_dict(state['model'])
        return expert.cuda().eval()


def reciprocal_ranks(scores, rows, cols, exclude, known, batch_size):
    targets = scores[rows, cols]
    scores[exclude, known] = -torch.inf
    for offset in range(0, len(rows), batch_size):
        sel = slice(offset, offset + batch_size)
        candidates = scores[rows[sel]]
        pos = targets[sel, None]
        rank = 1 + (candidates > pos).sum(1) + (candidates == pos).sum(1) * 0.5
        yield rank.double().reciprocal()


def select_weights(folds, weights):
    def choose(totals, prior):
        pooled = totals.sum(axis=0)
        if prior is None:
            return np.full(len(totals), pooled.argmax(), dtype=np.int64)
        return (totals + prior * pooled).argmax(axis=1)

    full = folds.sum(axis=0)
    priors = (None, .1, .01, .001)
    values = []
    for prior in priors:
        total = 0.
        for held in folds:
            selected = choose(full - held, prior)
            total += held[np.arange(len(held)), selected].sum()
        values.append(total)
    prior = priors[np.argmax(values)]
    return np.asarray(weights)[choose(full, prior)]


@torch.inference_mode()
def validation_mrr(expert, loader, batch_size, graph=None):
    queries = loader.valid_q
    device = next(expert.parameters()).device
    weights = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95)
    candidates = [(0., 0.), (1., 0.)] + [(w, t) for t in (0., 1., 2.) for w in weights]
    totals = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    if graph is not None:
        graph.eval()
        folds = np.zeros((5, 2 * loader.n_rel, len(candidates)))
        fold_id = np.random.default_rng(0).permutation(len(queries)) % len(folds)
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        scores = expert(*torch.as_tensor(batch, device=device).T)
        rows, cols, exclude, known = [], [], [], []
        for i, q in enumerate(batch):
            answers = loader.valid_a[start + i]
            answers = answers[answers >= 0]
            rows.extend([i] * len(answers))
            cols.extend(answers)
            filtered = loader.filters[tuple(q)]
            exclude.extend([i] * len(filtered))
            known.extend(filtered)
        if graph is not None:
            h, r, _ = loader.get_batch(np.arange(start, start + len(batch)), data='valid')
            paths = graph(h, r, mode='valid')
            group = fold_id[start + np.asarray(rows)], batch[rows, 1]
        rows, cols, exclude, known = (torch.as_tensor(x, device=device, dtype=torch.long)
                                      for x in (rows, cols, exclude, known))
        count += len(rows)
        if graph is None:
            for rr in reciprocal_ranks(scores, rows, cols, exclude, known, batch_size):
                totals += rr.sum()
            continue
        ranks = []
        temperature = 0.
        left, right = paths, scores
        for weight, value in candidates:
            if value != temperature:
                temperature = value
                left = (paths / temperature).softmax(-1)
                right = (scores / temperature).softmax(-1)
            mixed = torch.lerp(left, right, weight)
            ranks.append(torch.cat(list(reciprocal_ranks(mixed, rows, cols, exclude, known, batch_size))))
        np.add.at(folds, group, torch.stack(ranks, dim=1).cpu().numpy())
    if graph is None:
        return totals.item() / count
    selected = select_weights(folds, candidates)
    print('Validation sweep', dict(zip(candidates, folds.sum(axis=(0, 1)) / count)))
    print('Fusion temperatures', np.unique(selected[:, 1], return_counts=True))
    return torch.as_tensor(selected, device=device, dtype=torch.float32)


def settings(dataset, gpu, seed):
    def config(rank, reg, batch_size, epoch, eval_every=5, patience=5,
               dropout=0., reciprocal=0., target_bias=False):
        return argparse.Namespace(gpu=gpu, seed=seed, rank=rank, lr=.1, reg=reg, batch_size=batch_size,
                                  epoch=epoch, eval_every=eval_every, patience=patience, checkpoint=None,
                                  dropout=dropout, reciprocal=reciprocal, target_bias=target_bias)

    return {
        'WN18RR': [config(768, .005, 1024, 120)],
        'nell': [config(1024, .003, 1024, 75, 3, dropout=.2, reciprocal=.15)],
        'fb15k-237': [
            config(1536, .005, 1024, 95),
            config(2048, .008, 1024, 95, dropout=.1),
            config(3072, .011, 1024, 105, dropout=.08),
        ],
        'YAGO': [
            config(768, .0005, 2048, 45, 3),
            config(1024, .00125, 2048, 63, 3, dropout=.15, reciprocal=.15),
            config(768, .0007, 2048, 45, 3, dropout=.07, target_bias=True),
        ],
        'umls': [config(512, .005, 512, 180, patience=8)],
        'family': [config(512, .003, 1024, 150, patience=7)],
    }[dataset]


def train(args, loader):
    torch.cuda.set_device(args.gpu)
    torch.manual_seed(args.seed)
    previous = torch.get_float32_matmul_precision()
    try:
        return fit(args, loader)
    finally:
        torch.set_float32_matmul_precision(previous)


def fit(args, loader):
    triples = torch.as_tensor(loader.with_inverse(loader.all_triple), device='cuda')
    expert = SemanticExpert(loader.n_ent, loader.n_rel, args.rank, getattr(args, 'dropout', 0.),
                            getattr(args, 'reciprocal', 0.), getattr(args, 'target_bias', False)).cuda()
    optimizer = torch.optim.Adagrad(expert.parameters(), lr=args.lr, foreach=True)
    best, stale = -1., 0
    best_state = None
    start = time.monotonic()
    vocabulary = vocabulary_id(loader.task_dir)
    for epoch in range(1, args.epoch + 1):
        expert.train()
        order = torch.randperm(len(triples), device=triples.device)
        total = triples.new_zeros((), dtype=torch.float32)
        torch.set_float32_matmul_precision('high')
        for ids in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = expert.loss(triples[ids], args.reg)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)
        torch.set_float32_matmul_precision('highest')
        avg = total.item() / len(triples)
        if not math.isfinite(avg):
            raise FloatingPointError('Non-finite semantic training loss')
        print(f'Epoch {epoch} loss={avg:.6f} elapsed={time.monotonic()-start:.1f}', flush=True)
        if epoch != 1 and epoch % args.eval_every and epoch < args.epoch:
            continue
        mrr = validation_mrr(expert.eval(), loader, min(512, args.batch_size))
        print(f'[Epoch {epoch}] [VALID] MRR: {mrr:.7f}', flush=True)
        if mrr > best:
            best, stale = mrr, 0
            state = dict(epoch=epoch, mrr=mrr, rank=args.rank, vocabulary=vocabulary, config=vars(args))
            if args.checkpoint:
                torch.save(dict(state, model=expert.state_dict()), args.checkpoint + '.tmp')
                os.replace(args.checkpoint + '.tmp', args.checkpoint)
            else:
                best_state = dict(state, model={k: v.cpu() for k, v in expert.state_dict().items()})
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                break
    return best_state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--checkpoint', default='semantic_best.pt')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--reciprocal', type=float, default=0.)
    parser.add_argument('--target_bias', action='store_true')
    parser.add_argument('--rank', type=int, default=512)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--reg', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--epoch', type=int, default=80)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--patience', type=int, default=5)
    args = parser.parse_args()
    if not 0 <= args.reciprocal <= .5 or not 0 <= args.dropout < 1:
        parser.error('Invalid reciprocal or dropout coefficient')
    if min(args.rank, args.batch_size, args.epoch, args.eval_every, args.lr) <= 0 or args.reg < 0:
        parser.error('Invalid semantic training settings')
    from load_data2 import DataLoader2
    torch.cuda.set_device(args.gpu)
    np.random.seed(args.seed)
    loader = DataLoader2(argparse.Namespace(data_path=args.data_path, fact_ratio=0.9,
                                            active_PPR=False, remove_1hop_edges=False))
    train(args, loader)
