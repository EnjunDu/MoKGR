import os
import hashlib
import torch

import numpy as np
from collections import defaultdict

# load data without PPR_sampler
class DataLoader2:
    def __init__(self, args):
        self.args = args
        self.use_ppr = args.active_PPR and args.sampling_percentage < 1
        self.allowed = None
        self.task_dir = task_dir = args.data_path

        with open(os.path.join(task_dir, 'entities.txt')) as f:
            self.entity2id = dict()
            n_ent = 0
            for line in f:
                entity = line.strip()
                self.entity2id[entity] = n_ent
                n_ent += 1

        with open(os.path.join(task_dir, 'relations.txt')) as f:
            self.relation2id = dict()
            n_rel = 0
            for line in f:
                relation = line.strip()
                self.relation2id[relation] = n_rel
                n_rel += 1

        self.n_ent = n_ent
        self.n_rel = n_rel

        # prepare triples
        self.filters = defaultdict(lambda: set())
        self.fact_triple = self.read_triples('facts.txt')
        self.train_triple = self.read_triples('train.txt')
        self.valid_triple = self.read_triples('valid.txt')
        self.test_triple = self.read_triples('test.txt')
        self.all_triple = np.concatenate([np.array(self.fact_triple), np.array(self.train_triple)], axis=0)

        # add inverse
        self.valid_data = self.double_triple(self.valid_triple)
        self.test_data = self.double_triple(self.test_triple)

        self.shuffle_train()
        if not self.n_train:
            raise ValueError("Empty training split")
        self.load_test_graph(self.with_inverse(self.all_triple))
        if self.use_ppr:
            self.cache_hit = False
            if args.cache_file:
                self.cache_key = hashlib.sha256(self.tKG.cpu().numpy().tobytes()).hexdigest()
                if os.path.isfile(args.cache_file):
                    key, matrix = torch.load(args.cache_file, weights_only=True, map_location="cpu")
                    if key == self.cache_key:
                        self.test_transition = matrix.cuda()
                        self.cache_hit = True
            if not self.cache_hit:
                self.test_transition = self.transition(self.tKG)
        self.valid_q, self.valid_a = self.load_query(self.valid_data)
        self.test_q, self.test_a = self.load_query(self.test_data)

        self.n_train = len(self.train_data)
        self.n_valid = len(self.valid_q)
        self.n_test = len(self.test_q)

        for filt in self.filters:
            self.filters[filt] = list(self.filters[filt])

        print('n_train:', self.n_train, 'n_valid:', self.n_valid, 'n_test:', self.n_test)

    def read_triples(self, filename):
        triples = []
        with open(os.path.join(self.task_dir, filename)) as f:
            for line in f:
                h, r, t = line.strip().split()
                h, r, t = self.entity2id[h], self.relation2id[r], self.entity2id[t]
                triples.append([h, r, t])
                self.filters[(h, r)].add(t)
                self.filters[(t, r + self.n_rel)].add(h)
        return triples

    def double_triple(self, triples):
        new_triples = []
        for triple in triples:
            h, r, t = triple
            new_triples.append([t, r + self.n_rel, h])
        return triples + new_triples

    def load_graph(self, triples):
        # (e, r', e)
        # r' = 2 * n_rel, r' is manual generated and not exist in the original KG
        # self.KG: shape=(self.n_fact, 3)
        # M_sub shape=(self.n_fact, self.n_ent), store projection from head entity to triples
        idd = np.concatenate([np.expand_dims(np.arange(self.n_ent), 1), 2 * self.n_rel * np.ones((self.n_ent, 1)),
                              np.expand_dims(np.arange(self.n_ent), 1)], 1)

        self.KG, self.M_sub = self.index_graph(triples, idd)
        self.n_fact = len(self.KG)
        if self.use_ppr:
            self.train_transition = self.transition(self.KG)

    def transition(self, graph):
        src, rel, dst = graph.T
        keep = rel != self.n_rel * 2
        src, dst = src[keep], dst[keep]
        degree = torch.bincount(src, minlength=self.n_ent).clamp_min(1).float()
        values = degree.reciprocal()[src]
        return torch.sparse_coo_tensor(torch.stack((dst, src)), values,
                                       (self.n_ent, self.n_ent)).coalesce().to_sparse_csr()

    @torch.no_grad()
    def sample_ppr(self, subjects, transition):
        seeds = torch.as_tensor(subjects, device=transition.device, dtype=torch.long)
        restart = torch.zeros(self.n_ent, len(seeds), device=seeds.device)
        restart.scatter_(0, seeds[None], 1.)
        alpha = self.args.PPR_alpha
        prob = restart
        for _ in range(self.args.max_iter):
            prob = torch.addmm(restart, transition, prob, alpha=alpha, beta=1-alpha)
        k = max(1, int(self.n_ent * self.args.sampling_percentage))
        top = torch.topk(prob.T.contiguous(), k, dim=1, sorted=False).indices
        self.allowed = torch.zeros_like(prob.T, dtype=torch.bool).scatter_(1, top, True)
        self.allowed.scatter_(1, seeds[:, None], True)

    @staticmethod
    def index_graph(triples, loops):
        graph = np.concatenate((triples, loops)).astype(np.int64)
        order = graph[:, 0].argsort(kind='stable')
        offsets = np.r_[0, np.bincount(graph[:, 0]).cumsum()]
        return torch.from_numpy(graph[order]).cuda(), torch.from_numpy(offsets).cuda()

    def load_test_graph(self, triples):
        idd = np.concatenate([np.expand_dims(np.arange(self.n_ent), 1), 2 * self.n_rel * np.ones((self.n_ent, 1)),
                              np.expand_dims(np.arange(self.n_ent), 1)], 1)

        self.tKG, self.tM_sub = self.index_graph(triples, idd)
        self.tn_fact = len(self.tKG)

    def load_query(self, triples):
        trip_hr = defaultdict(list)
        max_answers = 0

        for trip in triples:
            h, r, t = trip
            trip_hr[(h, r)].append(t)
            max_answers = max(max_answers, len(trip_hr[(h, r)]))

        queries = []
        answers = []
        for key in trip_hr:
            queries.append(key)
            current_answers = np.array(trip_hr[key])
            padded_answers = np.full(max_answers, -1, dtype=np.int64)
            padded_answers[:len(current_answers)] = current_answers
            answers.append(padded_answers)

        return np.asarray(queries), np.asarray(answers)

    def context_graph(self, mode):
        return self.KG if mode == "train" else self.tKG

    def get_neighbors(self, nodes,mode='train'):
        if mode == 'train':
            KG = self.KG
            M_sub = self.M_sub
        else:
            KG = self.tKG
            M_sub = self.tM_sub

        # nodes: [N_ent_of_all_batch_last, 2] with (batch_idx, node_idx)
        # [N_ent, N_ent_of_all_batch_last]
        return self.expand(nodes, KG, M_sub, self.n_ent, self.allowed)

    @staticmethod
    def expand(nodes, KG, M_sub, n_ent, allowed=None):
        start = M_sub[nodes[:, 1]]
        degree = M_sub[nodes[:, 1] + 1] - start
        # [N_fact, N_ent] * [N_ent, N_ent_of_all_batch_last] -> [N_fact, N_ent_of_all_batch_last]
        head_index = torch.repeat_interleave(degree)
        # [2, N_edge_of_all_batch] with (fact_idx, batch_idx)
        edges = torch.arange(len(head_index), device=nodes.device)
        edges = edges + (start + degree - degree.cumsum(0))[head_index]
        # {batch_idx} + {head, rela, tail} -> concat -> [N_edge_of_all_batch, 4] with (batch_idx, head, rela, tail)
        batch = nodes[head_index, 0]
        triples = KG[edges]
        if allowed is not None:
            keep = allowed[batch, triples[:, 2]]
            batch, triples, head_index = batch[keep], triples[keep], head_index[keep]
        sampled_edges = torch.cat((batch[:, None], triples), dim=1)

        # indexing nodes | within/out of a batch | relative index
        # note that node_idx is the absolute nodes idx in original KG
        # head_nodes: [N_ent_of_all_batch_last, 2] with (batch_idx, node_idx)
        # tail_nodes: [N_ent_of_all_batch_this, 2] with (batch_idx, node_idx)
        # head_index: [N_edge_of_all_batch] with relative node idx
        # tail_index: [N_edge_of_all_batch] with relative node idx
        ids, tail_index = torch.unique(batch * n_ent + sampled_edges[:, 3], return_inverse=True)
        tail_nodes = torch.stack((ids // n_ent, ids % n_ent), dim=1)

        # [N_edge_of_all_batch, 4] -> [N_edge_of_all_batch, 6] with (batch_idx, head, rela, tail, head_index, tail_index)
        # node that the head_index and tail_index are of this layer

        # maybe the information of hop should be put together as well
        sampled_edges = torch.cat([sampled_edges, head_index.unsqueeze(1), tail_index.unsqueeze(1)], 1)

        # get new index for nodes in last layer
        old_ids = nodes[:, 0] * n_ent + nodes[:, 1]
        # old_nodes_new_idx: [N_ent_of_all_batch_last]
        old_nodes_new_idx = torch.searchsorted(ids, old_ids)

        return tail_nodes, sampled_edges, old_nodes_new_idx

    def get_batch(self, batch_idx, data='train'):
        if data == 'train':
            triples = self.train_data[batch_idx]
            if self.use_ppr:
                self.sample_ppr(triples[:, 0].copy(), self.train_transition)
            return triples

        if data == 'valid':
            query, answer = self.valid_q, self.valid_a
        elif data == 'test':
            query, answer = self.test_q, self.test_a
        else:
            raise ValueError(f"Unknown split {data}")

        subs = query[batch_idx, 0]
        rels = query[batch_idx, 1]
        objs = np.zeros((len(batch_idx), self.n_ent), dtype=bool)

        for i in range(len(batch_idx)):

            valid_answers = answer[batch_idx[i]][answer[batch_idx[i]] >= 0]
            objs[i][valid_answers] = 1

        if self.use_ppr:
            self.sample_ppr(subs, self.test_transition)
        return subs, rels, objs

    def with_inverse(self, triples):
        inverse = triples[:, [2, 1, 0]].copy()
        inverse[:, 1] += self.n_rel
        return np.concatenate((triples, inverse))

    def shuffle_train(self):
        all_triple = self.all_triple
        n_all = len(all_triple)
        rand_idx = np.random.permutation(n_all)
        all_triple = all_triple[rand_idx]

        bar = int(n_all * self.args.fact_ratio)
        self.fact_data = self.with_inverse(all_triple[:bar])
        self.train_data = self.with_inverse(all_triple[bar:])

        if self.args.remove_1hop_edges:
            print('==> removing 1-hop links...')
            pairs = self.train_data[:, 0] * self.n_ent + self.train_data[:, 2]
            fact_pairs = self.fact_data[:, 0] * self.n_ent + self.fact_data[:, 2]
            self.fact_data = self.fact_data[~np.isin(fact_pairs, pairs)]

        self.n_train = len(self.train_data)
        self.load_graph(self.fact_data)