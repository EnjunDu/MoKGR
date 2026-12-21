import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
if __package__:
    from .moe import MoE_for_hops, MoE_for_Pruning
else:
    from moe import MoE_for_hops, MoE_for_Pruning

class GNNLayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, attn_dim, n_rel, act=lambda x:x):
        super(GNNLayer, self).__init__()
        self.n_rel = n_rel
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.attn_dim = attn_dim
        self.act = act

        self.rela_embed = nn.Embedding(2*n_rel+1, in_dim)

        self.Ws_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wr_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wqr_attn = nn.Linear(in_dim, attn_dim)
        self.w_alpha  = nn.Linear(attn_dim, 1)

        self.W_h = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, q_sub, q_rel, hidden, edges, n_node, multiply=False, condition=False):
        # edges:  [batch_idx, head, rela, tail, old_idx, new_idx]
        sub = edges[:,4]
        rel = edges[:,2]
        obj = edges[:,5]
        hs = F.embedding(sub, hidden)
        hr = self.rela_embed(rel)

        r_idx = edges[:,0]
        query_embedding = self.rela_embed(q_rel)
        query = self.Wqr_attn(query_embedding)
        if condition:
            hr = hr * F.embedding(r_idx, query_embedding.tanh())
        attention = F.embedding(sub, self.Ws_attn(hidden))
        attention = attention + F.embedding(rel, self.Wr_attn(self.rela_embed.weight))
        message = hs * hr if multiply else hs + hr
        alpha_temp = self.w_alpha(F.relu(attention + F.embedding(r_idx, query)))
        alpha = torch.sigmoid(alpha_temp)
        weighted = alpha * message

        message_agg = message.new_zeros(n_node, self.in_dim).index_add_(0, obj, weighted)

        hidden_new = self.act(self.W_h(message_agg))

        return hidden_new, alpha, message, obj, alpha_temp, self.act

class RelationContext(nn.Module):
    def __init__(self, n_rel, dim):
        super().__init__()
        self.width = 2 * n_rel
        self.encode = nn.Sequential(
            nn.Linear(self.width, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.query = nn.Embedding(self.width, dim)
        self.match = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self._graph = None
        self._features = None

    def forward(self, graph, n_ent, subjects, relations):
        if graph is not self._graph or (torch.is_grad_enabled() and self._features.is_inference()):
            head, edge_type = graph[:, :2].unbind(-1)
            ids = head * (self.width + 1) + edge_type
            counts = torch.bincount(ids, minlength=n_ent * (self.width + 1))
            self._features = counts.view(n_ent, -1)[:, :self.width].float().log1p()
            self._graph = graph
        entities = self.encode(self._features)
        query = self.query(relations)
        context = self.match(torch.cat((entities[subjects], query), dim=-1))
        return F.linear(query + context, entities) / math.sqrt(query.size(1))


class MoKGR_trans(torch.nn.Module):
    def __init__(self, params, loader):
        super(MoKGR_trans, self).__init__()
        self.n_layer = params.n_layer
        self.hidden_dim = params.hidden_dim
        self.attn_dim = params.attn_dim
        self.n_rel = params.n_rel
        self.loader = loader
        self.checkpoint_messages = getattr(params, "checkpoint_messages", False)
        self.multiply = getattr(params, "message", "add") == "mul"
        self.condition = getattr(params, "message", "add") == "query"
        self.max_hop = params.max_hop
        self.min_hop = params.min_hop
        self.hop_temperature = params.hop_temperature
        self.pruning_temperature = params.pruning_temperature
        self.lambda_noise = params.lambda_noise
        self.K_source = params.K_source
        self.K_min = params.K_min
        self.K_max = params.K_max
        self.l_inflection = params.l_inflection
        self.a = params.a
        self.num_pruning_experts = params.num_pruning_experts
        self.n_ent = loader.n_ent
        self.tau = params.tau
        self.lambda_noise_pruning = params.lambda_noise_pruning
        acts = {'relu': nn.ReLU(), 'tanh': torch.tanh, 'idd': lambda x:x}
        act = acts[params.act]

        self.gnn_layers = []
        for i in range(self.n_layer):
            self.gnn_layers.append(GNNLayer(self.hidden_dim, self.hidden_dim, self.attn_dim, self.n_rel, act=act))
        self.gnn_layers = nn.ModuleList(self.gnn_layers)

        self.dropout = nn.Dropout(params.dropout)
        self.W_final = nn.ModuleList(nn.Linear(self.hidden_dim, 1, bias=False) for _ in range(self.n_layer))         # get score
        self.gate = nn.GRU(self.hidden_dim, self.hidden_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        # Gumbel-Sigmoid temperature parameter
        self.gumbel_temp = params.hop_temperature

        # initialization MoE
        self.moe_for_hops = MoE_for_hops(
            loader,
            hidden_dim=self.hidden_dim,
            num_experts=params.num_experts,  # K
            min_hop=self.min_hop,
            max_hop=self.max_hop,
            lambda_noise=self.lambda_noise,
            temperature=self.hop_temperature
        )
        self.MoE_for_Pruning = MoE_for_Pruning(
            K_source=self.K_source,
            K_min=self.K_min,
            K_max=self.K_max,
            l_inflection=self.l_inflection,
            a=self.a,
            n_rel=self.n_rel,
            n_ent=self.n_ent,
            hidden_dim=self.hidden_dim,
            tau=self.tau,
            in_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            num_pruning_experts=self.num_pruning_experts,
            temperature=self.pruning_temperature,
            lambda_noise_pruning = self.lambda_noise_pruning
        )

        # Layer embedding, used to provide the location information of the current layer
        self.layer_embed = nn.Embedding(params.n_layer, params.hidden_dim)

        self.gate_threshold = params.gate_threshold
        self.active_gate = params.active_gate
        self.filter_known = getattr(params, "filter_known", False)
        self.relation_context = None
        if getattr(params, 'relation_context', False):
            self.relation_context = RelationContext(self.n_rel, self.hidden_dim)

    def forward(self, subs, rels, mode=None):
        if mode is None:
            mode = 'train' if self.training else 'valid'
        n = len(subs)

        L_importance = 0
        q_sub = torch.as_tensor(subs, device=self.layer_embed.weight.device, dtype=torch.long)
        q_rel = torch.as_tensor(rels, device=q_sub.device, dtype=torch.long)
        h0 = self.layer_embed.weight.new_zeros(1, n, self.hidden_dim)
        nodes = torch.cat([torch.arange(n, device=q_sub.device).unsqueeze(1), q_sub.unsqueeze(1)], 1)
        hidden = h0.squeeze(0)

        n_ent = self.loader.n_ent_ind if mode == 'inductive' else self.loader.n_ent
        scores_all = hidden.new_zeros(n, n_ent)         # non_visited entities have 0 scores
        prior = None
        if self.relation_context is not None:
            graph = self.loader.context_graph(mode)
            prior = self.relation_context(graph, n_ent, q_sub, q_rel)
            scores_all = scores_all + prior
        active = torch.ones(n, device=hidden.device, dtype=torch.bool)
        j = 0
        for i in range(self.n_layer):

            nodes, edges, old_nodes_new_idx = self.loader.get_neighbors(nodes, mode=mode)

            if i == 0 and mode == 'train' and self.filter_known:
                observed = edges[:, 2] == q_rel[edges[:, 0]]
                known = edges[observed][:, (0, 3)]
            layer = self.gnn_layers[i]
            inputs = (q_sub, q_rel, hidden, edges, nodes.size(0), self.multiply and i > 0, self.condition)
            if self.training and self.checkpoint_messages:
                outputs = checkpoint(layer, *inputs, use_reentrant=False)
            else:
                outputs = layer(*inputs)
            hidden, alpha, message, obj, alpha_temp, act = outputs
            del inputs, outputs
            if self.active_gate:
                batch = nodes[:, 0]
                count = hidden.new_zeros(n).index_add_(0, batch, hidden.new_ones(len(batch))).clamp_min(1)[:, None]
                mu_l = hidden.new_zeros(n, self.hidden_dim).index_add_(0, batch, hidden) / count  # [hidden_dim]
                variance = hidden.new_zeros(n, self.hidden_dim).index_add_(0, batch, (hidden - mu_l[batch]).square())
                sigma_l = (variance / count + 1e-12).sqrt()  # [hidden_dim]

                gate_input = torch.cat([
                    mu_l,           # [hidden_dim]
                    sigma_l        # [hidden_dim]
                ], dim=-1)  # [4*hidden_dim]            gate_logit = self.gate_mlp(gate_input)  # [1]

                gate_logit = self.gate_mlp(gate_input)  # [1]

                # Gating with Gumbel-Sigmoid
                if mode == 'train':
                    gate_value = torch.sigmoid((gate_logit + sample_gumbel(gate_logit.shape, gate_logit.device)) / self.gumbel_temp)
                else:
                    # Use hard gating during inference
                    if i + 1 >= max(self.min_hop, (self.n_layer + 1) // 2):  # Apply gating only to the second half of the layer
                        cv_l = sigma_l.abs() / (mu_l.abs() + 1e-8)  # Calculate the coefficient of variation
                        gate_value = (cv_l.mean(dim=1, keepdim=True) <= self.gate_threshold).float()
                    else:
                        gate_value = torch.ones_like(gate_logit)

                if mode == 'train':
                    hidden = hidden * gate_value[batch]

            h0 = hidden.new_zeros(1, nodes.size(0), hidden.size(1)).index_copy_(1, old_nodes_new_idx, h0)
            hidden = self.dropout(hidden)
            hidden, h0 = self.gate(hidden.unsqueeze(0), h0)
            hidden = hidden.squeeze(0)

            if i == self.min_hop - 1:
                root = nodes[:, 1] == q_sub[nodes[:, 0]]
                G_full, Q = self.moe_for_hops(subs, q_rel, hidden[root])  # [hop_range], [hop_range]
            scores = self.W_final[i](hidden).squeeze(-1)
            hidden, nodes, scores, h0, auxiliary = self.MoE_for_Pruning(
                hidden, nodes, scores, h0, alpha, hidden, q_rel, edges,
                old_nodes_new_idx, n, message, obj, alpha_temp, act, i + 1, n_ent, prior
            )
            del message, edges, obj, alpha_temp, alpha
            L_importance = L_importance + auxiliary
            if i >= self.min_hop - 1:

                batch = nodes[:, 0]
                scores = scores * G_full[batch, j] * active[batch]
                scores_all[batch, nodes[:, 1]] += scores
                j += 1

                if self.active_gate and mode != 'train':
                    has_score = G_full[:, :j].sum(dim=1) > 0
                    active = active & (gate_value.squeeze(-1).bool() | ~has_score)
                    if not active.any():
                        break
                    keep = active[batch]
                    hidden, nodes, h0 = hidden[keep], nodes[keep], h0[:, keep]

        if mode == 'train':
            if self.filter_known:
                scores_all[known[:, 0], known[:, 1]] = -torch.inf
            return scores_all, G_full, Q, L_importance

        else:
            return scores_all

def sample_gumbel(shape, device):
    return -torch.empty(shape, device=device).exponential_().log()




