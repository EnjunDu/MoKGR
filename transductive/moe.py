import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MoE_for_Pruning(nn.Module):
    def __init__(self, K_source, K_min, K_max, l_inflection, a, n_rel, n_ent, hidden_dim, tau, in_dim, out_dim, num_pruning_experts, temperature, lambda_noise_pruning=1.0):
        super(MoE_for_Pruning, self).__init__()
        self.K_source = K_source
        self.K_min = K_min
        self.K_max = K_max
        self.l_inflection = l_inflection
        self.a = a
        self.tau = tau
        self.hidden_dim = hidden_dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.temperature = temperature
        self.lambda_noise_pruning = lambda_noise_pruning
        if temperature <= 0 or min(K_source, K_max, K_min) < 1:
            raise ValueError("Invalid pruning temperature or budget")

        self.num_pruning_experts = num_pruning_experts
        if not 1 <= num_pruning_experts <= 3:
            raise ValueError("num_pruning_experts must be between 1 and 3")

        # Define the MLP for generating expert weights
        self.weight_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.rel_embed = nn.Embedding(2 * n_rel + 1, in_dim)

        self.expert_embedding = nn.Parameter(torch.randn(3, hidden_dim))

        # Initialize the pruning experts
        self.W_h_alpha = nn.Linear(in_dim, out_dim, bias=False)  # For Alpha_Pruning
        self.W_h_similarity = nn.Linear(in_dim, out_dim, bias=False)  # For Similarity_Pruning

        # Linear layer for the noise term
        self.W_n = nn.Linear(hidden_dim, 1, bias=False)

        # Softplus activation function is used to smooth nonlinearity
        self.softplus = nn.Softplus()

    def softmax(self, logits):
        empty = torch.isneginf(logits).all(dim=-1, keepdim=True)
        logits = logits.masked_fill(empty, 0)
        if self.training and self.tau > 0:
            return F.gumbel_softmax(logits, tau=self.tau, dim=-1)
        return logits.softmax(dim=-1)

    def forward(self, hidden, nodes, scores, h0, alpha, hidden_q, q_rel, edges, old_nodes_new_idx, batch_size, message, obj, alpha_temp, act, l, n_ent, prior=None):
        if self.compute_topk(l) >= n_ent:
            return hidden, nodes, scores, h0, scores.new_zeros(())
        n_node = nodes.size(0)
        hidden_dim = hidden.size(1)

        # Get embeddings for sub-entities and relations
        #q_sub_embed = self.sub_embed(q_sub)  # [batch_size, in_dim]
        q_rel_embed = self.rel_embed(q_rel)  # [batch_size, in_dim]

        node_batch_indices = nodes[:, 0].long()  #Indicates which batch the i-th node belongs to
        # Select the corresponding row from hidden_q
        hidden_q_expanded = hidden_q  # => [543, d]
        q_rel_embed_expanded = q_rel_embed[node_batch_indices, :]  # => [543, d]
        # Generate context vector
        context_input = torch.cat([hidden_q_expanded, q_rel_embed_expanded], dim=-1)  # [n_nodes, 2*hidden_dim]
        context_vector = self.weight_mlp(context_input)  # [n_nodes, hidden_dim]

        # Calculate expert scores via dot product
        expert_scores = F.linear(context_vector, self.expert_embedding) / math.sqrt(hidden_dim)  # [n_nodes, 3]

        # Add noise (corrected version)
        noise_scale = self.softplus(self.W_n(context_vector))  # [n_nodes, 1]
        noise = torch.randn_like(expert_scores) if self.training else 0  # [n_nodes, 3]
        expert_scores = expert_scores + self.lambda_noise_pruning * noise * noise_scale  # Using broadcasting     # Apply temperature scaling and softmax
        weights = expert_scores / self.temperature  # [n_nodes, 3]

        # Compute importance per expert
        importance = weights

        # Select the top num_pruning_experts weights and their indices
        topk_weights, topk_indices = torch.topk(importance, self.num_pruning_experts)
        # Normalize the retained weights
        selected_weights = topk_weights.softmax(dim=-1)  # [num_pruning_experts]

        routing = torch.zeros_like(weights).scatter(1, topk_indices, selected_weights)

        # Prepare shared data for experts
        device = hidden.device

        # Identify new nodes (nodes not in old_nodes_new_idx)
        tmp_diff_node_idx = torch.ones(n_node, dtype=torch.bool, device=device)
        tmp_diff_node_idx[old_nodes_new_idx] = False
        bool_diff_node_idx = tmp_diff_node_idx  # [n_node]

        diff_node = nodes[bool_diff_node_idx]  # [num_diff_nodes, 2]
        hidden_diff = hidden[bool_diff_node_idx]  # [num_diff_nodes, hidden_dim]
        scores_diff = scores[bool_diff_node_idx]  # [num_diff_nodes]
        if prior is not None:
            scores_diff = scores_diff + prior[diff_node[:, 0], diff_node[:, 1]]
        h0_diff = h0[:, bool_diff_node_idx, :]  # [1, num_diff_nodes, hidden_dim]

        # Initialize combined outputs
        # Use the global node list to ensure node alignment
        # Create a global node list containing all nodes
        all_nodes = nodes  # [n_node, 2]
        n_all_nodes = all_nodes.size(0)
        hidden_combined = torch.zeros((n_all_nodes, hidden_dim), device=device)
        scores_combined = torch.zeros((n_all_nodes,), device=device)
        h0_combined = torch.zeros((1, n_all_nodes, hidden_dim), device=device)

        # Create a node mapping: a mapping from node ID to global index
        node_ids = all_nodes[:, 0] * n_ent + all_nodes[:, 1]  # [n_node]
        node_id_to_index_tensor = torch.empty(batch_size * n_ent, dtype=torch.long, device=device)
        node_id_to_index_tensor[node_ids] = torch.arange(n_all_nodes, device=device)
        retained = torch.zeros(n_node, dtype=torch.bool, device=device)

        # Calculate the Top-K value for the current layer
        K_l = min(n_ent, self.compute_topk(l))

        # For the selected experts, compute their outputs
        for idx in range(3):
            if idx == 0:
                # NodesPruner
                hidden_i, nodes_i, scores_i, h0_i = self.nodes_pruner(
                    hidden, nodes, scores, h0, bool_diff_node_idx, diff_node,
                    hidden_diff, scores_diff, h0_diff, batch_size, K_l, n_ent
                )
            elif idx == 1:
                # Similarity_Pruning
                hidden_i, nodes_i, scores_i, h0_i = self.similarity_pruner(
                    hidden, nodes, scores, h0, bool_diff_node_idx, diff_node,
                    hidden_diff, scores_diff, h0_diff, q_rel_embed, batch_size, K_l, n_ent
                )
            elif idx == 2:
                # Alpha_Pruning
                hidden_i, nodes_i, scores_i, h0_i = self.alpha_pruner(
                    hidden, nodes, scores, h0, edges, alpha_temp, message, obj,
                    act, bool_diff_node_idx, batch_size, n_node, K_l, n_ent
                )
            else:
                continue  # Prevent accidental idx

            # Create an index mapping for the nodes of the current expert
            node_ids_i = nodes_i[:, 0] * n_ent + nodes_i[:, 1]  # [n_nodes_i]
            indices_in_all = node_id_to_index_tensor[node_ids_i]  # [n_nodes_i]

            # Accumulate the output using the selected weights
            weight = routing[indices_in_all, idx]
            retained[indices_in_all] |= weight > 0
            hidden_combined.index_add_(0, indices_in_all, weight[:, None] * hidden_i)  # [n_all_nodes, hidden_dim]
            scores_combined.index_add_(0, indices_in_all, weight * scores_i)  # [n_all_nodes]
            h0_combined.index_add_(1, indices_in_all, weight[None, :, None] * h0_i)  # [1, n_all_nodes, hidden_dim]

        # Filter out nodes with zero scores
        mask = retained  # Create a mask
        hidden_combined = hidden_combined[mask]  # [n_filtered_nodes, hidden_dim]
        nodes = all_nodes[mask]  # [n_filtered_nodes, 2]
        scores_combined = scores_combined[mask]  # [n_filtered_nodes]
        h0_combined = h0_combined[:, mask, :]  # [1, n_filtered_nodes, hidden_dim]

        # Return the filtered output
        L_importance = self.compute_importance_loss(routing)  # Compute importance loss 计算重要性损失

        return hidden_combined, nodes, scores_combined, h0_combined, L_importance

    def compute_importance_loss(self, importance):
        """
        Calculate L_importance loss: CV squared
        Use importance as the selection probability of each expert
        """
        importance = importance.sum(dim=0)
        mean_importance = importance.mean()
        std_importance = importance.std(unbiased=False)
        CV_importance = std_importance / (mean_importance + 1e-5)  # Prevent division by zero
        L_importance = CV_importance ** 2
        return L_importance

    def compute_topk(self, l):
        """
        Calculate the Top-K value of layer l
        """
        if l < self.l_inflection:
            # Increasing phase
            S_l = 1 / (1 + math.exp(-self.a * (l - self.l_inflection / 2)))
            K_l = self.K_source + (self.K_max - self.K_source) * S_l
        else:
            # Decreasing phase
            S_l = 1 / (1 + math.exp(-self.a * (l - 3 * self.l_inflection / 2)))
            K_l = self.K_min + (self.K_max - self.K_min) * (1 - S_l)
        return max(1, int(K_l))

    def nodes_pruner(self, hidden, nodes, scores, h0, bool_diff_node_idx, diff_node,
                     hidden_diff, scores_diff, h0_diff, batch_size, K_l, n_ent):
        device = hidden.device

        # Project logits to fixed-size tensor via indexing
        node_scores = torch.full((batch_size, n_ent), float('-inf'), device=device)
        node_scores[diff_node[:, 0], diff_node[:, 1]] = scores_diff

        # Apply softmax to get probabilities
        node_probs = self.softmax(node_scores)  # [batch_size, n_ent]

        # Select top K_l nodes
        topk_indices = node_probs.topk(K_l, dim=1, sorted=False).indices
        topk_mask = torch.zeros_like(node_probs, dtype=torch.bool).scatter_(1, topk_indices, True)

        # Generate mask to keep nodes
        bool_sampled_diff_nodes_idx = topk_mask[diff_node[:, 0], diff_node[:, 1]]

        # Compute diff_node_prob and diff_node_prob_hard
        diff_node_prob = node_probs[diff_node[:, 0], diff_node[:, 1]]
        diff_node_prob_hard = bool_sampled_diff_nodes_idx.float()

        # Update hidden states with gradient preserving operation
        keep = ~bool_diff_node_idx
        keep[bool_diff_node_idx] = bool_sampled_diff_nodes_idx
        scale = scores.new_ones(len(scores))
        scale.masked_scatter_(bool_diff_node_idx, diff_node_prob_hard + (diff_node_prob - diff_node_prob.detach()))
        factor = scale[keep]
        hidden_updated = hidden[keep] * factor[:, None]

        # Update h0 and scores
        h0_updated = h0[:, keep] * factor[None, :, None]
        scores_updated = scores[keep] * factor
        return hidden_updated, nodes[keep], scores_updated, h0_updated

    def similarity_pruner(self, hidden, nodes, scores, h0, bool_diff_node_idx, diff_node,
                          hidden_diff, scores_diff, h0_diff, q_rel_embed, batch_size, K_l, n_ent):
        device = hidden.device

        # Get query relation embeddings for corresponding batches
        node_batch_indices = diff_node[:, 0]  # [num_diff_nodes]
        node_q_rel_embed = q_rel_embed[node_batch_indices]  # [num_diff_nodes, in_dim]

        # Compute similarity between node embedding and query relation embedding

        # 1simplest similarity
        #similarities = torch.sum(hidden_diff * node_q_rel_embed, dim=1)  # [num_diff_nodes]

        # 2Cosine Similarity
        similarities = F.cosine_similarity(hidden_diff, node_q_rel_embed, dim=1)  # [num_diff_nodes]

        # 3Euclidean Distance
        #distances = torch.norm(hidden_diff - node_q_rel_embed, p=2, dim=1)
        #similarities = -distances

        # 4Learnable Similarity Function

        # 5Scaled Dot-Product
        #dot_product = torch.sum(hidden_diff * node_q_rel_embed, dim=1)
        #similarities = dot_product / math.sqrt(self.hidden_dim)



        # Project similarities to fixed-size tensor via indexing
        similarity_scores = torch.full((batch_size, n_ent), float('-inf'), device=device)
        similarity_scores[diff_node[:, 0], diff_node[:, 1]] = similarities

        # Apply softmax to get probabilities
        node_probs = self.softmax(similarity_scores)  # [batch_size, n_ent]

        # Select top K_l nodes
        topk_indices = node_probs.topk(K_l, dim=1, sorted=False).indices
        topk_mask = torch.zeros_like(node_probs, dtype=torch.bool).scatter_(1, topk_indices, True)

        # Generate mask to keep nodes
        bool_sampled_diff_nodes_idx = topk_mask[diff_node[:, 0], diff_node[:, 1]]

        # Compute diff_node_prob and diff_node_prob_hard
        diff_node_prob = node_probs[diff_node[:, 0], diff_node[:, 1]]
        diff_node_prob_hard = bool_sampled_diff_nodes_idx.float()

        # Update hidden states with gradient preserving operation
        keep = ~bool_diff_node_idx
        keep[bool_diff_node_idx] = bool_sampled_diff_nodes_idx
        scale = scores.new_ones(len(scores))
        scale.masked_scatter_(bool_diff_node_idx, diff_node_prob_hard + (diff_node_prob - diff_node_prob.detach()))
        factor = scale[keep]
        hidden_updated = hidden[keep] * factor[:, None]

        # Update h0 and scores
        h0_updated = h0[:, keep] * factor[None, :, None]
        scores_updated = scores[keep] * factor
        return hidden_updated, nodes[keep], scores_updated, h0_updated

    def alpha_pruner(self, hidden, nodes, scores, h0, edges, alpha_temp, message, obj,
                     act, bool_diff_node_idx, batch_size, n_node, K_l, n_ent):
        device = hidden.device

        # Edge-related computations
        obj_indices = obj

        # Identify edges pointing to new nodes
        new_nodes = nodes[bool_diff_node_idx]

        # Find the maximum attention score for each node for node selection
        alpha = alpha_temp.squeeze(-1)  # [n_edges]

        # Use scatter_max to find the maximum attention score for each target node
        max_alpha_per_node = alpha.new_full((n_node,), -torch.inf).scatter_reduce_(
            0, obj_indices, alpha, reduce="amax"
        )  # [n_node]

        # Perform Gumble-softmax on the maximum attention scores to get the probability of node selection
        logits = alpha.new_full((batch_size, n_ent), -torch.inf)
        batch, entity = new_nodes.unbind(dim=1)
        logits[batch, entity] = max_alpha_per_node[bool_diff_node_idx]
        node_probs = self.softmax(logits / self.temperature)  # [n_node]

        # Select the nodes to keep based on the maximum attention score
        # Only select the topK_l nodes in the new node
        new_nodes_indices = torch.nonzero(bool_diff_node_idx).squeeze(-1)  # [num_new_nodes]
        if new_nodes_indices.numel() > 0:
            prob = node_probs[batch, entity]  # [num_new_nodes]

            # Select top K_l new nodes
            topk_indices = node_probs.topk(K_l, dim=1).indices
            selected = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, topk_indices, True)
            selected_new_nodes = new_nodes_indices[selected[batch, entity]]  # [topk]

            # Create node reservation mask
            keep_nodes = torch.zeros(n_node, dtype=torch.bool, device=device)
            keep_nodes[selected_new_nodes] = True
            keep_nodes[~bool_diff_node_idx] = True  # Keep all old nodes
        else:
            keep_nodes = ~bool_diff_node_idx

        alpha = torch.sigmoid(alpha).unsqueeze(-1)  # [n_edges, 1]
        message = alpha * message  # [n_edges, hidden_dim]

        # Aggregate messages from all edges
        message_agg = message.new_zeros(n_node, self.in_dim).index_add_(0, obj_indices, message)  # [n_node, hidden_dim]
        hidden_new = act(self.W_h_alpha(message_agg))  # [n_node, out_dim]

        # Only keep the results of the selected nodes
        if new_nodes_indices.numel() > 0:
            prob = scores.new_zeros(n_node).scatter(0, new_nodes_indices, prob)
        else:
            prob = scores.new_zeros(n_node)
        hidden_updated = (hidden_new * (1 + (prob - prob.detach()))[:, None])[keep_nodes]
        nodes_updated = nodes[keep_nodes]
        scores_updated = scores[keep_nodes]
        h0_updated = h0[:, keep_nodes, :]

        return hidden_updated, nodes_updated, scores_updated, h0_updated


class MoE_for_hops(nn.Module):
    def __init__(self, loader, hidden_dim, num_experts, min_hop, max_hop, lambda_noise=1.0, temperature=1.0):
        """
        Initialize the MoE module.

        Parameters:
        hidden_dim (int): Dimension of hidden embedding.
        num_experts (int): Number of experts to choose (i.e. TopK).
        min_hop (int): Minimum number of hops.
        max_hop (int): Maximum number of hops.
        lambda_noise (float): Coefficient for the noise term.
        temperature (float): Temperature for softmax.
        """
        super(MoE_for_hops, self).__init__()
        self.num_experts = num_experts
        self.min_hop = min_hop
        self.max_hop = max_hop
        self.hop_range = max_hop - min_hop + 1
        if min_hop < 1 or not 1 <= num_experts <= self.hop_range or temperature <= 0:
            raise ValueError("Invalid length expert configuration")
        self.lambda_noise = lambda_noise
        self.embed_dim = hidden_dim
        self.temperature = temperature

        # MLP: Generate contextual embedding c_i from [h_i, h_q]
        self.context_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # The embedding φ(hop) of each hop expert
        self.hop_embedding = nn.Embedding(self.hop_range, hidden_dim)
        # Initialize entity and relation embeddings, learn hop count embeddings
        self.relation_embed = nn.Embedding(loader.n_rel * 2 + 1, self.embed_dim)

        # Linear layer W_m for load balancing
        self.W_m = nn.Linear(1, 1, bias=False)

        # Linear layer for the noise term
        self.W_n = nn.Linear(hidden_dim, self.hop_range, bias=False)
        # Softplus activation function is used to smooth nonlinearity
        self.softplus = nn.Softplus()

    def forward(self, subs, rels, hidden):
        """
        Forward propagation, calculate expert selection probability.

        Parameters:
        subs (torch.Tensor): Subject indices [batch_size].
        rels (torch.Tensor): Relation indices [batch_size].

        Returns:
        G_full (torch.Tensor): Expert selection probability list [hop_range].
        Q (torch.Tensor): Scores before top-k selection [hop_range].
        """
        # Get relation embeddings
        q_rel = torch.as_tensor(rels, device=hidden.device, dtype=torch.long)
        h_rq = self.relation_embed(q_rel)  # [batch_size, hidden_dim]

        # Get h_rq^L_min(e_q, e_q) - this should be provided in hidden for the query entities
        batch_size = len(subs)
        h_rq_min = hidden  # [batch_size, hidden_dim]

        # Concatenate for MLP input
        mlp_input = torch.cat([h_rq_min, h_rq], dim=-1)  # [batch_size, 2*hidden_dim]

        # Generate context embedding c_q through MLP
        c_i = self.context_mlp(mlp_input)  # [batch_size, hidden_dim]

        # Average across batch dimension to get final c_q
        c_i = F.layer_norm(c_i, (self.embed_dim,)) / math.sqrt(self.embed_dim)  # [1, hidden_dim]

        # Get the embedding φ(hop) for each hop
        hops = torch.arange(self.min_hop, self.max_hop + 1, device=hidden.device)  # [hop_range]
        phi_hop = self.hop_embedding(hops - self.min_hop)  # [hop_range, hidden_dim]

        # Calculate Q(hop)  = c_i^T φ(hop)
        Q = torch.matmul(c_i, phi_hop.t())  # [hop_range]

        # Add noise term
        noise = torch.randn_like(Q) * self.softplus(self.W_n(c_i)) if self.training else 0  # [hop_range]
        Q = Q + self.lambda_noise * noise

        # Select TopK hops
        topk_values, topk_indices = torch.topk(Q, self.num_experts, dim=-1)  # [num_experts], [num_experts]

        # Apply Softmax to the TopK values to get the selection probability
        G_topk = F.softmax(topk_values / self.temperature, dim=-1)  # [num_experts]

        G_full = torch.zeros_like(Q)  # [hop_range]

        # Assign the selection probability of TopK to the corresponding hop position
        G_full.scatter_(1, topk_indices, G_topk)  # [hop_range]

        return G_full, Q  # [hop_range], [hop_range]

    def compute_importance_loss(self, G_full):
        """
        Calculate L_importance loss: CV squared
        Use G_full as the selection probability of each expert
        """
        importance = G_full  # [hop_range]
        importance = importance.sum(dim=0)
        mean_importance = importance.mean()
        std_importance = importance.std(unbiased=False)
        CV_importance = std_importance / (mean_importance + 1e-5)  # Prevent division by zero
        L_importance = CV_importance ** 2
        return L_importance

    def compute_load_loss(self, Q, G_full):
        """
        Calculate L_load loss: Use load balancing loss
        """
        # Get the k-th largest value in the selection probability (take the k-th largest value in num_experts)
        kth_ex = Q.topk(self.num_experts, dim=-1).values[:, -1:]  # scalar

        # Use Q to calculate sigma_hop from W_m
        sigma_hop = self.softplus(self.W_m(Q.unsqueeze(-1))).squeeze(-1).clamp_min(1e-6)  # [hop_range]

        # Calculate P(hop, o) = Φ((Q(hop) - kth_ex) / sigma_hop)
        P_hi_o = 0.5 * (1 + torch.erf((Q - kth_ex) / (sigma_hop * math.sqrt(2))))  # [hop_range]

        # Calculate the coefficient of variation of the load CV
        P_hi_o = P_hi_o.sum(dim=0)
        mean_p = P_hi_o.mean()
        std_p = P_hi_o.std(unbiased=False)
        CV_load = std_p / (mean_p + 1e-8)
        L_load = CV_load ** 2
        return L_load