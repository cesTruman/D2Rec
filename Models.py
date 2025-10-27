import os
import numpy as np
import scipy.sparse as sp
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch_scatter import scatter_max

from utility.parser import parse_args
args = parse_args()

if args.gpu_id >= 0 and torch.cuda.is_available():
    device = torch.device(f"cuda:{args.gpu_id}")
else:
    device = torch.device("cpu")

class CrossAttentionBridge(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(CrossAttentionBridge, self).__init__()
        self.embed_dim = embed_dim
        self.attn_A_to_B = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.attn_B_to_A = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.layer_norm_A = nn.LayerNorm(embed_dim)
        self.layer_norm_B = nn.LayerNorm(embed_dim)

    def forward(self, embed_A, embed_B):
        embed_A_seq = embed_A.unsqueeze(1)
        embed_B_seq = embed_B.unsqueeze(1)
        aligned_A, _ = self.attn_A_to_B(query=embed_A_seq, key=embed_B_seq, value=embed_B_seq)
        aligned_A = self.layer_norm_A(aligned_A.squeeze(1) + embed_A)
        aligned_B, _ = self.attn_B_to_A(query=embed_B_seq, key=embed_A_seq, value=embed_A_seq)
        aligned_B = self.layer_norm_B(aligned_B.squeeze(1) + embed_B)
        return aligned_A, aligned_B

class TimeEncoder(nn.Module):
    def __init__(self, in_features, out_features, requires_grad=True):
        super(TimeEncoder, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad = requires_grad
        self.linear.bias.requires_grad = requires_grad
        nn.init.xavier_uniform_(self.linear.weight)
    def forward(self, t):
        return torch.cos(self.linear(t))

class TemporalAwareGNN(nn.Module):
    def __init__(self, n_users, n_items, embed_dim, timestamp_matrix_list):
        super(TemporalAwareGNN, self).__init__()
        self.n_users, self.n_items, self.embed_dim = n_users, n_items, embed_dim
        self.gnn_layers = args.temporal_gnn_layers
        self.num_subgraphs = args.num_subgraphs
        self.user_embeds = nn.ModuleList([nn.Embedding(self.n_users, self.embed_dim) for _ in range(self.num_subgraphs)])
        self.item_embeds = nn.ModuleList([nn.Embedding(self.n_items, self.embed_dim) for _ in range(self.num_subgraphs)])
        for embed in self.user_embeds: nn.init.xavier_uniform_(embed.weight)
        for embed in self.item_embeds: nn.init.xavier_uniform_(embed.weight)
        self.time_encoders = nn.ModuleList([TimeEncoder(in_features=1, out_features=self.embed_dim) for _ in range(self.gnn_layers)])
        self.user_update_mlp = nn.Sequential(nn.Linear(self.embed_dim * 2, self.embed_dim), nn.LeakyReLU(args.leaky), nn.Linear(self.embed_dim, self.embed_dim), nn.LayerNorm(self.embed_dim))
        self.item_update_mlp = nn.Sequential(nn.Linear(self.embed_dim * 2, self.embed_dim), nn.LeakyReLU(args.leaky), nn.Linear(self.embed_dim, self.embed_dim), nn.LayerNorm(self.embed_dim))
        gru_dropout = args.drop_rate if args.gru_layers > 1 else 0
        self.user_gru = nn.GRU(self.embed_dim, self.embed_dim, num_layers=args.gru_layers, batch_first=True, dropout=gru_dropout)
        self.item_gru = nn.GRU(self.embed_dim, self.embed_dim, num_layers=args.gru_layers, batch_first=True, dropout=gru_dropout)
        self.user_attn = nn.MultiheadAttention(self.embed_dim, args.num_attention_heads, batch_first=True)
        self.item_attn = nn.MultiheadAttention(self.embed_dim, args.num_attention_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(self.embed_dim)
        self.sub_graphs = []
        if timestamp_matrix_list and any(mat.nnz > 0 for mat in timestamp_matrix_list):
            min_timestamp = min(mat.data.min() for mat in timestamp_matrix_list if mat.nnz > 0)
        else: min_timestamp = 0
        self.time_scale_factor = 1e6
        for mat in timestamp_matrix_list:
            mat = mat.tocoo()
            if mat.nnz == 0:
                edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                edge_timestamps = torch.empty((0, 1), dtype=torch.float, device=device)
            else:
                edge_index = torch.from_numpy(np.vstack((mat.row, mat.col))).long().to(device)
                timestamps = (mat.data - min_timestamp) / self.time_scale_factor
                edge_timestamps = torch.from_numpy(timestamps).float().view(-1, 1).to(device)
            self.sub_graphs.append({'edge_index': edge_index, 'edge_timestamps': edge_timestamps, 'edge_index_t': torch.stack([edge_index[1], edge_index[0]], dim=0)})
    def perform_temporal_gnn_on_subgraphs(self):
        user_vectors_over_time, item_vectors_over_time = [], []
        for t in range(self.num_subgraphs):
            sub_graph = self.sub_graphs[t]
            edge_index, edge_index_t, edge_timestamps = sub_graph['edge_index'], sub_graph['edge_index_t'], sub_graph['edge_timestamps']
            u_embs_layer = self.user_embeds[t].weight
            i_embs_layer = self.item_embeds[t].weight
            all_user_embs, all_item_embs = [u_embs_layer], [i_embs_layer]
            for l in range(self.gnn_layers):
                if edge_index.shape[1] > 0:
                    time_embs = self.time_encoders[l](edge_timestamps)
                    item_messages = i_embs_layer[edge_index[1]] + time_embs
                    aggregated_msg_for_users = scatter_max(item_messages, edge_index[0], dim=0, dim_size=self.n_users)[0]
                    u_embs_layer_new = self.user_update_mlp(torch.cat([u_embs_layer, aggregated_msg_for_users], dim=1))
                    user_messages = u_embs_layer[edge_index_t[1]] + time_embs
                    aggregated_msg_for_items = scatter_max(user_messages, edge_index_t[0], dim=0, dim_size=self.n_items)[0]
                    i_embs_layer_new = self.item_update_mlp(torch.cat([i_embs_layer, aggregated_msg_for_items], dim=1))
                    u_embs_layer = u_embs_layer_new
                    i_embs_layer = i_embs_layer_new
                all_user_embs.append(u_embs_layer)
                all_item_embs.append(i_embs_layer)
            u_embed_t = torch.sum(torch.stack(all_user_embs, dim=0), dim=0)
            i_embed_t = torch.sum(torch.stack(all_item_embs, dim=0), dim=0)
            user_vectors_over_time.append(u_embed_t)
            item_vectors_over_time.append(i_embed_t)
        user_seq = torch.stack(user_vectors_over_time, dim=1)
        item_seq = torch.stack(item_vectors_over_time, dim=1)
        return user_seq, item_seq
    def perform_sequence_modeling(self, user_seq_batch, item_seq_batch):
        if user_seq_batch.shape[0] > 0:
            user_gru_out, _ = self.user_gru(user_seq_batch)
            user_seq_with_gru = user_gru_out 
            ln_user_seq = self.layer_norm(user_seq_with_gru)
            user_attn_out, _ = self.user_attn(ln_user_seq, ln_user_seq, ln_user_seq)
            final_user_embed = torch.mean(user_attn_out, dim=1)
        else:
            final_user_embed = torch.empty(0, self.embed_dim, device=device)
        if item_seq_batch.shape[0] > 0:
            item_gru_out, _ = self.item_gru(item_seq_batch)
            item_seq_with_gru = item_gru_out
            ln_item_seq = self.layer_norm(item_seq_with_gru)
            item_attn_out, _ = self.item_attn(ln_item_seq, ln_item_seq, ln_item_seq)
            final_item_embed = torch.mean(item_attn_out, dim=1)
        else:
            final_item_embed = torch.empty(0, self.embed_dim, device=device)
        return final_user_embed, final_item_embed

class LLM_GNN(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim, user_init_embedding, item_init_embedding, edge_index):
        super(LLM_GNN, self).__init__()
        self.n_users, self.n_items, self.embedding_dim, self.edge_index, self.n_ui_layers = n_users, n_items, embedding_dim, edge_index, args.layers
        def get_bottleneck_dim(input_dim): return int(input_dim / 2)
        user_feat_dim = user_init_embedding.shape[1]
        self.user_trans = nn.Sequential(nn.Linear(user_feat_dim, get_bottleneck_dim(user_feat_dim)), nn.LeakyReLU(True), nn.Linear(get_bottleneck_dim(user_feat_dim), args.embed_size))
        item_feat_dim = item_init_embedding.shape[1]
        self.item_trans = nn.Sequential(nn.Linear(item_feat_dim, get_bottleneck_dim(item_feat_dim)), nn.LeakyReLU(True), nn.Linear(get_bottleneck_dim(item_feat_dim), args.embed_size))
        for layer in self.user_trans:
            if isinstance(layer, nn.Linear): nn.init.xavier_uniform_(layer.weight)
        for layer in self.item_trans:
            if isinstance(layer, nn.Linear): nn.init.xavier_uniform_(layer.weight)
        self.mask_mlp = nn.Sequential(nn.Linear(args.embed_size * 2, args.embed_size), nn.LeakyReLU(True), nn.Linear(args.embed_size, 1))
        
        self.gumbel_tau = args.gumbel_tau
        
        for layer in self.mask_mlp:
            if isinstance(layer, nn.Linear): nn.init.xavier_uniform_(layer.weight)
        self.user_feats = torch.tensor(user_init_embedding, dtype=torch.float).to(device)
        self.item_feats = torch.tensor(item_init_embedding, dtype=torch.float).to(device)
        self.dropout = nn.Dropout(p=args.drop_rate)
    def mm(self, x, y): return torch.sparse.mm(x, y)
    def _create_gumbel_mask(self, user_embeds, item_embeds):
        all_embeds = torch.cat([user_embeds, item_embeds], dim=0)
        edge_embeds = torch.cat([all_embeds[self.edge_index[0]], all_embeds[self.edge_index[1]]], dim=1)
        edge_logits = self.mask_mlp(edge_embeds).squeeze()
        uniform_noise = torch.rand(edge_logits.size(), device=device)
        gumbel_noise = -torch.log(-torch.log(uniform_noise + 1e-20) + 1e-20)
        return torch.sigmoid((edge_logits + gumbel_noise) / self.gumbel_tau)
    def _apply_mask_and_norm(self, mask_q):
        adj_mat = torch.sparse.FloatTensor(self.edge_index, mask_q, torch.Size([self.n_users + self.n_items, self.n_users + self.n_items])).to(device)
        row_sum = torch.sparse.sum(adj_mat, dim=1).to_dense()
        d_inv_sqrt = torch.pow(row_sum + 1e-8, -0.5).flatten()
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
        norm_edge_weights = mask_q * d_inv_sqrt[self.edge_index[0]] * d_inv_sqrt[self.edge_index[1]]
        return torch.sparse.FloatTensor(self.edge_index, norm_edge_weights, torch.Size([self.n_users + self.n_items, self.n_users + self.n_items])).to(device)
    def _create_dynamic_graph(self, user_embeds, item_embeds):
        gumbel_mask = self._create_gumbel_mask(user_embeds, item_embeds)
        return self._apply_mask_and_norm(gumbel_mask)
    def forward(self):
        u_embeds_l0 = self.dropout(self.user_trans(self.user_feats))
        i_embeds_l0 = self.dropout(self.item_trans(self.item_feats))
        embeddings_l0 = torch.cat([u_embeds_l0, i_embeds_l0], dim=0)
        all_embeddings = [embeddings_l0]
        for layer in range(self.n_ui_layers):
            last_layer_embeddings = all_embeddings[-1]
            last_u_embeds, last_i_embeds = torch.split(last_layer_embeddings, [self.n_users, self.n_items], dim=0)
            current_masked_graph = self._create_dynamic_graph(last_u_embeds, last_i_embeds)
            current_layer_embeddings = self.mm(current_masked_graph, last_layer_embeddings)
            all_embeddings.append(current_layer_embeddings)
        final_embeddings = torch.sum(torch.stack(all_embeddings, dim=1), dim=1)
        return torch.split(final_embeddings, [self.n_users, self.n_items], dim=0)

class MM_Model(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim, user_init_embedding, item_init_embedding, edge_index, adj_matrix, timestamp_matrix_list, subgraph_idx_matrix):
        super(MM_Model, self).__init__()
        
        self.llm_gnn_channel = LLM_GNN(n_users, n_items, embedding_dim, user_init_embedding, item_init_embedding, edge_index)
        self.enable_ta_gnn = args.enable_TA_GNN and timestamp_matrix_list is not None
        if self.enable_ta_gnn:
            self.ta_gnn_channel = TemporalAwareGNN(n_users, n_items, embedding_dim, timestamp_matrix_list)
        
        self.embedding_dim = embedding_dim
        
        self.user_cross_attention = CrossAttentionBridge(embedding_dim, args.num_attention_heads)
        self.item_cross_attention = CrossAttentionBridge(embedding_dim, args.num_attention_heads)

        self.user_gate = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            nn.Sigmoid()
        )
        self.item_gate = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            nn.Sigmoid()
        )

    def forward(self, users=None, pos_items=None, neg_items=None, is_training=True):
        u_llm_all, i_llm_all = self.llm_gnn_channel()
        
        if self.enable_ta_gnn:
            user_seq_full, item_seq_full = self.ta_gnn_channel.perform_temporal_gnn_on_subgraphs()
        else:
            u_ta_all = torch.zeros_like(u_llm_all)
            i_ta_all = torch.zeros_like(i_llm_all)

        if is_training:
            users_in_batch = torch.LongTensor(users).unique().to(device)
            items_in_batch = torch.cat([torch.LongTensor(pos_items), torch.LongTensor(neg_items)]).unique().to(device)

            u_llm = u_llm_all[users]
            p_llm = i_llm_all[pos_items]
            n_llm = i_llm_all[neg_items]
            i_llm = i_llm_all[items_in_batch]

            if self.enable_ta_gnn:
                user_seq_batch = user_seq_full[users_in_batch]
                item_seq_batch = item_seq_full[items_in_batch]
                u_ta_batch, i_ta_batch = self.ta_gnn_channel.perform_sequence_modeling(user_seq_batch, item_seq_batch)
                
                u_ta_all_batch = torch.zeros(self.ta_gnn_channel.n_users, self.embedding_dim, device=device)
                i_ta_all_batch = torch.zeros(self.ta_gnn_channel.n_items, self.embedding_dim, device=device)
                u_ta_all_batch[users_in_batch] = u_ta_batch
                i_ta_all_batch[items_in_batch] = i_ta_batch

                u_ta = u_ta_all_batch[users]
                p_ta = i_ta_all_batch[pos_items]
                n_ta = i_ta_all_batch[neg_items]
                i_ta = i_ta_all_batch[items_in_batch]
            else:
                u_ta, p_ta, n_ta, i_ta = torch.zeros_like(u_llm), torch.zeros_like(p_llm), torch.zeros_like(n_llm), torch.zeros_like(i_llm)

            u_ta_aligned, u_llm_aligned = self.user_cross_attention(u_ta, u_llm)
            i_ta_aligned_batch, i_llm_aligned_batch = self.item_cross_attention(i_ta, i_llm)
            
            gate_u = self.user_gate(torch.cat([u_ta_aligned, u_llm_aligned], dim=1))
            fused_u = gate_u * u_ta_aligned + (1 - gate_u) * u_llm_aligned

            item_map = {item_id.item(): i for i, item_id in enumerate(items_in_batch)}
            pos_indices = [item_map[i] for i in pos_items]
            neg_indices = [item_map[i] for i in neg_items]

            p_ta_aligned = i_ta_aligned_batch[pos_indices]
            p_llm_aligned = i_llm_aligned_batch[pos_indices]
            n_ta_aligned = i_ta_aligned_batch[neg_indices]
            n_llm_aligned = i_llm_aligned_batch[neg_indices]

            gate_p = self.item_gate(torch.cat([p_ta_aligned, p_llm_aligned], dim=1))
            fused_p = gate_p * p_ta_aligned + (1 - gate_p) * p_llm_aligned
            
            gate_n = self.item_gate(torch.cat([n_ta_aligned, n_llm_aligned], dim=1))
            fused_n = gate_n * n_ta_aligned + (1 - gate_n) * n_llm_aligned
            
            return {
                'u_ta': u_ta, 'p_ta': p_ta, 'n_ta': n_ta,
                'u_llm': u_llm, 'p_llm': p_llm, 'n_llm': n_llm,
                'i_ta': i_ta, 'i_llm': i_llm,
                'u_ta_aligned': u_ta_aligned, 'u_llm_aligned': u_llm_aligned,
                'i_ta_aligned': i_ta_aligned_batch, 'i_llm_aligned': i_llm_aligned_batch,
                'fused_u': fused_u, 'fused_p': fused_p, 'fused_n': fused_n
            }

        else:
            if self.enable_ta_gnn:
                u_ta_all = torch.zeros(self.ta_gnn_channel.n_users, self.embedding_dim, device=device)
                i_ta_all = torch.zeros(self.ta_gnn_channel.n_items, self.embedding_dim, device=device)
                
                for user_chunk in torch.split(torch.arange(self.ta_gnn_channel.n_users, device=device), 1024):
                    user_seq_chunk = user_seq_full[user_chunk]
                    u_ta_chunk, _ = self.ta_gnn_channel.perform_sequence_modeling(user_seq_chunk, torch.empty(0, args.num_subgraphs, self.embedding_dim, device=device))
                    u_ta_all[user_chunk] = u_ta_chunk
                
                for item_chunk in torch.split(torch.arange(self.ta_gnn_channel.n_items, device=device), 1024):
                    item_seq_chunk = item_seq_full[item_chunk]
                    _, i_ta_chunk = self.ta_gnn_channel.perform_sequence_modeling(torch.empty(0, args.num_subgraphs, self.embedding_dim, device=device), item_seq_chunk)
                    i_ta_all[item_chunk] = i_ta_chunk
            
            u_ta_aligned_all, u_llm_aligned_all = self.user_cross_attention(u_ta_all, u_llm_all)
            i_ta_aligned_all, i_llm_aligned_all = self.item_cross_attention(i_ta_all, i_llm_all)
            
            gate_u_all = self.user_gate(torch.cat([u_ta_aligned_all, u_llm_aligned_all], dim=1))
            fused_u_all = gate_u_all * u_ta_aligned_all + (1 - gate_u_all) * u_llm_aligned_all
            
            gate_i_all = self.item_gate(torch.cat([i_ta_aligned_all, i_llm_aligned_all], dim=1))
            fused_i_all = gate_i_all * i_ta_aligned_all + (1 - gate_i_all) * i_llm_aligned_all
            
            return fused_u_all, fused_i_all