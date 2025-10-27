import os
from datetime import datetime
import math
import random
import sys
from time import time
from tqdm import tqdm
import pickle
import numpy as np
import scipy.sparse as sp

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from utility.parser import parse_args
from Models import MM_Model
from utility.batch_test import test_torch
from utility.logging import Logger
from utility.load_data import Data

args = parse_args()
if args.gpu_id >= 0 and torch.cuda.is_available():
    device = torch.device(f"cuda:{args.gpu_id}")
    print(f"Using GPU: {device}")
else:
    device = torch.device("cpu")
    print("Using CPU")

data_generator = Data(path=args.data_path + args.dataset, batch_size=args.batch_size)

class Trainer(object):
    def __init__(self, data_config):
        self.task_name = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{args.dataset}"
        self.logger = Logger(filename=self.task_name, is_debug=False)
        self.logger.logging(f"PID: {os.getpid()}")
        self.logger.logging(str(args))

        self.save_dir = f"./checkpoints/{self.task_name}/"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            print(f"Created checkpoint directory: {self.save_dir}")
        self.best_model_path = os.path.join(self.save_dir, 'best_model.pt')
        
        self.lr = args.lr
        self.emb_dim = args.embed_size
        self.batch_size = args.batch_size
        self.l2_reg = args.l2_reg
        self.ssl_reg = args.ssl_reg
        self.feat_reg = args.feat_reg
        self.pred_reg = args.pred_reg
        self.unique_reg = args.unique_reg
        self.ssl_temp = args.ssl_temp
        self.pred_temp = args.pred_temp
        self.n_users = data_generator.n_users
        self.n_items = data_generator.n_items
        self.user_init_embedding = pickle.load(open(f"{args.data_path}{args.dataset}/user_embedding.pkl", 'rb'))
        self.item_init_embedding = pickle.load(open(f"{args.data_path}{args.dataset}/item_embedding.pkl", 'rb'))
        try:
            self.timestamp_matrix_list = pickle.load(open(f"{args.data_path}{args.dataset}/timestamp_matrix.pkl", 'rb'))
        except FileNotFoundError:
            self.logger.logging("未找到时间戳矩阵列表文件，TA-GNN模块将不会被启用。")
            self.timestamp_matrix_list = None
        self.adj_matrix = data_generator.R.tocsr()
        train_mat_coo = self.adj_matrix.tocoo()
        user_ids = torch.LongTensor(train_mat_coo.row)
        item_ids = torch.LongTensor(train_mat_coo.col) + self.n_users
        self.edge_index = torch.stack([torch.cat([user_ids, item_ids]), torch.cat([item_ids, user_ids])], dim=1).t().contiguous().to(device)
        self.model_mm = MM_Model(self.n_users, self.n_items, self.emb_dim, 
                                 self.user_init_embedding, self.item_init_embedding, 
                                 self.edge_index, self.adj_matrix,
                                 self.timestamp_matrix_list, 
                                 None).to(device)
        self.optimizer = optim.AdamW(self.model_mm.parameters(), lr=self.lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=args.epoch, eta_min=1e-6)

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(users * pos_items, dim=1)
        neg_scores = torch.sum(users * neg_items, dim=1)
        return F.softplus(neg_scores - pos_scores).mean()
    def info_nce_loss(self, embed1, embed2):
        norm_embed1 = F.normalize(embed1, p=2, dim=1)
        norm_embed2 = F.normalize(embed2, p=2, dim=1)
        pos_score = torch.sum(norm_embed1 * norm_embed2, dim=1)
        ttl_score = torch.matmul(norm_embed1, norm_embed2.t())
        pos_score = torch.exp(pos_score / self.ssl_temp)
        ttl_score = torch.exp(ttl_score / self.ssl_temp).sum(dim=1)
        return -torch.log(pos_score / (ttl_score + 1e-8)).mean()
    def feature_alignment_loss(self, u_aligned_a, u_aligned_b, i_aligned_a, i_aligned_b):
        loss_user = F.mse_loss(u_aligned_a, u_aligned_b)
        loss_item = F.mse_loss(i_aligned_a, i_aligned_b)
        return loss_user + loss_item
    def prediction_alignment_loss(self, u_a, p_a, n_a, u_b, p_b, n_b):
        scores_a_pos = (u_a * p_a).sum(dim=1)
        scores_a_neg = (u_a * n_a).sum(dim=1)
        scores_b_pos = (u_b * p_b).sum(dim=1)
        scores_b_neg = (u_b * n_b).sum(dim=1)
        pred_a = torch.stack([scores_a_pos, scores_a_neg], dim=1)
        pred_b = torch.stack([scores_b_pos, scores_b_neg], dim=1)
        prob_a = F.softmax(pred_a / self.pred_temp, dim=1)
        prob_b = F.log_softmax(pred_b / self.pred_temp, dim=1)
        kl_div_ab = F.kl_div(prob_b, prob_a, reduction='batchmean')
        prob_a_log = F.log_softmax(pred_a / self.pred_temp, dim=1)
        prob_b_no_log = F.softmax(pred_b / self.pred_temp, dim=1)
        kl_div_ba = F.kl_div(prob_a_log, prob_b_no_log, reduction='batchmean')
        return (kl_div_ab + kl_div_ba) / 2
    def uniqueness_loss(self, u_a, u_b, i_a, i_b):
        loss_user = -F.mse_loss(u_a, u_b)
        loss_item = -F.mse_loss(i_a, i_b)
        return loss_user + loss_item
    def param_regularization_loss(self):
        l2_loss = 0.
        for param in self.model_mm.parameters():
            l2_loss += torch.sum(param.pow(2))
        return l2_loss / 2

    def train(self):
        stopping_step = 0
        best_recall_20 = 0.0
        best_performance = {}

        for epoch in range(args.epoch):
            t1 = time()
            loss_log = {'total': 0., 'rec': 0., 'param': 0., 'infonce': 0., 'feat': 0., 'pred': 0., 'unique': 0.}
            n_batch = data_generator.n_train // self.batch_size + 1
            for _ in tqdm(range(n_batch), desc=f"Epoch {epoch+1}/{args.epoch}", ncols=100, disable=None):
                self.model_mm.train()
                users, pos_items, neg_items = data_generator.sample()
                embeds_dict = self.model_mm(users, pos_items, neg_items, is_training=True)
                l_rec = self.bpr_loss(embeds_dict['fused_u'], embeds_dict['fused_p'], embeds_dict['fused_n'])
                l_feat = self.feature_alignment_loss(embeds_dict['u_ta_aligned'], embeds_dict['u_llm_aligned'], embeds_dict['i_ta_aligned'], embeds_dict['i_llm_aligned'])
                l_pred = self.prediction_alignment_loss(embeds_dict['u_ta'], embeds_dict['p_ta'], embeds_dict['n_ta'], embeds_dict['u_llm'], embeds_dict['p_llm'], embeds_dict['n_llm'])
                l_param = self.param_regularization_loss()
                l_unique = self.uniqueness_loss(embeds_dict['u_ta'], embeds_dict['u_llm'], embeds_dict['i_ta'], embeds_dict['i_llm'])
                l_infonce = 0.
                if self.model_mm.enable_ta_gnn:
                    l_infonce_ta = self.info_nce_loss(embeds_dict['u_ta'], embeds_dict['p_ta'])
                    l_infonce_llm = self.info_nce_loss(embeds_dict['u_llm'], embeds_dict['p_llm'])
                    l_infonce = l_infonce_ta + l_infonce_llm
                total_loss = (l_rec + self.l2_reg * l_param + self.ssl_reg * l_infonce + self.feat_reg * l_feat + self.pred_reg * l_pred + self.unique_reg * l_unique)
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_mm.parameters(), max_norm=1.0)
                self.optimizer.step()
                loss_log['total'] += total_loss.item()
                loss_log['rec'] += l_rec.item()
                loss_log['param'] += l_param.item()
                loss_log['infonce'] += l_infonce.item() if isinstance(l_infonce, torch.Tensor) else l_infonce
                loss_log['feat'] += l_feat.item()
                loss_log['pred'] += l_pred.item()
                loss_log['unique'] += l_unique.item()

            t2 = time()
            users_to_test = list(data_generator.test_set.keys())
            ret = self.test(users_to_test, is_val=False)
            t3 = time()
            current_lr = self.optimizer.param_groups[0]['lr']
            loss_str = f"Epoch {epoch+1} [{t2-t1:.1f}s + {t3-t2:.1f}s], lr=[{current_lr:.6f}]\n"
            loss_str += f"\tTotal Loss: {loss_log['total']/n_batch:.4f}"
            perf_str = (f"\tRecall@[10, 20, 40]: [{ret['recall'][0]:.5f}, {ret['recall'][1]:.5f}, {ret['recall'][2]:.5f}]\n"
                        f"\tNDCG@[10, 20, 40]:   [{ret['ndcg'][0]:.5f}, {ret['ndcg'][1]:.5f}, {ret['ndcg'][2]:.5f}]")
            self.logger.logging(loss_str + perf_str)

            if ret['recall'][1] > best_recall_20:
                best_recall_20 = ret['recall'][1]
                stopping_step = 0
                self.logger.logging("... New best performance found!")
                best_performance = {'epoch': epoch + 1, 'recall': ret['recall'], 'ndcg': ret['ndcg']}
                
                torch.save(self.model_mm.state_dict(), self.best_model_path)
                self.logger.logging(f"Model saved to {self.best_model_path}")

            else:
                stopping_step += 1
                if stopping_step >= args.early_stopping_patience:
                    self.logger.logging(f"Early stopping at epoch {epoch+1}...")
                    break
            
            self.scheduler.step()

        self.logger.logging("\n--- Final Best Performance ---")
        if best_performance:
            perf_str = (f"Achieved at Epoch: {best_performance['epoch']}\n"
                        f"\tBest Recall@[10, 20, 40]: [{best_performance['recall'][0]:.5f}, {best_performance['recall'][1]:.5f}, {best_performance['recall'][2]:.5f}]\n"
                        f"\tBest NDCG@[10, 20, 40]:   [{best_performance['ndcg'][0]:.5f}, {best_performance['ndcg'][1]:.5f}, {best_performance['ndcg'][2]:.5f}]")
            self.logger.logging(perf_str)
        self.logger.logging(f"The best model has been saved at: {self.best_model_path}")

    def test(self, users_to_test, is_val):
        self.model_mm.eval()
        with torch.no_grad():
            final_user_embeds, final_item_embeds = self.model_mm(is_training=False)
        return test_torch(final_user_embeds, final_item_embeds, users_to_test, 
                          data_generator=data_generator, 
                          is_val=is_val,
                          Ks=eval(args.Ks))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    set_seed(args.seed)
    trainer = Trainer(data_config={})
    trainer.train()