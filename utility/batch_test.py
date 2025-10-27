import torch
import numpy as np
from tqdm import tqdm
from utility.parser import parse_args
import utility.metrics as metrics

args = parse_args()

def test_torch_gpu(ua_embeddings, ia_embeddings, users_to_test, data_generator, Ks=None, is_val=False):
    if Ks is None:
        Ks = eval(args.Ks)
    
    device = ua_embeddings.device
    n_test_users = len(users_to_test)
    n_items = data_generator.n_items
    K_max = max(Ks)
    
    results = {'precision': np.zeros(len(Ks)), 'recall': np.zeros(len(Ks)), 'ndcg': np.zeros(len(Ks)), 'hit_ratio': np.zeros(len(Ks))}

    train_user_dict = data_generator.train_items
    test_user_dict = data_generator.val_set if is_val else data_generator.test_set
    
    u_batch_size = args.batch_size * 2
    n_user_batches = (n_test_users + u_batch_size - 1) // u_batch_size
    
    count = 0
    with torch.no_grad():
        for u_batch_id in tqdm(range(n_user_batches), desc="GPU Testing", ncols=100):
            start = u_batch_id * u_batch_size
            end = (u_batch_id + 1) * u_batch_size
            
            user_batch_ids = users_to_test[start:end]
            if not user_batch_ids: continue
            
            user_batch_tensor = torch.tensor(user_batch_ids, device=device).long()
            u_g_embeddings = ua_embeddings[user_batch_tensor]
            rate_batch = torch.matmul(u_g_embeddings, ia_embeddings.t())
            
            batch_train_items = [train_user_dict.get(u, []) for u in user_batch_ids]
            max_train_len = max(len(items) for items in batch_train_items) if batch_train_items else 0
            if max_train_len > 0:
                user_indices, item_indices = [], []
                for i, items in enumerate(batch_train_items):
                    user_indices.extend([i] * len(items))
                    item_indices.extend(items)
                
                mask_user_indices = torch.tensor(user_indices, device=device).long()
                mask_item_indices = torch.tensor(item_indices, device=device).long()
                rate_batch.index_put_((mask_user_indices, mask_item_indices), torch.tensor(-torch.inf, device=device))

            _, topk_indices = torch.topk(rate_batch, k=K_max, dim=1)
            topk_indices_cpu = topk_indices.cpu().numpy()
            batch_pos_items = [test_user_dict.get(u, []) for u in user_batch_ids]

            for i in range(len(user_batch_ids)):
                pos_items = batch_pos_items[i]
                if not pos_items: continue
                
                pos_set = set(pos_items)
                r = [1 if item_id in pos_set else 0 for item_id in topk_indices_cpu[i]]
                
                for ki, K in enumerate(Ks):
                    r_k = r[:K]
                    results['precision'][ki] += metrics.precision_at_k(r_k, K)
                    results['recall'][ki] += metrics.recall_at_k(r_k, K, len(pos_items))
                    results['ndcg'][ki] += metrics.ndcg_at_k(r_k, K)
                    results['hit_ratio'][ki] += metrics.hit_at_k(r_k, K)
            
            count += len(user_batch_ids)

    assert count == n_test_users
    return {metric: res / n_test_users for metric, res in results.items()}

test_torch = test_torch_gpu