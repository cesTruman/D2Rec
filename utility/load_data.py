import numpy as np
import random as rd
import scipy.sparse as sp
from time import time
import json
from utility.parser import parse_args
args = parse_args()

class Data(object):
    def __init__(self, path, batch_size):
        self.path = path
        self.batch_size = batch_size
        train_file, val_file, test_file = path + '/train.json', path + '/val.json', path + '/test.json'
        self.n_users, self.n_items, self.n_train, self.n_test, self.n_val = 0, 0, 0, 0, 0
        self.neg_pools, self.exist_users = {}, []
        train, test, val = json.load(open(train_file)), json.load(open(test_file)), json.load(open(val_file))
        for uid, items in train.items():
            if len(items) == 0: continue
            uid = int(uid)
            self.exist_users.append(uid)
            if items: self.n_items = max(self.n_items, max(items))
            self.n_users = max(self.n_users, uid)
            self.n_train += len(items)
        for uid, items in test.items():
            uid = int(uid)
            if items: self.n_items, self.n_test = max(self.n_items, max(items)), self.n_test + len(items)
        for uid, items in val.items():
            uid = int(uid)
            if items: self.n_items, self.n_val = max(self.n_items, max(items)), self.n_val + len(items)
        self.n_items += 1
        self.n_users += 1
        self.print_statistics()
        self.R = sp.dok_matrix((self.n_users, self.n_items), dtype=np.float32)
        self.train_items, self.test_set, self.val_set = {}, {}, {}
        for uid, train_items in train.items():
            if len(train_items) == 0: continue
            uid = int(uid)
            for i in train_items: self.R[uid, i] = 1.
            self.train_items[uid] = train_items
        for uid, test_items in test.items():
            if len(test_items) == 0: continue
            self.test_set[int(uid)] = test_items
        for uid, val_items in val.items():
            if len(val_items) == 0: continue
            self.val_set[int(uid)] = val_items
    def sample(self):
        users = rd.sample(self.exist_users, self.batch_size) if self.batch_size <= len(self.exist_users) else [rd.choice(self.exist_users) for _ in range(self.batch_size)]
        def sample_pos_items_for_u(u, num):
            pos_items = self.train_items[u]
            return rd.sample(pos_items, num) if len(pos_items) >= num else rd.choices(pos_items, k=num)
        def sample_neg_items_for_u(u, num):
            neg_items = []
            while len(neg_items) < num:
                neg_id = np.random.randint(low=0, high=self.n_items, size=1)[0]
                if neg_id not in self.train_items[u]: neg_items.append(neg_id)
            return neg_items
        pos_items, neg_items = [], []
        for u in users:
            pos_items.extend(sample_pos_items_for_u(u, 1))
            neg_items.extend(sample_neg_items_for_u(u, 1))
        return users, pos_items, neg_items
    def print_statistics(self):
        print(f'n_users={self.n_users}, n_items={self.n_items}')
        print(f'n_interactions={self.n_train + self.n_test + self.n_val}')
        print(f'n_train={self.n_train}, n_test={self.n_test}, n_val={self.n_val}')
        print(f'sparsity={(self.n_train + self.n_test + self.n_val)/(self.n_users * self.n_items):.5f}')