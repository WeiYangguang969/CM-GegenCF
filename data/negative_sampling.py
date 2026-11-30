"""
Negative Sampling & Full-Ranking Candidate Masking Module.
In full-ranking evaluation (Section 10.1 & Mem-GF Section V-A), every test user
is ranked over all items in the catalog not observed in that user's training history.
Also provides explicit negative feedback construction for sign-aware robustness analysis.
"""
import numpy as np
import scipy.sparse as sp

def sample_uniform_negatives(R_train: sp.csr_matrix, n_neg_per_pos: int = 1, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_u, n_i = R_train.shape
    neg_rows, neg_cols = [], []
    for u in range(n_u):
        pos_items = set(R_train.indices[R_train.indptr[u]:R_train.indptr[u + 1]])
        n_need = len(pos_items) * n_neg_per_pos
        if n_need == 0:
            continue
        sampled = []
        while len(sampled) < n_need:
            cand = int(rng.integers(0, n_i))
            if cand not in pos_items:
                sampled.append(cand)
        neg_rows.extend([u] * n_need)
        neg_cols.extend(sampled)
    return sp.csr_matrix(
        (np.ones(len(neg_rows), dtype=np.float32), (neg_rows, neg_cols)),
        shape=(n_u, n_i), dtype=np.float32
    )
