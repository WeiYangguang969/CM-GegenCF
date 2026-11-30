"""
Full-Ranking Evaluation Wrapper (evaluation/metrics.py).
"""
import numpy as np
import scipy.sparse as sp
from models.mathematical_modules import lib

def evaluate_single_model_full_ranking(scores: np.ndarray, R_tr_b: sp.csr_matrix, R_ts_b: sp.csr_matrix):
    B, N_i = scores.shape
    r10 = np.zeros(B, dtype=np.float64)
    n10 = np.zeros(B, dtype=np.float64)
    r20 = np.zeros(B, dtype=np.float64)
    n20 = np.zeros(B, dtype=np.float64)
    lib.eval_batch_top20(
        np.ascontiguousarray(scores, dtype=np.float32),
        R_tr_b.indptr.astype(np.int32), R_tr_b.indices.astype(np.int32),
        R_ts_b.indptr.astype(np.int32), R_ts_b.indices.astype(np.int32),
        B, N_i, r10, n10, r20, n20
    )
    return r10, n10, r20, n20
