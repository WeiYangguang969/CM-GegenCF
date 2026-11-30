"""Historical Bernoulli dropout used only for fixed model calibration.

Validation splits and experiment corruption live in experiments.paper_protocol.
The calibration sampling rule is retained for numerical compatibility.
"""
import numpy as np
import scipy.sparse as sp

def perturb_edge_dropout(R_train: sp.csr_matrix, drop_rate: float, seed: int = 42) -> sp.csr_matrix:
    """
    Randomly drops a fraction `drop_rate` of observed training edges to evaluate
    sparsity and missing-interaction robustness.
    """
    if drop_rate <= 0.0:
        return R_train.copy()
    rng = np.random.default_rng(seed)
    R_coo = R_train.tocoo()
    keep_mask = rng.random(len(R_coo.data)) >= drop_rate
    R_sub = sp.csr_matrix(
        (R_coo.data[keep_mask], (R_coo.row[keep_mask], R_coo.col[keep_mask])),
        shape=R_train.shape, dtype=np.float32
    )
    R_sub.sort_indices()
    return R_sub
