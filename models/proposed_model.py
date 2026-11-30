"""Degree-calibrated local and low-rank spectral corrections for recommendation.

The score combines cavity propagation, localized second-order correction,
heuristic damping and an optional low-rank resolvent correction. Local and
spectral outputs are not orthogonally separated. Historical parameter names
remain compatible with saved configurations; they do not imply optimality.
"""
import time
import ctypes
import numpy as np
import scipy.sparse as sp
from models.mathematical_modules import (
    lib,
    build_normalized_bipartite_operator,
    apply_woodbury_resolvent_inplace,
)


class CMGegenCF:
    def __init__(
        self,
        alpha: float = 0.50,
        power: float = 0.90,
        eta_in: float = 0.45,
        eta_out: float = 0.25,
        w2_loc: float = 0.25,
        w2_spec: float = 0.08,
        m_keep: int = 128,
        svd_rank: int = 48,
        sure_clip_min: float = 0.75,
        sure_clip_max: float = 1.35,
        c_morozov: float = 0.05,
        gegenbauer_alpha: float = 1.0,
        tau_gegen: float = 0.08,
        r_res: int = 48,
        mu_res: float = 0.25,
        gamma_res: float = 0.0,
    ):
        self.alpha = alpha
        self.power = power
        self.eta_in = eta_in
        self.eta_out = eta_out
        self.w2_loc = w2_loc
        self.w2_spec = w2_spec
        self.m_keep = m_keep
        self.svd_rank = svd_rank
        self.sure_clip_min = sure_clip_min
        self.sure_clip_max = sure_clip_max
        self.c_morozov = c_morozov
        self.gegenbauer_alpha = gegenbauer_alpha
        self.tau_gegen = tau_gegen
        self.r_res = r_res
        self.mu_res = mu_res
        self.gamma_res = gamma_res
        self.op_data = None
        self.w_in = None
        self.w_out = None
        self.lam_norm = None
        self.prep_time = 0.0

    def fit(self, R_fit: sp.csr_matrix):
        t0 = time.perf_counter()
        self.op_data = build_normalized_bipartite_operator(
            R_fit,
            alpha=self.alpha,
            power=self.power,
            svd_rank=self.svd_rank,
            eta_in=self.eta_in,
            eta_out=self.eta_out,
            m_keep=self.m_keep,
            c_morozov=self.c_morozov,
            gegenbauer_alpha=self.gegenbauer_alpha,
            tau_gegen=self.tau_gegen,
            r_res=self.r_res,
            mu_res=self.mu_res,
            gamma_res=self.gamma_res,
        )
        i_deg = self.op_data["i_deg"]
        self.w_in = np.ascontiguousarray(np.power(i_deg, -self.eta_in), dtype=np.float32)
        self.w_out = np.ascontiguousarray(np.power(i_deg, self.eta_out), dtype=np.float32)
        self.lam_norm = self.op_data["gegenbauer_gains"]
        self.prep_time = time.perf_counter() - t0
        return self

    def compute_scoring_bases(self, R_eval_batch: sp.csr_matrix):
        """Return B2, B3, B4 and damping, without the unused GF-CF projection.

        B2 is normalized first-hop cavity propagation, B3 the localized
        second-order correction, and B4 the low-rank spectral correction.
        Fixed fitting anchors avoid intentional evaluation-batch dependence;
        floating-point results need not be bitwise identical across batches.
        """
        return self._compute_bases(R_eval_batch, include_baseline=False)

    def compute_batch_bases(self, R_eval_batch: sp.csr_matrix):
        """Compatibility diagnostic API: X1_raw, X2_raw, B2, B3, B4, B5, damping.

        B5 is an independent GF-CF baseline signal. It is retained only for
        callers requesting diagnostics and is not part of this model's score.
        """
        return self._compute_bases(R_eval_batch, include_baseline=True)

    def _compute_bases(self, R_eval_batch: sp.csr_matrix, *, include_baseline: bool):
        """Share graph propagation between scoring and diagnostic entry points."""
        if not R_eval_batch.has_sorted_indices:
            R_eval_batch = R_eval_batch.copy()
            R_eval_batch.sort_indices()
        B = R_eval_batch.shape[0]
        R_bar = self.op_data["R_bar"]
        R_bar_T = self.op_data["R_bar_T"]
        n_u_fit, n_i = R_bar.shape
        s_morozov = self.op_data["s_morozov"]
        vt_svd = self.op_data["vt_svd"]
        s_svd = self.op_data["s_svd"]
        r_rank = vt_svd.shape[0]

        X1_raw = np.empty((B, n_i), dtype=np.float32)
        X2_raw = np.empty((B, n_i), dtype=np.float32)
        X1_cav = np.empty((B, n_i), dtype=np.float32)
        X2_cav_loc = np.empty((B, n_i), dtype=np.float32)

        lib.fast_cavity_1hop_and_2hop(
            B, n_u_fit, n_i, self.m_keep,
            R_eval_batch.indptr, R_eval_batch.indices, R_eval_batch.data,
            self.w_in,
            R_bar_T.indptr, R_bar_T.indices, R_bar_T.data,
            R_bar.indptr, R_bar.indices, R_bar.data,
            self.op_data["d_I2"], self.op_data["d_U2"],
            X1_raw, X2_raw, X1_cav, X2_cav_loc,
        )

        inv_s_mor = float(1.0 / s_morozov)
        inv_s_mor_sq = float(1.0 / (s_morozov * s_morozov))
        d_u_eval = np.ascontiguousarray(np.array(R_eval_batch.sum(axis=1)).flatten(), dtype=np.float32)

        B2 = np.empty((B, n_i), dtype=np.float32)
        B3 = np.empty((B, n_i), dtype=np.float32)
        B4 = np.empty((B, n_i), dtype=np.float32)
        alpha_u = np.empty(B, dtype=np.float32)

        lib.fast_cm_gegencf_bases_and_sure(
            B, n_i, r_rank,
            R_eval_batch.indptr, R_eval_batch.indices, R_eval_batch.data,
            self.w_in, self.op_data["d_I2"], s_svd,
            X1_cav, X2_cav_loc,
            ctypes.c_float(inv_s_mor), ctypes.c_float(inv_s_mor_sq),
            vt_svd, self.lam_norm, self.w_out,
            d_u_eval,
            ctypes.c_float(float(self.op_data["mean_rho_fit"])),
            ctypes.c_float(float(self.op_data["mean_log_du_fit"])),
            ctypes.c_float(float(self.sure_clip_min)),
            ctypes.c_float(float(self.sure_clip_max)),
            B2, B3, B4, alpha_u,
        )

        if not include_baseline:
            return B2, B3, B4, alpha_u

        i_deg = self.op_data["i_deg"]
        d_i_a = np.ascontiguousarray(np.power(i_deg, self.alpha), dtype=np.float32)
        d_i_inva = np.ascontiguousarray(np.power(i_deg, -self.alpha), dtype=np.float32)
        B5 = np.empty((B, n_i), dtype=np.float32)
        lib.fast_sparse_spectral_projection(
            B, n_i, r_rank,
            R_eval_batch.indptr, R_eval_batch.indices, R_eval_batch.data,
            d_i_a, vt_svd, s_svd, d_i_inva, B5,
        )
        return X1_raw, X2_raw, B2, B3, B4, B5, alpha_u

    def predict_batch(self, R_eval_batch: sp.csr_matrix) -> np.ndarray:
        if not R_eval_batch.has_sorted_indices:
            R_eval_batch = R_eval_batch.copy()
            R_eval_batch.sort_indices()
        B2, B3, B4, alpha_u = self.compute_scoring_bases(R_eval_batch)
        a_u = alpha_u[:, None]
        scores = np.ascontiguousarray(B2 - (self.w2_loc * a_u) * B3 - (self.w2_spec * a_u) * B4, dtype=np.float32)
        apply_woodbury_resolvent_inplace(R_eval_batch, self.w_in, self.op_data, scores, self.w_out)
        return scores
