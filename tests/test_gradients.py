import unittest
import numpy as np
import scipy.sparse as sp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mathematical_modules import (
    lib,
    build_normalized_bipartite_operator,
)
from models.proposed_model import CMGegenCF
from trainers.optimizer import MorozovSUREOptimizer
from scripts.verify_mathematical_claims import (
    check_nonbacktracking_tail_bound,
    native_counterexample,
)


class TestMathematicalIdentities(unittest.TestCase):
    def test_cavity_exact_zero_diagonal_identity(self):
        """
        Checks that 1-hop cavity projection removes the item self-loop term,
        matching explicit zero-diagonal (P_tilde - diag(P_tilde)) multiplication to machine precision.
        """
        rng = np.random.default_rng(123)
        R = sp.random(60, 80, density=0.15, format="csr", dtype=np.float32, random_state=rng)
        R.data[:] = 1.0
        R.sort_indices()
        op_data = build_normalized_bipartite_operator(R, alpha=0.5, power=0.9, svd_rank=12)
        R_bar = op_data["R_bar"]
        R_bar_T = op_data["R_bar_T"]
        P_dense = (R_bar.T @ R_bar).toarray()
        np.fill_diagonal(P_dense, 0.0)

        B = 15
        R_u = R[:B].tocsr()
        R_u.sort_indices()
        w_in = np.ones(80, dtype=np.float32)
        X1_raw = np.empty((B, 80), dtype=np.float32)
        X2_raw = np.empty((B, 80), dtype=np.float32)
        X1_cav = np.empty((B, 80), dtype=np.float32)
        X2_cav_loc = np.empty((B, 80), dtype=np.float32)

        lib.fast_cavity_1hop_and_2hop(
            B, 60, 80, 80,
            R_u.indptr, R_u.indices, R_u.data,
            w_in,
            R_bar_T.indptr, R_bar_T.indices, R_bar_T.data,
            R_bar.indptr, R_bar.indices, R_bar.data,
            op_data["d_I2"], op_data["d_U2"],
            X1_raw, X2_raw, X1_cav, X2_cav_loc,
        )
        exact_no_loop = R_u.toarray() @ P_dense
        max_err = np.max(np.abs(X1_cav - exact_no_loop))
        self.assertLess(max_err, 1e-5)

    def test_scale_and_filter_parameters_change_forward_scores(self):
        """
        Changing each heuristic scale/filter parameter affects this forward pass.
        This checks numerical wiring, not discrepancy-principle or risk optimality.
        """
        rng = np.random.default_rng(77)
        R = sp.random(70, 90, density=0.12, format="csr", dtype=np.float32, random_state=rng)
        R.data[:] = 1.0
        R.sort_indices()

        m1 = CMGegenCF(svd_rank=12, m_keep=32, c_morozov=0.02, tau_gegen=0.02).fit(R)
        s1 = m1.predict_batch(R[:10])
        for parameter, changes in [
            ("scale", {"c_morozov": 0.50, "tau_gegen": 0.02}),
            ("filter", {"c_morozov": 0.02, "tau_gegen": 0.15}),
        ]:
            with self.subTest(parameter=parameter):
                model = CMGegenCF(svd_rank=12, m_keep=32, **changes).fit(R)
                scores = model.predict_batch(R[:10])
                self.assertTrue(np.isfinite(scores).all())
                self.assertGreater(float(np.max(np.abs(s1 - scores))), 1e-4)

    def test_sparse_cavity_projection_matches_dense_projection(self):
        """
        Check the sparse singular-vector projection identity within FP32 tolerance.
        This identity does not establish an error bound for Top-M NB4 propagation.
        """
        rng = np.random.default_rng(99)
        R = sp.random(50, 60, density=0.18, format="csr", dtype=np.float32, random_state=rng)
        R.data[:] = 1.0
        R.sort_indices()
        r_rank = 10
        op = build_normalized_bipartite_operator(R, alpha=0.5, power=0.9, svd_rank=r_rank + 1)
        R_bar = op["R_bar"]
        d_I2 = op["d_I2"].astype(np.float64)
        vt = op["vt_svd"][:r_rank].astype(np.float64)
        s_sq = (op["s_svd"][:r_rank].astype(np.float64)) ** 2

        # Only observed-history entries contribute to the sparse projection.
        X0 = R[:15].toarray().astype(np.float64)
        P_cav = (R_bar.T @ R_bar).toarray().astype(np.float64) - np.diag(d_I2)
        dense_proj = (X0 @ P_cav) @ vt.T
        sparse_proj = X0 @ (vt * (s_sq[:, None] - d_I2[None, :])).T
        self.assertLess(float(np.max(np.abs(dense_proj - sparse_proj))), 1e-5)

    def test_native_top_m_nb4_retains_known_tail_bound_counterexample(self):
        """K_(3,4), rank 1, M=1 refutes the withdrawn unconditional tail bound.

        The actual native NB4 error is positive although the omitted Gram
        eigenvalue is zero. Keep this regression to prevent replacing the
        nonlinear recurrence with a linear operator when testing a future bound.
        """
        reference = check_nonbacktracking_tail_bound()
        actual = native_counterexample(lib)
        self.assertTrue(reference["recurrence_matches_bruteforce"])
        self.assertEqual(reference["status"], "claim_refuted")
        self.assertEqual(actual["status"], "claim_refuted")
        self.assertEqual(actual["claimed_upper_bound_mathematically"], 0.0)
        self.assertGreater(actual["normalized_orthogonal_tail_error"], 0.04)
        self.assertAlmostEqual(actual["normalized_orthogonal_tail_error"],
                               reference["normalized_orthogonal_tail_error"], delta=1e-6)
        np.testing.assert_allclose(actual["full_nb4_native"], reference["full_nb4"],
                                   rtol=1e-5, atol=1e-7)

    def test_gegenbauer_gains_depend_on_shape_parameter(self):
        """Check numerical shape dependence; this is not a ranking-superiority test."""
        s_svd = np.array([1.4, 1.1, 0.8, 0.5], dtype=np.float32)
        s_mor = 2.0
        opt = MorozovSUREOptimizer(alpha=1.0, tau_gegen=0.02)
        g_cheb = opt.eval_gegenbauer_spectral_gains(s_svd, s_mor, alpha_override=0.001)
        g_leg = opt.eval_gegenbauer_spectral_gains(s_svd, s_mor, alpha_override=0.5)
        g_geg = opt.eval_gegenbauer_spectral_gains(s_svd, s_mor, alpha_override=1.0)
        self.assertGreater(float(np.max(np.abs(g_cheb - g_leg))), 0.1)
        self.assertGreater(float(np.max(np.abs(g_leg - g_geg))), 0.05)



    def test_cavity_2hop_small_star_graph_exact_zero(self):
        """
        Verifies exact 4-step Hashimoto non-backtracking identity on a 1-user 3-item star graph.
        Starting from item 0, every 4-edge walk must backtrack, so 1-hop = [0, 1, 1] and 2-hop = [0, 0, 0].
        """
        R = sp.csr_matrix(np.array([[1.0, 1.0, 1.0]], dtype=np.float32))
        R.sort_indices()
        R_T = R.T.tocsr()
        R_T.sort_indices()
        X0 = sp.csr_matrix(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        X0.sort_indices()
        w_in = np.ones(3, dtype=np.float32)
        d_I2 = np.array(R.power(2).sum(axis=0)).flatten().astype(np.float32)
        d_U2 = np.array(R.power(2).sum(axis=1)).flatten().astype(np.float32)

        X1_raw = np.empty((1, 3), dtype=np.float32)
        X2_raw = np.empty((1, 3), dtype=np.float32)
        X1_cav = np.empty((1, 3), dtype=np.float32)
        X2_cav = np.empty((1, 3), dtype=np.float32)

        lib.fast_cavity_1hop_and_2hop(
            1, 1, 3, 3,
            X0.indptr.astype(np.int32), X0.indices.astype(np.int32), X0.data.astype(np.float32),
            w_in,
            R_T.indptr.astype(np.int32), R_T.indices.astype(np.int32), R_T.data.astype(np.float32),
            R.indptr.astype(np.int32), R.indices.astype(np.int32), R.data.astype(np.float32),
            d_I2, d_U2, X1_raw, X2_raw, X1_cav, X2_cav,
        )
        np.testing.assert_allclose(X1_cav[0], np.array([0.0, 1.0, 1.0], dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(X2_cav[0], np.array([0.0, 0.0, 0.0], dtype=np.float32), atol=1e-6)

    def test_cavity_2hop_arbitrary_graph_exact_nonbacktracking(self):
        """
        Verifies on a random weighted bipartite graph (6x8) that fast_cavity_1hop_and_2hop (M = N_i)
        matches brute-force enumeration of all strict 4-step non-backtracking walks
        i -> u -> j -> v -> k (j != i, v != u, k != j) to FP32 machine precision.
        """
        rng = np.random.default_rng(2027)
        Nu, Ni = 6, 8
        A = (rng.random((Nu, Ni)) < 0.55).astype(np.float32) * rng.uniform(0.3, 1.2, size=(Nu, Ni)).astype(np.float32)
        R = sp.csr_matrix(A); R.sort_indices()
        R_T = R.T.tocsr(); R_T.sort_indices()
        d_I2 = np.sum(A ** 2, axis=0).astype(np.float32)
        d_U2 = np.sum(A ** 2, axis=1).astype(np.float32)
        w_in = np.ones(Ni, dtype=np.float32)

        x0_vec = np.zeros((1, Ni), dtype=np.float32)
        x0_vec[0, [0, 3]] = [1.0, 0.7]
        X0 = sp.csr_matrix(x0_vec); X0.sort_indices()

        X1_raw = np.empty((1, Ni), dtype=np.float32)
        X2_raw = np.empty((1, Ni), dtype=np.float32)
        X1_cav = np.empty((1, Ni), dtype=np.float32)
        X2_cav = np.empty((1, Ni), dtype=np.float32)

        lib.fast_cavity_1hop_and_2hop(
            1, Nu, Ni, Ni,
            X0.indptr.astype(np.int32), X0.indices.astype(np.int32), X0.data.astype(np.float32),
            w_in,
            R_T.indptr.astype(np.int32), R_T.indices.astype(np.int32), R_T.data.astype(np.float32),
            R.indptr.astype(np.int32), R.indices.astype(np.int32), R.data.astype(np.float32),
            d_I2, d_U2, X1_raw, X2_raw, X1_cav, X2_cav,
        )

        # Brute-force strict 4-step non-backtracking walks: i -> u -> j -> v -> k (j != i, v != u, k != j)
        A64 = A.astype(np.float64)
        exact_x2 = np.zeros(Ni, dtype=np.float64)
        for i in range(Ni):
            if x0_vec[0, i] == 0.0:
                continue
            for u in range(Nu):
                if A64[u, i] == 0.0:
                    continue
                for j in range(Ni):
                    if j == i or A64[u, j] == 0.0:
                        continue
                    for v in range(Nu):
                        if v == u or A64[v, j] == 0.0:
                            continue
                        for k in range(Ni):
                            if k == j or A64[v, k] == 0.0:
                                continue
                            exact_x2[k] += x0_vec[0, i] * A64[u, i] * A64[u, j] * A64[v, j] * A64[v, k]

        self.assertLess(float(np.max(np.abs(X2_cav[0] - exact_x2))), 1e-5)

    def test_gfcf_exact_match_with_upstream_memgf(self):
        """
        Verifies C kernel fast_official_s1_baselines GF-CF output matches upstream
        Mem-GF-main/models.py:61-85 (V @ diag(S) @ V^T with singular values sigma_k, not sigma_k^2).
        """
        rng = np.random.default_rng(314)
        R = sp.random(40, 50, density=0.20, format="csr", dtype=np.float32, random_state=rng)
        R.data[:] = 1.0
        R.sort_indices()
        op = build_normalized_bipartite_operator(R, alpha=0.5, power=0.9, svd_rank=12, include_s1_baselines=True)

        R_norm1 = op["R_norm1"]
        R_norm1_T = op["R_norm1_T"]
        i_deg = op["i_deg"]
        d_i_a = np.power(i_deg, 0.5).astype(np.float32)
        d_i_inva = np.power(i_deg, -0.5).astype(np.float32)
        s_s1 = op["s_svd_s1"]
        vt_s1 = op["vt_svd_s1"]
        ut_m_s1 = op["ut_m_svdae_s1"]

        B = 8
        R_u = R[:B].tocsr(); R_u.sort_indices()
        X1_s1 = (R_u @ R_norm1.T @ R_norm1).toarray().astype(np.float32)
        # Prime g_X1 buffer via fast_exact_untruncated_memgf_and_turbocf or direct 1-hop
        S_lgcn = np.empty((B, 50), dtype=np.float32)
        B5_gfcf = np.empty((B, 50), dtype=np.float32)
        S_svdae = np.empty((B, 50), dtype=np.float32)
        tmp2 = np.empty((B, 50), dtype=np.float32)
        tmp3 = np.empty((B, 50), dtype=np.float32)
        m2 = np.empty((B, 50), dtype=np.float32)
        m3 = np.empty((B, 50), dtype=np.float32)
        m5 = np.empty((B, 50), dtype=np.float32)

        lib.fast_exact_untruncated_memgf_and_turbocf(
            B, 40, 50,
            R_u.indptr, R_u.indices, R_u.data, X1_s1,
            R_norm1.indptr, R_norm1.indices, R_norm1.data,
            R_norm1_T.indptr, R_norm1_T.indices, R_norm1_T.data,
            tmp2, tmp3, m2, m3, m5,
        )
        lib.fast_official_lgcn_gfcf_svdae(
            B, 40, 50, 12,
            R_u.indptr, R_u.indices, R_u.data,
            d_i_inva, d_i_a, d_i_inva,
            R_norm1_T.indptr, R_norm1_T.indices, R_norm1_T.data,
            R_norm1.indptr, R_norm1.indices, R_norm1.data,
            vt_s1, s_s1, ut_m_s1,
            S_lgcn, B5_gfcf, S_svdae,
        )

        # Upstream Mem-GF-main/models.py GF_CF formula:
        # out = r_u @ R_norm^T @ R_norm + 0.1 * (((r_u * d_i) @ (V @ diag(S) @ V^T)) * d_i_inv)
        r_u_dense = R_u.toarray().astype(np.float64)
        V = vt_s1.T.astype(np.float64)
        VSVT = (V * s_s1.astype(np.float64)[None, :]) @ V.T
        out_ideal = ((r_u_dense * d_i_a.astype(np.float64)[None, :]) @ VSVT) * d_i_inva.astype(np.float64)[None, :]
        expected_gfcf = X1_s1.astype(np.float64) + 0.10 * out_ideal
        self.assertLess(float(np.max(np.abs(B5_gfcf - expected_gfcf))), 1e-4)

    def test_default_hyperparameters_consistency(self):
        """Verifies CMGegenCF and build_normalized_bipartite_operator share identical defaults."""
        import inspect
        sig_m = inspect.signature(CMGegenCF.__init__).parameters
        sig_op = inspect.signature(build_normalized_bipartite_operator).parameters
        self.assertEqual(sig_m["c_morozov"].default, sig_op["c_morozov"].default)
        self.assertEqual(sig_m["gegenbauer_alpha"].default, sig_op["gegenbauer_alpha"].default)
        self.assertEqual(sig_m["tau_gegen"].default, sig_op["tau_gegen"].default)
        self.assertAlmostEqual(sig_m["c_morozov"].default, 0.05)
        self.assertAlmostEqual(sig_m["gegenbauer_alpha"].default, 1.0)
        self.assertAlmostEqual(sig_m["tau_gegen"].default, 0.08)



    def test_memgf_single_order_exact_match_with_main_kernel(self):
        """
        Verifies that standalone single-order Lanczos kernel (fast_exact_memgf_single_order)
        used in experiments/complexity.py matches the main evaluation kernel
        (fast_exact_untruncated_memgf_and_turbocf) for Mem-GF-2 (K=3), Mem-GF-3 (K=4), and Mem-GF-5 (K=6).
        """
        rng = np.random.default_rng(512)
        R = sp.random(35, 45, density=0.22, format="csr", dtype=np.float32, random_state=rng)
        R.data[:] = 1.0
        R.sort_indices()
        op = build_normalized_bipartite_operator(R, alpha=0.5, power=0.9, svd_rank=10, include_s1_baselines=True)
        R1 = op["R_norm1"]; R1_T = op["R_norm1_T"]
        B = 6
        R_u = R[:B].tocsr(); R_u.sort_indices()
        X1_dummy = np.zeros((B, 45), dtype=np.float32)
        t2 = np.empty((B, 45), dtype=np.float32)
        t3 = np.empty((B, 45), dtype=np.float32)
        m2 = np.empty((B, 45), dtype=np.float32)
        m3 = np.empty((B, 45), dtype=np.float32)
        m5 = np.empty((B, 45), dtype=np.float32)

        lib.fast_exact_untruncated_memgf_and_turbocf(
            B, 35, 45,
            R_u.indptr, R_u.indices, R_u.data, X1_dummy,
            R1.indptr, R1.indices, R1.data,
            R1_T.indptr, R1_T.indices, R1_T.data,
            t2, t3, m2, m3, m5,
        )

        configs = [
            (3, np.array([2.0, -1.0], dtype=np.float64), m2),
            (4, np.array([0.7067, 0.1003, -0.0107], dtype=np.float64), m3),
            (6, np.array([7.974865109143177, 3.1018304070759397, -11.201654823809385,
                          6.208991135386687, -1.06302647725054], dtype=np.float64), m5),
        ]
        for K_ord, coeffs, ref_out in configs:
            s_out = np.empty((B, 45), dtype=np.float32)
            lib.fast_exact_memgf_single_order(
                B, 35, 45, K_ord,
                R_u.indptr, R_u.indices, R_u.data,
                R1.indptr, R1.indices, R1.data,
                R1_T.indptr, R1_T.indices, R1_T.data,
                len(coeffs), coeffs, s_out,
            )
            self.assertLess(float(np.max(np.abs(s_out - ref_out))), 1e-4)


if __name__ == "__main__":
    unittest.main()
