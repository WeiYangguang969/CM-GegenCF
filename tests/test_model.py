import unittest
import numpy as np
import scipy.sparse as sp
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from models.mathematical_modules import build_normalized_bipartite_operator
from models.proposed_model import CMGegenCF


class TestCMGegenCFModel(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        rows = rng.integers(0, 120, size=800)
        cols = rng.integers(0, 150, size=800)
        vals = np.ones_like(rows, dtype=np.float32)
        self.R = sp.csr_matrix((vals, (rows, cols)), shape=(120, 150), dtype=np.float32)
        self.R.sum_duplicates()
        self.R.data[:] = 1.0
        self.R.sort_indices()

    def test_operator_empirical_scale_contracts_sample_spectrum(self):
        """Check the configured numerical scale on this graph, not an optimality claim."""
        op_data = build_normalized_bipartite_operator(self.R, alpha=0.5, power=0.9, svd_rank=16)
        self.assertGreater(op_data["sigma1_sq"], 1.0)
        self.assertGreater(op_data["delta_morozov"], 0.0)
        self.assertGreater(op_data["s_morozov"], op_data["sigma1_sq"])
        self.assertLess(op_data["contracted_radius"], 1.0)
        self.assertEqual(op_data["vt_svd"].shape, (16, 150))

    def test_forward_shapes_and_no_nan(self):
        model = CMGegenCF(svd_rank=16, m_keep=32).fit(self.R)
        R_batch = self.R[:10]
        scores = model.predict_batch(R_batch)
        self.assertEqual(scores.shape, (10, 150))
        self.assertFalse(np.isnan(scores).any())
        self.assertFalse(np.isinf(scores).any())

    def test_nonzero_resolvent_batch_scores_close_and_top20_stable_synthetic(self):
        """
        Nonzero-resolvent scores agree within tolerance for several batch sizes.
        Top-20 order is stable on this fixture; arbitrary ties and other platforms
        are not covered by a universal bitwise-equality guarantee.
        """
        model = CMGegenCF(svd_rank=16, m_keep=32, r_res=16,
                          mu_res=0.25, gamma_res=0.4).fit(self.R)
        self.assertGreater(model.op_data["r_res"], 0)
        self.assertGreater(float(np.max(np.abs(model.op_data["dg_res"]))), 0.0)
        history = self.R[:64]
        reference = np.vstack([model.predict_batch(history[u:u + 1]) for u in range(64)])
        mask = history.toarray() != 0
        expected_top = np.argsort(-np.where(mask, -np.inf, reference),
                                  axis=1, kind="stable")[:, :20]
        for batch_size in (7, 64):
            with self.subTest(batch_size=batch_size):
                scores = np.vstack([model.predict_batch(history[u:u + batch_size])
                                    for u in range(0, 64, batch_size)])
                self.assertTrue(np.isfinite(scores).all())
                np.testing.assert_allclose(scores, reference, rtol=1e-5, atol=1e-6)
                top = np.argsort(-np.where(mask, -np.inf, scores),
                                 axis=1, kind="stable")[:, :20]
                np.testing.assert_array_equal(top, expected_top)

    @unittest.skipUnless(os.path.isfile(os.path.join(BASE_DIR, "data", "npz", "lastfm_train.npz")),
                         "Optional LastFM training fixture is not installed")
    def test_single_vs_batch_prediction_consistency_lastfm_training_history_128(self):
        """
        Check masked Top-20 consistency on 128 fixed LastFM training histories.
        No test targets are read and no accuracy or universal stability is inferred.
        """
        npz_dir = os.path.join(BASE_DIR, "data", "npz")
        R_fit = sp.load_npz(os.path.join(npz_dir, "lastfm_train.npz")).tocsr()
        R_eval_in = R_fit
        model = CMGegenCF(
            alpha=0.50, power=0.90, eta_in=0.05, eta_out=0.08,
            w2_loc=0.25, w2_spec=0.08, m_keep=128, svd_rank=48,
            r_res=48, mu_res=0.25, gamma_res=0.25
        ).fit(R_fit)
        scores_batch = model.predict_batch(R_eval_in[:128])
        diff_users = 0
        for u in range(128):
            s_u = model.predict_batch(R_eval_in[u : u + 1])[0]
            s_b = scores_batch[u]
            np.testing.assert_allclose(s_u, s_b, rtol=1e-5, atol=1e-6)
            obs = R_eval_in[u].indices
            s_u_m = s_u.copy(); s_u_m[obs] = -np.inf
            s_b_m = s_b.copy(); s_b_m[obs] = -np.inf
            top20_u = np.argsort(-s_u_m, kind="stable")[:20]
            top20_b = np.argsort(-s_b_m, kind="stable")[:20]
            if not np.array_equal(top20_u, top20_b):
                diff_users += 1
        self.assertEqual(diff_users, 0)


if __name__ == "__main__":
    unittest.main()
