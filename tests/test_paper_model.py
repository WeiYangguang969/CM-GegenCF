"""Small independent oracles for the experiment adapter, never benchmark labels."""
import json
import os
import unittest
import numpy as np
import scipy.sparse as sp

os.environ.setdefault("OMP_NUM_THREADS", "2")
from experiments.paper_model import PaperModel
from models.proposed_model import CMGegenCF
from models.mathematical_modules import apply_woodbury_resolvent_inplace


class TestPaperModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(31)
        a = (rng.random((48, 63)) < 0.22).astype(np.float32)
        a[np.arange(48), np.arange(48)] = 1
        a[np.arange(63) % 48, np.arange(63)] = 1
        cls.r = sp.csr_matrix(a)
        cls.cfg = dict(alpha=0.5, power=0.9, eta_in=0.18, eta_out=0.12,
                       svd_rank=5, r_res=4, m_keep=12, gamma_res=0.7,
                       mu_res=0.25, w2_loc=0.35, w2_spec=0.4)

    def test_full_original_fidelity(self):
        original = CMGegenCF(**self.cfg).fit(self.r)
        wrapper = PaperModel(self.cfg).fit(self.r)
        np.testing.assert_array_equal(wrapper.predict_batch(self.r[:7]), original.predict_batch(self.r[:7]))
        self.assertEqual(wrapper.metadata()["resolvent_svd"]["seed"], 42)
        json.dumps(wrapper.metadata(), allow_nan=False)

    def test_no_resolvent_removes_only_additive_branch(self):
        full = PaperModel(self.cfg).fit(self.r)
        removed = PaperModel(self.cfg, "no_resolvent").fit(self.r)
        history = self.r[:9]
        expected = removed.predict_batch(history)
        apply_woodbury_resolvent_inplace(history, full.model.w_in, full.op_data, expected, full.model.w_out)
        np.testing.assert_array_equal(full.predict_batch(history), expected)
        self.assertEqual(full.metadata()["training_anchors"], removed.metadata()["training_anchors"])

    def test_no_gauge_is_full_with_zero_exponents(self):
        changed = {**self.cfg, "eta_in": 0.0, "eta_out": 0.0}
        oracle = CMGegenCF(**changed).fit(self.r)
        ablation = PaperModel(self.cfg, "no_gauge").fit(self.r)
        np.testing.assert_array_equal(ablation.predict_batch(self.r[:6]), oracle.predict_batch(self.r[:6]))
        self.assertGreater(ablation.op_data["gamma_res"], 0)

    def test_no_cavity_raw_walk_oracle_and_mask_invariance(self):
        rng = np.random.default_rng(8)
        a = ((rng.random((6, 8)) < .7) * rng.uniform(.4, 1.0, size=(6, 8))).astype(np.float32)
        a[:, 0] = 1; a[0, :] = 1
        fit = sp.csr_matrix(a)
        cfg = {**self.cfg, "svd_rank": 2, "r_res": 2, "m_keep": 8}
        full, no_cavity = PaperModel(cfg).fit(fit), PaperModel(cfg, "no_cavity").fit(fit)
        h = sp.csr_matrix(np.array([[1., 0., 0., .7, 0., 0., 0., 0.]], dtype=np.float32))
        first, second = no_cavity._propagate(h)
        cav_first, cav_second = full._propagate(h)
        operator = full.op_data["R_bar"].toarray().astype(np.float64)
        x = h.toarray()[0].astype(np.float64) * full.model.w_in.astype(np.float64)
        p = operator.T @ operator
        np.testing.assert_allclose(first[0], p @ x, rtol=2e-6, atol=2e-7)
        np.testing.assert_array_equal(first[0, h.toarray()[0] == 0], cav_first[0, h.toarray()[0] == 0])
        # Independent weighted four-edge walk enumeration with and without NB constraints.
        raw, nb = np.zeros(8), np.zeros(8)
        for i in range(8):
            for u in range(6):
                for j in range(8):
                    for v in range(6):
                        for k in range(8):
                            weight = x[i] * operator[u, i] * operator[u, j] * operator[v, j] * operator[v, k]
                            raw[k] += weight
                            if j != i and v != u and k != j:
                                nb[k] += weight
        np.testing.assert_allclose(second[0], raw, rtol=3e-6, atol=5e-7)
        np.testing.assert_allclose(cav_second[0], nb, rtol=3e-6, atol=5e-7)
        b2, _, b4, _ = no_cavity._compute_bases(h)
        vt = no_cavity.op_data["vt_svd"].astype(np.float64)
        s = no_cavity.op_data["s_morozov"]
        oracle = ((p @ x / s) @ vt.T * no_cavity.model.lam_norm) @ vt
        oracle *= no_cavity.model.w_out
        np.testing.assert_allclose(b4[0], oracle, rtol=2e-5, atol=5e-7)
        np.testing.assert_allclose(b2[0], p @ x / s * no_cavity.model.w_out, rtol=3e-6)
        self.assertGreater(no_cavity.op_data["gamma_res"], 0)
        np.testing.assert_array_equal(full.model.w_in, no_cavity.model.w_in)

    def test_seed_changes_only_resolvent_decomposition(self):
        a = PaperModel(self.cfg, seed=17).fit(self.r)
        b = PaperModel(self.cfg, seed=19).fit(self.r)
        np.testing.assert_array_equal(a.op_data["s_svd"], b.op_data["s_svd"])
        self.assertEqual(a.metadata()["training_anchors"], b.metadata()["training_anchors"])
        self.assertGreater(float(np.max(np.abs(a.predict_batch(self.r[:6]) - b.predict_batch(self.r[:6])))), 1e-7)
        self.assertEqual(a.metadata()["base_svds_seed"], 42)

    def test_inactive_interventions_are_identity_and_disclosed(self):
        cfg = {**self.cfg, "gamma_res": 0.0, "sure_clip_min": 1.0, "sure_clip_max": 1.0}
        full = PaperModel(cfg).fit(self.r)
        for intervention in ("no_resolvent", "no_adaptive"):
            variant = PaperModel(cfg, intervention).fit(self.r)
            np.testing.assert_array_equal(full.predict_batch(self.r[:5]), variant.predict_batch(self.r[:5]))
            self.assertFalse(variant.metadata()["intervention_active"])
        self.assertFalse(full.metadata()["resolvent_svd"]["executed"])

    def test_branch_removal_updates_alpha_inputs_and_freezes_anchors(self):
        cfg = {**self.cfg, "gamma_res": 0.0}
        for intervention, absent_index in (("no_local", 1), ("no_spectral", 2)):
            model = PaperModel(cfg, intervention).fit(self.r)
            bases = model._compute_bases(self.r[:6])
            self.assertEqual(float(np.max(np.abs(bases[absent_index]))), 0.0)
            anchors = model.metadata()["training_anchors"]
            batch = model.predict_batch(self.r[:6])
            singles = np.vstack([model.predict_batch(self.r[i:i+1]) for i in range(6)])
            np.testing.assert_array_equal(batch, singles)
            self.assertEqual(anchors, model.metadata()["training_anchors"])

    def test_raw_and_unit_spectrum_do_not_hide_clipping(self):
        cfg = {**self.cfg, "power": 0.7}
        raw = PaperModel(cfg, "raw_spectrum").fit(self.r)
        unit = PaperModel(cfg, "unit_radius").fit(self.r)
        self.assertEqual(raw.op_data["s_morozov"], 1.0)
        self.assertGreater(raw.metadata()["spectral_argument_max"], 1.0)
        self.assertFalse(raw.metadata()["spectral_clipping"])
        self.assertEqual(unit.op_data["s_morozov"], unit.op_data["sigma1_sq"])
        self.assertAlmostEqual(unit.metadata()["spectral_argument_max"], 1.0, places=6)
        self.assertEqual(unit.op_data["delta_morozov"], 0.0)

    def test_same_degree_families_match_training_spectral_rms(self):
        for family in ("gegenbauer", "chebyshev", "legendre", "monomial"):
            model = PaperModel(self.cfg, filter_family=family, matched_gain=True).fit(self.r)
            meta = model.metadata()
            self.assertEqual(meta["filter_degree"], 4)
            self.assertAlmostEqual(meta["gains_rms"], meta["matched_target_rms"], places=7)
            self.assertTrue(np.isfinite(model.predict_batch(self.r[:2])).all())
        self.assertEqual(PaperModel(self.cfg, filter_family="linear").metadata()["filter_degree"], 1)

    def test_global_controls_and_ridge_rms(self):
        ridge = PaperModel(self.cfg, "ridge_only", matched_gain=True).fit(self.r)
        matching = ridge.metadata()["ridge_gain_matching"]
        self.assertAlmostEqual(matching["rms"], matching["target_rms"], places=12)
        self.assertTrue(np.isfinite(ridge.predict_batch(self.r[:3])).all())
        spectral = PaperModel(self.cfg, "spectral_only").fit(self.r)
        self.assertEqual(spectral.op_data["gamma_res"], 0)
        self.assertTrue(np.isfinite(spectral.predict_batch(self.r[:3])).all())

    def test_torch_sparse_resolvent_backend(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional torch dependency unavailable")
        torch.set_num_threads(2)
        a = PaperModel(self.cfg, backend="torch", seed=7).fit(self.r)
        b = PaperModel(self.cfg, backend="torch", seed=7).fit(self.r)
        np.testing.assert_array_equal(a.predict_batch(self.r[:3]), b.predict_batch(self.r[:3]))
        meta = a.metadata()["resolvent_svd"]
        self.assertEqual(meta["q"], self.cfg["r_res"] + 16)
        self.assertEqual(meta["seed"], 7)


if __name__ == "__main__":
    unittest.main()
