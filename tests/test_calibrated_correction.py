"""Independent normalization, native arithmetic, and calibration scope checks."""
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from experiments.calibrated_correction import CalibrationAdapter
from models.proposed_model import CMGegenCF


class TestCalibrationAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = sp.csr_matrix(np.array([
            [1, 1, 0, 1, 0, 1, 0], [1, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 0, 1],
            [0, 1, 0, 1, 1, 1, 0]], dtype=np.float32))
        cls.config = dict(svd_rank=2, r_res=2, m_keep=2, gamma_res=.4,
                          eta_in=.12, eta_out=.2, w2_loc=.7, w2_spec=.2)
        cls.history = sp.csr_matrix(np.array([[1., 0, 0, .4, 0, 0, 0],
                                              [0, 1, .6, 0, 0, 0, .2],
                                              [0, 0, 0, 0, 0, 0, 0]], dtype=np.float32))
        cls.ids = np.array([917, 42, 7001])
        cls.adapter = CalibrationAdapter(cls.config).fit(cls.graph)

    def parts(self):
        return self.adapter.prepare_batch(self.history, self.ids)

    def test_original_and_raw_original_damping_reproduce_native_bitwise(self):
        for h in (self.history, self.history[:1], self.history[:0]):
            parts = self.adapter.prepare_batch(h)
            raw = self.adapter.prepare_policy(parts, 'topm_nb', m_keep=2)
            expected = self.adapter.model.predict_batch(h) if h.shape[0] else np.empty(h.shape, dtype=np.float32)
            np.testing.assert_array_equal(self.adapter.original_score(parts), expected)
            scores = self.adapter.score_policy(raw, .7, .2, damping='original')
            np.testing.assert_array_equal(scores, expected)
            self.assertEqual(scores.dtype, np.float32)
        self.assertTrue(np.any(self.parts()['residual'] != 0))
        no_res = CalibrationAdapter({**self.config, 'gamma_res': 0}).fit(self.graph)
        parts = no_res.prepare_batch(self.history)
        np.testing.assert_array_equal(no_res.original_score(parts), no_res.model.predict_batch(self.history))

    def test_all_policy_raw_bases_match_native_c_normalization_exactly(self):
        adapter, parts = self.adapter, self.parts()
        for policy, (support, kernel) in adapter.POLICIES.items():
            for budget in (1, 2, 7):
                local = adapter.mechanism.local_signal(parts, support, kernel, budget, 71)
                b2, b3, b4, _ = adapter.mechanism._bases(parts['history'], parts['first'], local)
                raw = adapter.prepare_policy(parts, policy, 'raw', budget, 71)
                np.testing.assert_array_equal(raw['local'], b3)
                np.testing.assert_array_equal(raw['b2'], b2)
                np.testing.assert_array_equal(raw['b4'], b4)
                np.testing.assert_array_equal(raw['alpha'], parts['alpha'])
                expected = adapter.mechanism.score_parts(parts, support, kernel, budget,
                    damping='frozen', random_seed=71)
                np.testing.assert_array_equal(adapter.score_policy(raw, .7, .2, damping='original'), expected)

    def test_unit_damping_default_and_zero_coefficients_preserve_other_components(self):
        parts = self.parts()
        for policy in self.adapter.POLICIES:
            for mode in ('raw', 'norm'):
                prepared = self.adapter.prepare_policy(parts, policy, mode, m_keep=2)
                scores = self.adapter.score_policy(prepared, .17, .23)
                expected = parts['b2'] - np.float32(.17) * prepared['local'] - np.float32(.23) * parts['b4']
                expected += parts['residual']
                np.testing.assert_array_equal(scores, expected)
                np.testing.assert_array_equal(self.adapter.score_policy(prepared, 0, 0), parts['b2'] + parts['residual'])
                self.assertIs(prepared['b2'], parts['b2'])
                self.assertIs(prepared['b4'], parts['b4'])
                self.assertIs(prepared['alpha'], parts['alpha'])
                self.assertIs(prepared['residual'], parts['residual'])
        raw = self.adapter.prepare_policy(parts, 'topm_nb', m_keep=2)
        self.assertGreater(np.max(np.abs(self.adapter.score_policy(raw, .7, .2)
                                       - self.adapter.score_policy(raw, .7, .2, damping='original'))), 1e-5)

    def test_all_policy_normalization_preserves_direction_and_matches_B2_norm(self):
        parts = self.parts()
        b2norm = np.linalg.norm(parts['b2'].astype(np.float64), axis=1)
        for policy in self.adapter.POLICIES:
            raw = self.adapter.prepare_policy(parts, policy, 'raw', m_keep=2)
            norm = self.adapter.prepare_policy(parts, policy, 'norm', m_keep=2)
            x = raw['local'].astype(np.float64)
            y = norm['local'].astype(np.float64)
            xnorm = np.linalg.norm(x, axis=1)
            positive = xnorm > 0
            ynorm = np.linalg.norm(y, axis=1)
            np.testing.assert_allclose(ynorm[positive], b2norm[positive], rtol=1e-7, atol=1e-12)
            np.testing.assert_array_equal(y[~positive], 0)
            np.testing.assert_allclose(y[positive] / ynorm[positive, None],
                x[positive] / xnorm[positive, None], rtol=1e-7, atol=1e-9)
            np.testing.assert_array_equal(norm['diagnostics']['zero_local'], ~positive)
            np.testing.assert_array_equal(norm['alpha'], parts['alpha'])
            self.assertFalse(norm['diagnostics']['zero_local_with_nonzero_b2'].any())

    def test_zero_and_tiny_nonzero_local_directions_have_no_epsilon_bias(self):
        parts = self.parts()
        # Synthetic component cases isolate normalization, including a zero local
        # branch with a nonzero B2 target and a subnormal but nonzero direction.
        parts['b3'][0] = 0
        tiny = np.array([1, 0, 2, 0, 3, 0, 4], dtype=np.float32) * np.float32(1e-40)
        parts['b3'][1] = tiny
        normalized = self.adapter.prepare_policy(parts, 'topm_nb', 'norm', m_keep=2)
        np.testing.assert_array_equal(normalized['local'][0], 0)
        self.assertTrue(normalized['diagnostics']['zero_local_with_nonzero_b2'][0])
        target = np.linalg.norm(parts['b2'][1].astype(np.float64))
        expected = tiny.astype(np.float64) / np.linalg.norm(tiny.astype(np.float64)) * target
        np.testing.assert_allclose(normalized['local'][1], expected, rtol=1e-7, atol=1e-10)
        self.assertTrue(np.isfinite(normalized['local']).all())

    def test_random_policy_follows_original_ids_across_order_and_batches(self):
        parts = self.parts()
        permutation = [1, 2, 0]
        other = self.adapter.prepare_batch(self.history[permutation], self.ids[permutation])
        for mode in ('raw', 'norm'):
            full = self.adapter.prepare_policy(parts, 'random_nb', mode, 2, 77)
            reordered = self.adapter.prepare_policy(other, 'random_nb', mode, 2, 77)
            np.testing.assert_array_equal(reordered['local'], full['local'][permutation])
            for i in range(len(self.ids)):
                one = self.adapter.prepare_batch(self.history[i:i+1], self.ids[i:i+1])
                selected = self.adapter.prepare_policy(one, 'random_nb', mode, 2, 77)
                np.testing.assert_allclose(selected['local'][0], full['local'][i], rtol=1e-7, atol=1e-10)
                np.testing.assert_allclose(self.adapter.score_policy(selected, .1, .2)[0],
                    self.adapter.score_policy(full, .1, .2)[i], rtol=2e-7, atol=1e-8)
        no_ids = self.adapter.prepare_batch(self.history)
        with self.assertRaisesRegex(ValueError, 'user_ids'):
            self.adapter.prepare_policy(no_ids, 'random_nb', m_keep=2)

    def test_prepare_and_grid_reuse_graph_without_refitting_or_repropagating(self):
        with mock.patch.object(CMGegenCF, 'fit', side_effect=AssertionError('No refit')):
            adapter = CalibrationAdapter(self.config).fit(self.graph, shared_model=self.adapter.model)
            parts = adapter.prepare_batch(self.history, self.ids)
            for policy in adapter.POLICIES:
                with mock.patch.object(adapter.mechanism, 'local_signal', wraps=adapter.mechanism.local_signal) as local:
                    raw = adapter.prepare_policy(parts, policy, 'raw', m_keep=2)
                    norm = adapter.prepare_policy(parts, policy, 'norm', m_keep=2)
                    self.assertIs(adapter.prepare_policy(parts, policy, 'raw', m_keep=2), raw)
                    for beta, gamma in ((0, 0), (.1, 0), (0, .2), (.5, .2)):
                        adapter.score_policy(raw, beta, gamma)
                        adapter.score_policy(norm, beta, gamma)
                    self.assertEqual(local.call_count, 0 if policy == 'topm_nb' else 1)
        self.assertFalse(adapter.metadata()['inherited_localization_certificate'])
        self.assertEqual(adapter.metadata()['default_damping'], 'unit')

    def test_validation_empty_queries_and_foreign_components(self):
        adapter = self.adapter
        parts = self.parts()
        prepared = adapter.prepare_policy(parts, 'topm_nb', m_keep=2)
        for invalid in (-1, float('nan'), float('inf'), True, '0.1', 1j, [0.1]):
            for which in ('beta', 'gamma'):
                kwargs = {'beta': .1, 'gamma': .2, which: invalid}
                with self.assertRaisesRegex(ValueError, which):
                    adapter.score_policy(prepared, **kwargs)
        with self.assertRaisesRegex(ValueError, 'damping'):
            adapter.score_policy(prepared, .1, .2, damping='recompute')
        for kwargs in ({'policy': 'wrong'}, {'policy': 'topm_nb', 'mode': 'wrong'},
                       {'policy': 'topm_nb', 'm_keep': 0}, {'policy': 'topm_nb', 'random_seed': -1}):
            with self.assertRaises(ValueError):
                adapter.prepare_policy(parts, **kwargs)
        other = CalibrationAdapter(self.config).fit(self.graph, shared_model=adapter.model)
        with self.assertRaisesRegex(ValueError, 'another adapter'):
            other.prepare_policy(parts, 'topm_nb')
        with self.assertRaisesRegex(ValueError, 'another adapter'):
            other.score_policy(prepared, .1, .2)
        empty = adapter.prepare_batch(self.history[:0], np.array([], dtype=np.int64))
        for policy in adapter.POLICIES:
            for mode in ('raw', 'norm'):
                p = adapter.prepare_policy(empty, policy, mode, m_keep=2)
                self.assertEqual(adapter.score_policy(p, .1, .2).shape, (0, 7))
        stale = other.prepare_batch(self.history, self.ids)
        p = other.prepare_policy(stale, 'topm_nb', m_keep=2)
        other.fit(self.graph, shared_model=adapter.model)
        with self.assertRaisesRegex(ValueError, 'earlier fit'):
            other.score_policy(p, .1, .2)
        with self.assertRaisesRegex(ValueError, 'earlier fit'):
            other.original_score(stale)


if __name__ == '__main__':
    unittest.main()
