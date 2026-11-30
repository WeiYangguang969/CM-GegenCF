"""Path enumeration and original-score oracles for support interventions."""
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from experiments.original_mechanism import OriginalMechanism
from models.proposed_model import CMGegenCF
from models.mathematical_modules import lib


class TestOriginalMechanism(unittest.TestCase):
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
        cls.adapter = OriginalMechanism(cls.config).fit(cls.graph)

    def test_default_is_original_score_bitwise_with_active_resolvent(self):
        adapter = self.adapter
        for h in (self.history, self.history[:1], self.history[:0]):
            expected = adapter.model.predict_batch(h) if h.shape[0] else np.empty(h.shape, dtype=np.float32)
            parts = adapter.prepare_batch(h)
            for damping in ('frozen', 'recompute'):
                actual = adapter.score_parts(parts, damping=damping)
                np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(adapter.predict_batch(h), expected)
        self.assertTrue(np.any(adapter.prepare_batch(self.history)['residual'] != 0))
        no_res = OriginalMechanism({**self.config, 'gamma_res': 0}).fit(self.graph)
        np.testing.assert_array_equal(no_res.predict_batch(self.history), no_res.model.predict_batch(self.history))

    def test_same_support_independent_four_edge_path_enumeration(self):
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history[:1], user_ids=[931])
        a = adapter.op_data['R_bar'].toarray().astype(np.float64)
        x = parts['x'].toarray()[0]
        for support in ('topm', 'degree', 'random', 'full'):
            selected = adapter.support_mask(parts, support).indices
            nb, ordinary = np.zeros(a.shape[1]), np.zeros(a.shape[1])
            for i in np.flatnonzero(x):
                for u in range(a.shape[0]):
                    for j in selected:
                        if j == i:
                            continue
                        for v in range(a.shape[0]):
                            for k in range(a.shape[1]):
                                if k == j:
                                    continue
                                weight = x[i] * a[u, i] * a[u, j] * a[v, j] * a[v, k]
                                ordinary[k] += weight
                                if v != u:
                                    nb[k] += weight
            for kernel, expected in [('nb', nb), ('ordinary', ordinary)]:
                actual = adapter.local_signal(parts, support, kernel)[0]
                np.testing.assert_allclose(actual, expected, rtol=6e-6, atol=4e-8)

    def test_factored_full_support_matches_native_all_middle_items(self):
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history)
        a, at = adapter.op_data['R_bar'], adapter.op_data['R_bar_T']
        buffers = [np.empty(self.history.shape, dtype=np.float32) for _ in range(4)]
        lib.fast_cavity_1hop_and_2hop(self.history.shape[0], a.shape[0], a.shape[1], a.shape[1],
            self.history.indptr, self.history.indices, self.history.data, adapter.model.w_in,
            at.indptr, at.indices, at.data, a.indptr, a.indices, a.data,
            adapter.op_data['d_I2'], adapter.op_data['d_U2'], *buffers)
        np.testing.assert_array_equal(parts['first'], buffers[2])
        np.testing.assert_allclose(adapter.local_signal(parts, 'full'), buffers[3], rtol=5e-6, atol=3e-8)
        b2, b3, b4, alpha = adapter._bases(self.history, buffers[2], buffers[3])
        expected = b2 - (adapter.config['w2_loc'] * alpha[:, None]) * b3 - (adapter.config['w2_spec'] * alpha[:, None]) * b4
        expected += parts['residual']
        np.testing.assert_allclose(adapter.score_parts(parts, 'full'), expected, rtol=5e-6, atol=3e-8)

    def test_random_support_is_original_user_stable_across_batches_and_order(self):
        ids = np.array([700, 125, 2048])
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history, ids)
        mask = adapter.support_mask(parts, 'random', random_seed=71).toarray()
        values = adapter.score_parts(parts, 'random', random_seed=71)
        permutation = [1, 2, 0]
        reordered = adapter.prepare_batch(self.history[permutation], ids[permutation])
        np.testing.assert_array_equal(adapter.support_mask(reordered, 'random', random_seed=71).toarray(), mask[permutation])
        for i in range(3):
            one = adapter.prepare_batch(self.history[i:i+1], ids[i:i+1])
            np.testing.assert_array_equal(adapter.support_mask(one, 'random', random_seed=71).toarray()[0], mask[i])
            np.testing.assert_allclose(adapter.score_parts(one, 'random', random_seed=71)[0], values[i], rtol=1e-6, atol=2e-8)
        with self.assertRaisesRegex(ValueError, 'user_ids'):
            adapter.support_mask(adapter.prepare_batch(self.history), 'random')

    def test_support_cardinality_positive_pool_degree_order_and_work(self):
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history, [4, 7, 8])
        for policy in adapter.SUPPORTS:
            mask = adapter.support_mask(parts, policy)
            count = np.diff(mask.indptr)
            positive_counts = np.sum(parts['first'] > 0, axis=1)
            expected_counts = positive_counts if policy == 'full' else np.minimum(positive_counts, self.config['m_keep'])
            np.testing.assert_array_equal(count, expected_counts)
            self.assertEqual(mask.multiply(parts['first'] <= 0).count_nonzero(), 0)
            details = adapter.score_parts(parts, policy, return_details=True)
            expected_work = np.asarray(mask @ np.diff(adapter.op_data['R_bar_T'].indptr)).ravel()
            np.testing.assert_array_equal(details['support_edge_work'], expected_work)
        chosen = adapter.support_mask(parts, 'degree')
        for i, row in enumerate(parts['first']):
            pool = np.flatnonzero(row > 0)
            expected = np.sort(pool[np.lexsort((pool, -adapter.item_degree[pool]))[:2]])
            np.testing.assert_array_equal(chosen.indices[chosen.indptr[i]:chosen.indptr[i+1]], expected)

    def test_query_damping_and_factorial_removals_preserve_fit_anchors(self):
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history, [4, 7, 8])
        anchors = {k: adapter.op_data[k] for k in ('mean_rho_fit', 'mean_log_du_fit')}
        frozen, recomputed = {}, {}
        for enabled_local in (False, True):
            for enabled_spectral in (False, True):
                kwargs = dict(local_enabled=enabled_local, spectral_enabled=enabled_spectral)
                sf, df = adapter.score_parts(parts, damping='frozen', return_diagnostics=True, **kwargs)
                sr, dr = adapter.score_parts(parts, damping='recompute', return_diagnostics=True, **kwargs)
                np.testing.assert_array_equal(df['alpha'], parts['alpha'])
                b3 = parts['b3'] if enabled_local else np.zeros_like(parts['b3'])
                b4 = parts['b4'] if enabled_spectral else np.zeros_like(parts['b4'])
                n1 = np.linalg.norm(parts['b2'].astype(np.float64), axis=1) + 1e-10
                n2 = np.linalg.norm((b3 + b4).astype(np.float64), axis=1) + 1e-10
                logdu = np.log1p(np.maximum(np.asarray(self.history.sum(axis=1)).ravel().astype(np.float64), 1))
                alpha = np.clip(np.sqrt(n2 / n1 / anchors['mean_rho_fit']) *
                    (logdu / anchors['mean_log_du_fit']) ** .15,
                    adapter.config['sure_clip_min'], adapter.config['sure_clip_max'])
                np.testing.assert_allclose(dr['alpha'], alpha, rtol=2e-7, atol=2e-8)
                frozen[enabled_local, enabled_spectral] = sf
                recomputed[enabled_local, enabled_spectral] = sr
        frozen_interaction = frozen[1,1] - frozen[1,0] - frozen[0,1] + frozen[0,0]
        np.testing.assert_allclose(frozen_interaction, 0, atol=4e-8)
        recompute_interaction = recomputed[1,1] - recomputed[1,0] - recomputed[0,1] + recomputed[0,0]
        self.assertGreater(np.max(np.abs(recompute_interaction)), 1e-4)
        self.assertEqual(anchors, {k: adapter.op_data[k] for k in anchors})
        np.testing.assert_array_equal(frozen[0,0], parts['b2'] + parts['residual'])

    def test_shared_fit_checked_and_controls_never_refit(self):
        original = CMGegenCF(**self.config).fit(self.graph)
        with mock.patch.object(CMGegenCF, 'fit', side_effect=AssertionError('Unexpected refit')):
            adapter = OriginalMechanism(self.config).fit(self.graph, shared_model=original)
            parts = adapter.prepare_batch(self.history, [4,7,8])
            for support in adapter.SUPPORTS:
                adapter.score_parts(parts, support, damping='frozen')
                adapter.score_parts(parts, support, damping='recompute')
        np.testing.assert_array_equal(adapter.predict_batch(self.history), original.predict_batch(self.history))
        changed = self.graph.copy().tolil()
        changed[0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'another graph'):
            OriginalMechanism(self.config).fit(changed.tocsr(), shared_model=original)
        with self.assertRaisesRegex(ValueError, 'configuration'):
            OriginalMechanism({**self.config, 'w2_loc': .3}).fit(self.graph, shared_model=original)

    def test_norm_match_changes_only_local_magnitude_and_reports_zero_failure(self):
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history, [8, 4, 37])
        target_norm = np.linalg.norm(parts['b3'].astype(np.float64), axis=1)
        for policy in ('degree', 'random'):
            result = adapter.score_parts(parts, policy, damping='frozen', norm_match_original=True,
                                          return_details=True)
            np.testing.assert_allclose(result['local_norm'], target_norm, rtol=1e-7, atol=1e-12)
            np.testing.assert_array_equal(result['alpha'], parts['alpha'])
            self.assertFalse(result['norm_match_failed'].any())
            self.assertEqual(result['norm_match_scale'][-1], 1.)
        absent = adapter.score_parts(parts, damping='frozen', local_enabled=False,
                                      norm_match_original=True, return_details=True)
        np.testing.assert_array_equal(absent['norm_match_failed'], target_norm > 0)
        np.testing.assert_array_equal(absent['local_norm'], 0)
        np.testing.assert_array_equal(absent['scores'], adapter.score_parts(parts, damping='frozen', local_enabled=False))
        with self.assertRaisesRegex(ValueError, 'frozen'):
            adapter.score_parts(parts, damping='recompute', norm_match_original=True)

    def test_invalid_inputs_and_empty_queries(self):
        adapter = self.adapter
        parts = adapter.prepare_batch(self.history[:0], np.array([], dtype=np.int64))
        for support in adapter.SUPPORTS:
            self.assertEqual(adapter.score_parts(parts, support).shape, (0, 7))
        with self.assertRaises(ValueError):
            adapter.prepare_batch(self.history, [0, 1])
        with self.assertRaises(ValueError):
            adapter.prepare_batch(self.history, [0., 1., 2.])
        with self.assertRaises(ValueError):
            adapter.score_parts(parts, 'unknown')
        with self.assertRaises(ValueError):
            adapter.score_parts(parts, damping='new_anchor')
        with self.assertRaises(ValueError):
            adapter.score_parts(parts, m_keep=0)
        with self.assertRaises(ValueError):
            adapter.local_signal(parts, kernel='invalid')


if __name__ == '__main__':
    unittest.main()
