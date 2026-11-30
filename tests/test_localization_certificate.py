"""Independent path, interval-corner and native-oracle diagnostics."""
import copy
import itertools
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from experiments.localization_certificate import LocalizationCertificate, score_intervals, certify_topk
from models.proposed_model import CMGegenCF


def path_oracle(a, x, support):
    out = np.zeros(a.shape[1])
    for i, u, j, v, k in itertools.product(range(a.shape[1]), range(a.shape[0]),
                                         range(a.shape[1]), range(a.shape[0]), range(a.shape[1])):
        if support[j] and j != i and v != u and k != j:
            out[k] += x[i] * a[u, i] * a[u, j] * a[v, j] * a[v, k]
    return out


def damping(b2, b3, b4, degrees, mean_rho, mean_log, low, high):
    ratio = (np.linalg.norm(b3 + b4, axis=1) + 1e-10) / (np.linalg.norm(b2, axis=1) + 1e-10)
    return np.clip(np.sqrt(ratio / mean_rho) * (np.log1p(np.maximum(degrees, 1)) / mean_log)**.15, low, high)


class TestLocalizationCertificate(unittest.TestCase):
    def test_top_m_minimizes_only_the_threshold_envelope_at_fixed_count_budget(self):
        a = np.array([[.2, .5, .1, 0, 0], [.4, .2, .3, .8, 0], [0, .2, .9, .1, 0]])
        cert = LocalizationCertificate(a)
        cavity = cert.prepare([1., 0, .3, 0, 0])['cavity'][0]
        positive = np.flatnonzero(cavity > 0)
        ranked = positive[np.lexsort((positive, -cavity[positive]))]
        for budget in (1, 2, 4, 5):
            top = np.zeros(5, dtype=bool)
            top[ranked[:budget]] = True
            best = cert.cheap_bound(cavity, top)
            for count in range(budget + 1):
                for chosen in itertools.combinations(range(5), count):
                    candidate = np.zeros(5, dtype=bool)
                    candidate[list(chosen)] = True
                    other = cert.cheap_bound(cavity, candidate)
                    self.assertLessEqual(best['threshold'][0], other['threshold'][0])
                    self.assertTrue(np.all(best['threshold_bound'] <= other['threshold_bound']))

    def test_full_nb_is_linear_but_query_top_m_is_not_additive(self):
        a = np.ones((3, 4)) / np.sqrt(12.)
        cert = LocalizationCertificate(a)
        x = np.array([[1., 0, 0, 0], [0., 1., 0, 0], [1., 1., 0, 0]])
        prepared = cert.prepare(x)
        support = np.zeros_like(x, dtype=bool)
        for row in range(3):
            item = np.lexsort((np.arange(4), -prepared['cavity'][row]))[0]
            support[row, item] = True
        np.testing.assert_array_equal(np.argmax(support, axis=1), [1, 0, 2])
        local = cert.analyze(prepared, support)['local_nb']
        expected = np.array([[1., 0, 1, 1], [0, 1., 1, 1], [2., 2., 0, 2.]]) / 24
        np.testing.assert_allclose(local, expected, atol=2e-15)
        self.assertGreater(np.linalg.norm((local[2] - local[0] - local[1])[[2, 3]]), .08)
        np.testing.assert_allclose(prepared['full_nb'][2], prepared['full_nb'][0] + prepared['full_nb'][1], atol=2e-15)

    def test_full_nb_operator_matrix_identity_matches_paths(self):
        rng = np.random.default_rng(77)
        a = rng.uniform(.1, .8, (4, 5)) * (rng.random((4, 5)) > .25)
        p = a.T @ a
        di = np.diag(np.diag(p))
        du = np.diag((a * a).sum(axis=1))
        d4 = np.diag((a**4).sum(axis=0))
        h = (p - di) @ (p - di) - a.T @ du @ a + a.T @ (a**3) + (a**3).T @ a - d4
        cert = LocalizationCertificate(a)
        x = rng.uniform(size=(3, 5))
        np.testing.assert_allclose(cert.prepare(x)['full_nb'], x @ h.T, atol=5e-14)
        np.testing.assert_allclose(h, h.T, atol=1e-15)
        for row in range(3):
            np.testing.assert_allclose(h @ x[row], path_oracle(a, x[row], np.ones(5, bool)), atol=5e-14)

    def test_cheap_bound_reuses_only_cached_row_sum_and_records_input_scope(self):
        a = np.array([[.2, .5, 0, .1], [.3, 0, .8, .2]])
        cert = LocalizationCertificate(a)
        x = np.array([1., 0, 0, 0])
        cavity = (a.T @ a - np.diag(np.diag(a.T @ a))) @ x
        support = np.array([False, False, True, False])
        p_off = a.T @ a - np.diag(np.diag(a.T @ a))
        expected = np.max(cavity * ~support) * p_off.sum(axis=1)
        with mock.patch.object(cert, 'a', None), mock.patch.object(cert, 'at', None), \
                mock.patch.object(cert, '_selected', side_effect=AssertionError('No NB computation')), \
                mock.patch.object(cert, 'prepare', side_effect=AssertionError('No query graph pass')):
            result = cert.cheap_bound(cavity, support, cavity_source='native_FP32')
        np.testing.assert_allclose(result['threshold_bound'][0], expected)
        self.assertEqual(result['input_cavity_provenance'], 'native_FP32')
        self.assertFalse(result['input_roundoff_included'])

    def test_exact_path_partition_and_both_bounds(self):
        rng = np.random.default_rng(81)
        for _ in range(8):
            a = rng.uniform(.05, .7, (4, 5)) * (rng.random((4, 5)) > .3)
            x = rng.random((3, 5)) * (rng.random((3, 5)) > .5)
            support = rng.random((3, 5)) > .5
            cert = LocalizationCertificate(sp.csr_matrix(a))
            prepared = cert.prepare(x)
            result = cert.analyze(prepared, support)
            for row in range(3):
                selected = path_oracle(a, x[row], support[row])
                omitted = path_oracle(a, x[row], ~support[row])
                np.testing.assert_allclose(result['local_nb'][row], selected, atol=2e-14, rtol=1e-13)
                np.testing.assert_allclose(result['exact_tail'][row], omitted, atol=2e-14, rtol=1e-13)
                self.assertTrue(np.all(omitted <= result['propagated_bound'][row] + 2e-14))
                self.assertTrue(np.all(result['propagated_bound'][row] <= result['threshold_bound'][row] + 2e-14))
            np.testing.assert_allclose(result['local_nb'] + result['exact_tail'], prepared['full_nb'], atol=2e-14)

    def test_complete_bipartite_rank_one_does_not_imply_zero_truncation_tail(self):
        a = np.ones((3, 4)) / np.sqrt(12.)
        cert = LocalizationCertificate(a)
        prepared = cert.prepare([1., 0, 0, 0])
        support = np.array([False, True, False, False])
        result = cert.analyze(prepared, support)
        self.assertEqual(np.linalg.matrix_rank(a.T @ a), 1)
        self.assertGreater(np.linalg.norm(result['exact_tail']), .1)
        self.assertGreater(result['threshold_bound'].max(), 0)
        self.assertTrue(np.all(result['exact_tail'] <= result['threshold_bound'] + 1e-14))
        # This bound concerns localization, not the old spectral-tail assertion.
        q = np.ones(4) / 2
        full = prepared['full_nb'][0]
        self.assertGreater(np.linalg.norm(full - (full @ q) * q), .01)

    def test_full_empty_support_empty_query_and_star(self):
        a = np.array([[1., 2, 3, 0]])
        cert = LocalizationCertificate(a)
        prepared = cert.prepare([[1., 0, 0, 0], [0, 0, 0, 0]])
        for chosen in (np.ones((2, 4), bool), np.zeros((2, 4), bool)):
            result = cert.analyze(prepared, chosen)
            np.testing.assert_allclose(result['local_nb'], 0, atol=1e-13)
            np.testing.assert_allclose(result['exact_tail'], 0, atol=1e-13)
            np.testing.assert_array_equal(result['threshold_bound'][1], 0)
        full = cert.analyze(prepared, np.ones((2, 4), bool))
        np.testing.assert_array_equal(full['threshold_bound'], 0)

    def test_native_nb_parity_at_fixed_fitted_state(self):
        graph = sp.csr_matrix(np.array([
            [1, 1, 0, 1, 0, 1], [1, 0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 0],
            [0, 1, 0, 1, 1, 1]], dtype=np.float32))
        model = CMGegenCF(svd_rank=2, r_res=2, m_keep=2, gamma_res=.3,
                          eta_in=.1, eta_out=.2).fit(graph)
        h = graph[:2]
        cert = LocalizationCertificate(model.op_data['R_bar'])
        prepared = cert.prepare(h.toarray().astype(np.float64) * model.w_in)
        support = np.zeros(h.shape, bool)
        for row in range(2):
            support[row, np.lexsort((np.arange(h.shape[1]), -prepared['cavity'][row]))[:2]] = True
        result = cert.analyze(prepared, support)
        b2, b3, b4, alpha = model.compute_scoring_bases(h)
        full_model = copy.copy(model)
        full_model.m_keep = h.shape[1]
        full_b2, full_b3, full_b4, full_alpha = full_model.compute_scoring_bases(h)
        scale = model.w_out / model.op_data['s_morozov']**2
        np.testing.assert_allclose(result['local_nb'] * scale, b3, rtol=4e-6, atol=4e-8)
        np.testing.assert_allclose(result['full_nb'] * scale, full_b3, rtol=4e-6, atol=4e-8)
        np.testing.assert_array_equal(b2, full_b2)
        np.testing.assert_array_equal(b4, full_b4)
        intervals = score_intervals(model.predict_batch(h), b2, b3, b4, alpha,
            result['threshold_bound'] * scale, w_local=model.w2_loc, w_spectral=model.w2_spec,
            degrees=np.asarray(h.sum(axis=1)).ravel(), mean_rho=model.op_data['mean_rho_fit'],
            mean_log_degree=model.op_data['mean_log_du_fit'],
            clip_min=model.sure_clip_min, clip_max=model.sure_clip_max)
        target = full_model.predict_batch(h)
        self.assertTrue(np.all(target >= intervals['lower'] - 1e-6))
        self.assertTrue(np.all(target <= intervals['upper'] + 1e-6))

    def test_adaptive_and_fixed_score_intervals_enclose_box_samples(self):
        rng = np.random.default_rng(54)
        b2, b3 = rng.random((2, 7)), rng.random((2, 7))
        b4 = rng.normal(0, 1, (2, 7))
        upper_tail = rng.random((2, 7)) * .4
        degree, anchor, log_anchor = np.array([2., 19.]), .9, 1.4
        alpha = damping(b2, b3, b4, degree, anchor, log_anchor, .75, 1.35)
        residual = rng.normal(size=(2, 7))
        score = b2 - alpha[:, None] * (.8 * b3 + .4 * b4) + residual
        for policy, full_anchor in [('frozen', anchor), ('recompute', anchor), ('recompute', 1.1)]:
            limits = score_intervals(score, b2, b3, b4, alpha, upper_tail,
                w_local=.8, w_spectral=.4, degrees=degree, mean_rho=anchor,
                mean_log_degree=log_anchor, clip_min=.75, clip_max=1.35,
                damping=policy, mean_rho_full=(.8, 1.2))
            for _ in range(60):
                delta = rng.random((2, 7)) * upper_tail
                a_full = alpha if policy == 'frozen' else damping(b2, b3 + delta, b4, degree, full_anchor, log_anchor, .75, 1.35)
                actual = b2 - a_full[:, None] * (.8 * (b3 + delta) + .4 * b4) + residual
                self.assertTrue(np.all(actual >= limits['lower'] - 1e-12))
                self.assertTrue(np.all(actual <= limits['upper'] + 1e-12))
            if policy == 'frozen':
                np.testing.assert_array_equal(limits['upper'], score)
                np.testing.assert_allclose(limits['lower'], score - alpha[:, None] * .8 * upper_tail)

    def test_rank_certificate_exhaustive_corners_and_stable_ties(self):
        rng = np.random.default_rng(91)
        for _ in range(40):
            center = rng.normal(size=(1, 5))
            radius = rng.uniform(0, .3, (1, 5))
            lower, upper = center - radius, center + radius
            eligible = np.array([[True, True, False, True, True]])
            result = certify_topk(center, lower, upper, k=2, eligible=eligible)
            for mask in itertools.product([False, True], repeat=5):
                value = np.where(mask, upper, lower)
                allowed = np.flatnonzero(eligible[0])
                actual = allowed[np.lexsort((allowed, -value[0, allowed]))][:2]
                if result['set_preserved'][0]:
                    self.assertEqual(set(actual), set(result['topk'][0]))
                if result['order_preserved'][0]:
                    np.testing.assert_array_equal(actual, result['topk'][0])
        equal = np.zeros((1, 5))
        exact = certify_topk(equal, equal, equal, k=2)
        self.assertTrue(exact['order_preserved'][0])
        np.testing.assert_array_equal(exact['topk'][0], [0, 1])
        shifted = np.array([[0., 0., 2., 0., 0.]])
        self.assertFalse(certify_topk(equal, shifted, shifted, k=2)['set_preserved'][0])

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            LocalizationCertificate([[1, -1]])
        cert = LocalizationCertificate(np.ones((3, 4)))
        with self.assertRaises(ValueError):
            cert.prepare([1, 2])
        prepared = cert.prepare(np.ones(4))
        with self.assertRaises(ValueError):
            cert.analyze(prepared, [1, 0, 0, 0])
        with self.assertRaises(ValueError):
            LocalizationCertificate(np.ones((3, 4))).analyze(prepared, np.ones(4, bool))
        with self.assertRaises(ValueError):
            certify_topk([[1, 2]], [[2, 1]], [[1, 2]])
        with self.assertRaises(ValueError):
            score_intervals([[1, 2]], [[1, 2]], [[1, 2]], [[1, 2]], [1], [[1, -1]],
                            w_local=1, w_spectral=1, damping='frozen')


if __name__ == '__main__':
    unittest.main()
