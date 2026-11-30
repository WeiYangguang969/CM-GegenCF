"""Isolation and reconstruction checks for the new baseline validation split."""
import unittest

import numpy as np
import scipy.sparse as sp

from scripts.run_cscwd_baseline_extension import make_validation


DATASETS = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book', 'ml20m']


def example_graph():
    rng = np.random.default_rng(2718)
    dense = (rng.random((32, 21)) < .28).astype(np.float32)
    dense[:, -1] = 0
    dense[0] = 0
    dense[1] = 0
    dense[1, 0] = 1
    dense[2] = 0
    dense[2, :2] = 1
    return sp.csr_matrix(dense)


def config(fraction=.2):
    return {'datasets': DATASETS, 'split_seed': 20261131,
            'validation_users': 8, 'holdout_fraction': fraction}


class BaselineExtensionProtocolTests(unittest.TestCase):
    def assert_common_invariants(self, source, graph, history, truth, users, seed, ds, cfg):
        self.assertEqual(seed, cfg['split_seed'] + DATASETS.index(ds))
        self.assertEqual(len(users), cfg['validation_users'])
        self.assertTrue(np.all(np.diff(users) > 0))
        self.assertTrue(np.all(np.diff(source.indptr)[users] >= 2))
        self.assertEqual(history.shape, (len(users), source.shape[1]))
        self.assertEqual(truth.shape, history.shape)
        self.assertEqual(graph.shape, source.shape)
        self.assertEqual(history.multiply(truth).nnz, 0)
        self.assertEqual((history + truth != source[users]).nnz, 0)
        self.assertTrue(np.all(np.diff(history.indptr) > 0))
        self.assertTrue(np.all(np.diff(truth.indptr) > 0))
        expected_targets = [min(d - 1, max(1, int(np.floor(cfg['holdout_fraction'] * d))))
                            for d in np.diff(source.indptr)[users]]
        np.testing.assert_array_equal(np.diff(truth.indptr), expected_targets)
        self.assertEqual(graph[users].multiply(truth).nnz, 0)
        complement = np.setdiff1d(np.arange(source.shape[0]), users)
        self.assertEqual((graph[complement] != source[complement]).nnz, 0)
        self.assertEqual(graph[:, -1].nnz, 0)
        for matrix in (graph, history, truth):
            self.assertTrue(matrix.has_canonical_format)
            self.assertTrue(np.all(matrix.data == 1))

    def test_shared_user_validation_removes_only_target_edges(self):
        source = example_graph()
        before = source.copy()
        cfg = config()
        for ds in DATASETS[:-1]:
            with self.subTest(dataset=ds):
                graph, history, truth, users, seed = make_validation(source, ds, cfg)
                self.assert_common_invariants(source, graph, history, truth, users, seed, ds, cfg)
                self.assertEqual((graph[users] != history).nnz, 0)
                coo = truth.tocoo()
                global_targets = sp.csr_matrix((coo.data, (users[coo.row], coo.col)),
                                               shape=source.shape)
                self.assertEqual((graph + global_targets != source).nnz, 0)
                self.assertEqual(source.nnz - graph.nnz, truth.nnz)
                np.testing.assert_array_equal(source.data, before.data)
                np.testing.assert_array_equal(source.indices, before.indices)
                np.testing.assert_array_equal(source.indptr, before.indptr)

    def test_ml_validation_has_no_user_history_or_targets_in_fit(self):
        source = example_graph()
        before = source.copy()
        cfg = config()
        graph, history, truth, users, seed = make_validation(source, 'ml20m', cfg)
        self.assert_common_invariants(source, graph, history, truth, users, seed, 'ml20m', cfg)
        self.assertEqual(graph[users].nnz, 0)
        self.assertEqual(graph[users].multiply(history).nnz, 0)
        self.assertEqual(source.nnz - graph.nnz, source[users].nnz)
        # Empty retained rows are algebraically equivalent to excluding users.
        complement = np.setdiff1d(np.arange(source.shape[0]), users)
        np.testing.assert_array_equal((graph.T @ graph).toarray(),
                                      (source[complement].T @ source[complement]).toarray())
        restored = graph.tolil()
        restored[users] = history + truth
        self.assertEqual((restored.tocsr() != source).nnz, 0)
        np.testing.assert_array_equal(source.data, before.data)
        np.testing.assert_array_equal(source.indices, before.indices)
        np.testing.assert_array_equal(source.indptr, before.indptr)

    def test_seed_reproduces_ids_edges_and_targets(self):
        source = example_graph()
        for ds in ('lastfm', 'ml20m'):
            a = make_validation(source, ds, config())
            b = make_validation(source, ds, config())
            for left, right in zip(a[:3], b[:3]):
                self.assertEqual((left != right).nnz, 0)
            np.testing.assert_array_equal(a[3], b[3])
            self.assertEqual(a[4], b[4])

    def test_fraction_boundaries_retain_nonempty_query_and_target(self):
        source = example_graph()
        for fraction in (.01, .99):
            for ds in ('lastfm', 'ml20m'):
                with self.subTest(fraction=fraction, dataset=ds):
                    cfg = config(fraction)
                    result = make_validation(source, ds, cfg)
                    self.assert_common_invariants(source, *result, ds, cfg)

    def test_insufficient_users_raises_without_silent_reduction(self):
        source = example_graph()
        before = source.copy()
        cfg = config()
        cfg['validation_users'] = source.shape[0]
        with self.assertRaisesRegex(ValueError, 'Insufficient validation users'):
            make_validation(source, 'lastfm', cfg)
        self.assertEqual((source != before).nnz, 0)


if __name__ == '__main__':
    unittest.main()
