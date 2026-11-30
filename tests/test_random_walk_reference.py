"""Dense full-bipartite transition oracles for sparse random-walk scores."""
import unittest

import numpy as np
import scipy.sparse as sp

from models.random_walk_reference import RandomWalkReference


def example_graph():
    # Different item/user degrees, plus an isolated user and an isolated item.
    return sp.csr_matrix(np.array([
        [1, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float64))


def bipartite_transition_power(graph, alpha, steps):
    """Independent oracle: construct all graph vertices, normalize, then cube."""
    raw = graph.toarray()
    n_users, n_items = raw.shape
    adjacency = np.block([[np.zeros((n_users, n_users)), raw],
                          [raw.T, np.zeros((n_items, n_items))]])
    degree = adjacency.sum(axis=1)
    transitions = np.zeros_like(adjacency)
    active = degree > 0
    transitions[active] = adjacency[active] / degree[active, None]
    powered = np.zeros_like(transitions)
    nonzero = transitions > 0
    powered[nonzero] = transitions[nonzero] ** alpha
    return np.linalg.matrix_power(powered, steps)


class RandomWalkReferenceTests(unittest.TestCase):
    def test_training_histories_match_full_bipartite_cube(self):
        graph = example_graph()
        for alpha in (0.0, 0.5, 1.0, 1.75, 2.5):
            for beta in (0.0, 0.375, 1.0):
                with self.subTest(alpha=alpha, beta=beta):
                    full = bipartite_transition_power(graph, alpha, 3)
                    expected = full[:graph.shape[0], graph.shape[0]:].copy()
                    item_degrees = graph.toarray().sum(axis=0)
                    for item, degree in enumerate(item_degrees):
                        if degree:
                            expected[:, item] /= degree ** beta
                    model = RandomWalkReference(alpha, beta).fit(graph)
                    actual = model.predict_batch(graph)
                    np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=2e-14)
                    self.assertEqual(actual.dtype, np.float64)

    def test_fold_in_queries_match_fixed_graph_two_step_oracle(self):
        graph = example_graph()
        query = sp.csr_matrix(np.array([[1, 0, 0, 0, 1, 0, 0],
                                       [0, 1, 0, 0, 0, 1, 1],
                                       [0, 0, 0, 0, 0, 0, 1],
                                       [0, 0, 0, 0, 0, 0, 0]], dtype=np.float64))
        for alpha, beta in ((0.5, 0.0), (1.0, 0.0), (1.0, 0.75), (1.75, 0.25)):
            with self.subTest(alpha=alpha, beta=beta):
                transition2 = bipartite_transition_power(graph, alpha, 2)
                initial = np.zeros((query.shape[0], sum(graph.shape)))
                for user, history in enumerate(query.toarray()):
                    count = history.sum()
                    if count:
                        initial[user, graph.shape[0]:] = (history / count) ** alpha
                expected = (initial @ transition2)[:, graph.shape[0]:]
                for item, degree in enumerate(graph.toarray().sum(axis=0)):
                    if degree:
                        expected[:, item] /= degree ** beta
                model = RandomWalkReference(alpha, beta).fit(graph)
                np.testing.assert_allclose(model.predict_batch(query), expected, atol=2e-15, rtol=2e-14)

    def test_p3_family_intersection_and_probability_mass(self):
        graph = example_graph()
        p3 = RandomWalkReference(alpha=1, beta=0).fit(graph).predict_batch(graph)
        # P3-alpha(alpha=1) and original RP3-beta(beta=0) share precisely P3.
        expected = bipartite_transition_power(graph, 1, 3)[:graph.shape[0], graph.shape[0]:]
        np.testing.assert_allclose(p3, expected, atol=2e-15, rtol=2e-14)
        np.testing.assert_allclose(p3.sum(axis=1), [1, 1, 1, 1, 0], atol=2e-15)

    def test_empty_and_isolated_queries_and_vertices(self):
        graph = example_graph()
        model = RandomWalkReference(0, 0).fit(graph)
        empty = sp.csr_matrix((2, graph.shape[1]))
        self.assertTrue(np.array_equal(model.predict_batch(empty), np.zeros(empty.shape)))
        self.assertEqual(model.predict_batch(empty[:0]).shape, (0, graph.shape[1]))
        scores = model.predict_batch(graph)
        self.assertTrue(np.array_equal(scores[-1], np.zeros(graph.shape[1])))
        self.assertTrue(np.array_equal(scores[:, -1], np.zeros(graph.shape[0])))
        zero_model = RandomWalkReference(1, .5).fit(sp.csr_matrix((3, 7)))
        self.assertTrue(np.array_equal(zero_model.predict_batch(graph[:1]), np.zeros((1, 7))))

    def test_input_validation(self):
        graph = example_graph()
        with self.assertRaisesRegex(RuntimeError, "fit"):
            RandomWalkReference().predict_batch(graph)
        for bad in (graph * .5, graph * -1):
            with self.assertRaisesRegex(ValueError, "binary"):
                RandomWalkReference().fit(bad)
        bad = graph.copy()
        bad.data[0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            RandomWalkReference().fit(bad)
        model = RandomWalkReference().fit(graph)
        for bad in (graph * 2, graph * .5):
            with self.assertRaisesRegex(ValueError, "binary"):
                model.predict_batch(bad)
        with self.assertRaisesRegex(ValueError, "dimension"):
            model.predict_batch(graph[:, :-1])
        with self.assertRaises(TypeError):
            model.predict_batch(graph.toarray())
        for alpha, beta in ((-1, 0), (1, -1), (np.nan, 0), (1, np.inf)):
            with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                RandomWalkReference(alpha, beta)

    def test_metadata_and_input_isolation(self):
        graph = example_graph()
        original = graph.copy()
        model = RandomWalkReference(.5, .25).fit(graph)
        first = model.predict_batch(graph)
        again = np.concatenate([model.predict_batch(graph[:2]), model.predict_batch(graph[2:])])
        np.testing.assert_array_equal(first, again)
        self.assertEqual((graph != original).nnz, 0)
        graph.data[:] = 0
        self.assertGreater(model.graph.nnz, 0)
        meta = model.metadata()
        self.assertEqual(meta['shape'], list(original.shape))
        self.assertEqual(meta['dtype'], 'float64')
        self.assertTrue(meta['no_item_gram_matrix'])
        self.assertIsNone(meta['similarity_pruning'])


if __name__ == '__main__':
    unittest.main()
