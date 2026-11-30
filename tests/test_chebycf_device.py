"""Small fitted-factor CPU/CUDA oracles for ChebyCF device execution."""
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp
import torch

from experiments.chebycf_device import ChebyCFDeviceReference
from models.chebycf_reference import ChebyCFReference, AUTHOR_COMMIT


def example_graph():
    rng = np.random.RandomState(17)
    dense = (rng.uniform(size=(26, 31)) < .27).astype(np.float32)
    dense[-1] = 0
    dense[:, -1] = 0
    return sp.csr_matrix(dense)


class ChebyCFDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = example_graph()
        history = cls.graph[:7].toarray()
        history[0, -1] = 1  # A graph-isolated item in a valid binary query.
        history[-1] = 0     # Empty query history remains supported.
        cls.history = sp.csr_matrix(history)

    def compare_device(self, device):
        for beta in (0., .4):
            with self.subTest(device=device, beta=beta):
                ref = ChebyCFReference(K=8, phi=1.5, eta=3, alpha=.2,
                                       beta=beta, seed=2024).fit(self.graph)
                phis = [.75, 1.5, 3.]
                expected = ref.predict_components(self.history, phis)
                # Construction and parameter selection must not refit any SVD.
                with mock.patch('models.chebycf_reference.svds',
                                side_effect=AssertionError('No repeated factorization')):
                    adapter = ChebyCFDeviceReference(ref, device=device)
                    with mock.patch.object(adapter, '_shifted_laplacian',
                                           wraps=adapter._shifted_laplacian) as operator:
                        actual = adapter.predict_components(self.history, phis + [1.5])
                    self.assertEqual(operator.call_count, 8)
                    self.assertEqual(set(actual['polynomial']), set(phis))
                    np.testing.assert_allclose(actual['ideal'], expected['ideal'], atol=2e-5, rtol=2e-5)
                    self.assertEqual(actual['ideal'].dtype, np.float32)
                    for phi in phis:
                        np.testing.assert_allclose(actual['polynomial'][phi], expected['polynomial'][phi],
                                                   atol=2e-5, rtol=2e-5)
                        self.assertEqual(actual['polynomial'][phi].dtype, np.float32)
                        self.assertTrue(actual['polynomial'][phi].flags.c_contiguous)
                        for alpha in (0., .2):
                            adapter.set_parameters(phi, alpha)
                            # Existing CPU prediction path is the complete-score oracle.
                            ref.phi, ref.alpha = phi, alpha
                            np.testing.assert_allclose(adapter.predict_batch(self.history),
                                                       ref.predict_batch(self.history),
                                                       atol=2e-5, rtol=2e-5)
                    self.assertEqual(adapter.norm_inter.layout, torch.sparse_csr)
                    self.assertEqual(adapter.norm_inter_t.layout, torch.sparse_csr)
                    self.assertEqual(tuple(adapter.norm_inter.shape), self.graph.shape)
                    self.assertFalse(adapter.vt.requires_grad)
                    self.assertEqual(adapter.ideal_rank, 3)

    def test_cpu_shared_recurrence_and_complete_score_oracles(self):
        self.compare_device('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable; no implicit CPU fallback')
    def test_cuda_shared_recurrence_and_complete_score_oracles(self):
        self.compare_device('cuda')

    def test_copy_does_not_alias_or_mutate_fitted_cpu_state(self):
        ref = ChebyCFReference(K=8, phi=1.5, eta=3, alpha=.2, beta=.4).fit(self.graph)
        original = [ref.norm_inter.data.copy(), ref.pre_norm.copy(), ref.post_norm.copy(), ref.vt.copy()]
        adapter = ChebyCFDeviceReference(ref, device='cpu')
        before = adapter.predict_batch(self.history)
        for actual, expected in zip([ref.norm_inter.data, ref.pre_norm, ref.post_norm, ref.vt], original):
            np.testing.assert_array_equal(actual, expected)
        ref.norm_inter.data[:] = 0
        ref.pre_norm[:] = 0
        ref.post_norm[:] = 0
        ref.vt[:] = 0
        np.testing.assert_array_equal(adapter.predict_batch(self.history), before)
        metadata = adapter.metadata()
        self.assertEqual(metadata['author_commit'], AUTHOR_COMMIT)
        self.assertTrue(metadata['copied_from_fitted_cpu_reference'])
        self.assertFalse(metadata['factorization_performed_by_adapter'])
        self.assertFalse(metadata['automatic_device_fallback'])
        self.assertTrue(metadata['no_dense_item_gram'])
        self.assertEqual(metadata['actual_ideal_rank'], 3)

    def test_unfitted_reference_and_dimension_errors(self):
        for ref in (None, ChebyCFReference(eta=3)):
            with self.assertRaisesRegex(RuntimeError, 'fitted ChebyCFReference'):
                ChebyCFDeviceReference(ref, device='cpu')
        ref = ChebyCFReference(eta=3).fit(self.graph)
        adapter = ChebyCFDeviceReference(ref, device='cpu')
        with self.assertRaisesRegex(ValueError, 'item dimension'):
            adapter.predict_batch(self.history[:, :-1])
        with self.assertRaisesRegex(ValueError, 'binary'):
            adapter.predict_batch(self.history * 2)
        with self.assertRaisesRegex(ValueError, 'At least one phi'):
            adapter.predict_components(self.history, [])
        for phi in (0., -1., np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, 'phi'):
                adapter.set_parameters(phi, .2)
        for alpha in (-1., np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, 'alpha'):
                adapter.set_parameters(1.5, alpha)
        self.assertEqual(adapter.phi, ref.phi)
        self.assertEqual(adapter.alpha, ref.alpha)

    def test_empty_query_batch_and_empty_histories(self):
        ref = ChebyCFReference(eta=3).fit(self.graph)
        adapter = ChebyCFDeviceReference(ref, device='cpu')
        empty = adapter.predict_components(self.history[:0], [1.5, 3.])
        self.assertEqual(empty['ideal'].shape, (0, self.graph.shape[1]))
        for value in empty['polynomial'].values():
            self.assertEqual(value.shape, (0, self.graph.shape[1]))
        np.testing.assert_array_equal(adapter.predict_batch(self.history[-1:]), 0)

    def test_zero_ideal_branch_cannot_silently_activate_missing_factors(self):
        ref = ChebyCFReference(eta=3, alpha=0., beta=.4).fit(self.graph)
        adapter = ChebyCFDeviceReference(ref, device='cpu')
        np.testing.assert_allclose(adapter.predict_batch(self.history), ref.predict_batch(self.history),
                                   atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(adapter.predict_components(self.history, [1.5])['ideal'], 0)
        with self.assertRaisesRegex(ValueError, 'Ideal factors were not fitted'):
            adapter.set_parameters(1.5, .2)
        # eta=0 is an explicitly empty ideal filter, not a lost fitted branch.
        ref_zero_rank = ChebyCFReference(eta=0, alpha=.2).fit(self.graph)
        zero_rank = ChebyCFDeviceReference(ref_zero_rank, device='cpu')
        np.testing.assert_allclose(zero_rank.predict_batch(self.history), ref_zero_rank.predict_batch(self.history),
                                   atol=2e-5, rtol=2e-5)

    def test_explicit_device_validation_and_no_cuda_fallback(self):
        ref = ChebyCFReference(eta=3).fit(self.graph)
        with self.assertRaisesRegex(ValueError, 'CPU or CUDA'):
            ChebyCFDeviceReference(ref, device='meta')
        with mock.patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'no automatic fallback'):
                ChebyCFDeviceReference(ref, device='cuda')


if __name__ == '__main__':
    unittest.main()
