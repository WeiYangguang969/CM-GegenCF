"""Small CPU oracles against pinned, unmodified author ChebyCF source."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from models.chebycf_reference import AUTHOR_COMMIT, ChebyCFReference, author_coefficients

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/redesign_20261124/sources/chebycf"


def load_author(name, relative):
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    if manifest["commit"] != AUTHOR_COMMIT:
        raise AssertionError("Oracle source commit differs from adapter provenance")
    path = SOURCE / relative
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["files"][relative]["sha256"]:
        raise AssertionError("Pinned author source has been modified")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example_graph():
    rng = np.random.RandomState(17)
    dense = (rng.uniform(size=(26, 31)) < .27).astype(np.float32)
    dense[-1] = 0
    dense[:, -1] = 0
    return sp.csr_matrix(dense)


class ChebyCFReferenceTests(unittest.TestCase):
    def test_shared_grid_scores_and_sparse_work(self):
        graph = example_graph()
        base = ChebyCFReference(K=8, phi=1.5, eta=3, alpha=.2, beta=.4).fit(graph)
        history = graph[:4]
        phis = [.75, 1.5, 3.]
        with mock.patch.object(base, "_shifted_laplacian", wraps=base._shifted_laplacian) as operator:
            components = base.components(history, phis)
        self.assertEqual(operator.call_count, 8)
        with mock.patch("models.chebycf_reference.svds", side_effect=AssertionError("Repeated factorization")):
            for phi in phis:
                for alpha in (0., .2, .5):
                    candidate = ChebyCFReference(K=8, phi=phi, eta=3, alpha=alpha, beta=.4).fit(graph, reuse=base)
                    expected = candidate.predict_batch(history)
                    actual = components["polynomial"][phi] + alpha * components["ideal"]
                    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
                    self.assertTrue(candidate.factorization_reused)

    def test_factor_reuse_checks_graph_seed_and_rank(self):
        graph = example_graph()
        base = ChebyCFReference(eta=3).fit(graph)
        changed = graph.copy().tolil()
        changed[0, 0] = 1 - changed[0, 0]
        for candidate, fit_graph in (
            (ChebyCFReference(eta=3), changed.tocsr()),
            (ChebyCFReference(eta=3, seed=4), graph),
            (ChebyCFReference(eta=4), graph),
        ):
            with self.assertRaisesRegex(ValueError, "identical graph, seed and sufficient fitted rank"):
                candidate.fit(fit_graph, reuse=base)
        with self.assertRaisesRegex(ValueError, "smaller than both fitting dimensions"):
            ChebyCFReference(eta=26).fit(graph)

    def test_factorized_operator_equals_dense_definition(self):
        graph = example_graph()
        model = ChebyCFReference(eta=0, beta=0).fit(graph)
        signal = np.random.RandomState(9).normal(size=(graph.shape[1], 4)).astype(np.float32)
        normalized = model.norm_inter.toarray()
        expected = (np.eye(graph.shape[1]) - 2 * normalized.T @ normalized) @ signal
        np.testing.assert_allclose(model._shifted_laplacian(signal), expected, atol=1e-6, rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "binary"):
            model.predict_batch(graph[:4] * 2)
        with self.assertRaisesRegex(ValueError, "item dimension"):
            model.predict_batch(graph[:4, :-1])


@unittest.skipIf(torch is None, "Torch is needed only to execute the pinned author oracle")
class PinnedAuthorOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (SOURCE / "manifest.json").is_file():
            raise unittest.SkipTest(
                "Optional upstream oracle is not bundled; run "
                "python scripts/fetch_reference_sources.py chebycf --fetch")
        cls.author_module = load_author("chebycf_author_module", "src/module.py")
        with mock.patch.dict(sys.modules, {"src.module": cls.author_module}):
            cls.author_model = load_author("chebycf_author_model", "src/model.py")

    def test_rounded_author_coefficients(self):
        graph = example_graph()
        for order in (1, 4, 8):
            for phi in (1.5, 10., 15.):
                with self.subTest(K=order, phi=phi):
                    original = self.author_module.ChebyFilter(order, phi)
                    original.fit(graph)
                    np.testing.assert_allclose(author_coefficients(order, phi), original.coeffs.numpy(),
                                               atol=2e-7, rtol=2e-6)

    def test_complete_author_forward_and_independent_svd(self):
        graph = example_graph()
        history = graph[:5].toarray()
        # Includes a history signal for a graph-isolated item to check beta=0
        # versus beta>0 behavior, and an empty query user.
        history[0, -1] = 1
        history[-1] = 0
        for alpha, beta, phi in ((0., 0., 10.), (.2, 0., 10.), (.2, .4, 1.5)):
            with self.subTest(alpha=alpha, beta=beta, phi=phi):
                reference = ChebyCFReference(K=8, phi=phi, eta=3, alpha=alpha, beta=beta, seed=2024).fit(graph)
                original = self.author_model.ChebyCF(K=8, phi=phi, eta=3, alpha=alpha, beta=beta)
                # The official source calls svds without an explicit state;
                # seed its global RNG independently rather than injecting our factors.
                state = np.random.get_state()
                try:
                    np.random.seed(2024)
                    original.fit(graph)
                finally:
                    np.random.set_state(state)
                with torch.no_grad():
                    expected = original.forward(torch.from_numpy(history)).numpy()
                actual = reference.predict_batch(sp.csr_matrix(history))
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
                if alpha > 0:
                    author_v = original.ideal.ideal_pass.numpy()
                    np.testing.assert_allclose(reference.vt.T @ reference.vt, author_v @ author_v.T,
                                               atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
