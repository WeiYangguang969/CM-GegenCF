"""Sparse formula-equivalent ChebyCF reference, with pinned-author oracle tests.

Source: chanwoo0806/ChebyCF, commit 6961667fa45132dfe396df8be45fa49021037a03.
This is a SciPy implementation of the author's scoring formula, not execution of
their entire training/evaluation program. In particular, the author's rounded
plateau samples and interpolation-node convention are preserved. No dense item
Gram matrix or all-user prediction matrix is formed.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

AUTHOR_COMMIT = "6961667fa45132dfe396df8be45fa49021037a03"
AUTHOR_URL = "https://github.com/chanwoo0806/ChebyCF"
AUTHOR_CONFIGS = {
    "amazon-book": dict(K=8, phi=10., eta=512, alpha=.2, beta=0., seed=2024),
    "gowalla": dict(K=8, phi=1.5, eta=512, alpha=.2, beta=.4, seed=2024),
    "lastfm": dict(K=8, phi=15., eta=256, alpha=.1, beta=.2, seed=2024),
}


def _csr(matrix):
    value = sp.csr_matrix(matrix, dtype=np.float32).copy()
    value.sum_duplicates()
    value.sort_indices()
    value.eliminate_zeros()
    if not np.isfinite(value.data).all() or (value.data != 1).any():
        raise ValueError("ChebyCF requires finite binary implicit feedback")
    return value


def _fingerprint(matrix):
    digest = hashlib.sha256(str(matrix.shape).encode())
    for value in (matrix.indptr, matrix.indices, matrix.data):
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def author_coefficients(order, flatness):
    """Reproduce src/module.py ChebyFilter.fit, including its rounded target.

    Target samples use rounded cosine endpoint nodes, whereas interpolation
    coefficients use the author's separate root nodes. We deliberately do not
    replace this with a different idealized interpolation rule from the paper.
    """
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("K must be a positive integer")
    if not np.isfinite(flatness) or flatness <= 0:
        raise ValueError("phi must be finite and positive")
    x = np.arange(order + 1, dtype=np.float32)
    x = np.round(np.cos((order - x) / order * np.float32(math.pi)), 3)
    target = np.where(x < 0, np.power(-x.clip(max=0), flatness) * .5 + .5,
                      np.power(x.clip(min=0), flatness) * -.5 + .5)
    target = np.round(target.astype(np.float32), 3)
    indices = np.arange(1, order + 2, dtype=np.float32)
    nodes = np.cos(((order + 1) + .5 - indices) / (order + 1) * np.float32(math.pi))
    bases = [target, nodes * target]
    for _ in range(2, order + 1):
        bases.append(nodes * bases[-1] * 2 - bases[-2])
    coefficients = np.stack(bases).sum(axis=1) * (2 / (order + 1))
    coefficients[0] /= 2
    return np.ascontiguousarray(coefficients, dtype=np.float32)


class ChebyCFReference:
    """ChebyCF(K, phi, eta, alpha, beta) with an explicit deterministic SVD seed.

    ``fit(graph, reuse=another_fitted_reference)`` can reuse a factorization from
    the *same graph and seed* when its retained rank is at least ``eta``. This
    supports bounded hyperparameter studies without refitting an identical SVD.
    Reuse is recorded and must not be reported as independent fitting time.
    """
    def __init__(self, K=8, phi=10., eta=512, alpha=.2, beta=0., seed=2024):
        if not isinstance(eta, (int, np.integer)) or eta < 0:
            raise ValueError("eta must be a nonnegative integer; no automatic rank reduction")
        if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(beta) or beta < 0:
            raise ValueError("alpha and beta must be finite and nonnegative")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.K, self.phi, self.eta = int(K), float(phi), int(eta)
        self.alpha, self.beta, self.seed = float(alpha), float(beta), int(seed)
        self.coefficients = author_coefficients(K, phi)
        self.norm_inter = None
        self.vt = None

    def fit(self, graph, *, reuse=None):
        begin = time.perf_counter()
        graph = _csr(graph)
        if not graph.nnz or min(graph.shape) < 2:
            raise ValueError("ChebyCF fitting graph must be nonempty with at least two users/items")
        active_rank = self.eta if self.alpha > 0 else 0
        if active_rank >= min(graph.shape):
            raise ValueError("Requested eta must be smaller than both fitting dimensions")
        self.graph_sha256 = _fingerprint(graph)
        self.shape = graph.shape
        self.item_degree = np.asarray(graph.sum(axis=0)).ravel().astype(np.float32)
        user_degree = np.asarray(graph.sum(axis=1)).ravel().astype(np.float32)
        if reuse is not None:
            if (reuse.norm_inter is None or reuse.graph_sha256 != self.graph_sha256
                    or reuse.seed != self.seed or len(reuse.vt) < active_rank):
                raise ValueError("Factor reuse requires the identical graph, seed and sufficient fitted rank")
            self.norm_inter = reuse.norm_inter
            self.vt = reuse.vt[:active_rank]
            self.singular_values = reuse.singular_values[:active_rank]
            self.factorization_reused = True
        else:
            du = np.power(np.maximum(user_degree, 1), -.5)
            di = np.power(np.maximum(self.item_degree, 1), -.5)
            du[user_degree == 0] = 0
            di[self.item_degree == 0] = 0
            self.norm_inter = (sp.diags(du) @ graph @ sp.diags(di)).tocsr().astype(np.float32)
            if active_rank:
                _, singular, vt = svds(self.norm_inter, k=active_rank, which="LM",
                                       random_state=self.seed)
                order = np.argsort(-singular)
                self.vt = np.ascontiguousarray(vt[order], dtype=np.float32)
                self.singular_values = np.ascontiguousarray(singular[order], dtype=np.float32)
            else:
                self.vt = np.empty((0, graph.shape[1]), dtype=np.float32)
                self.singular_values = np.empty(0, dtype=np.float32)
            self.factorization_reused = False
        self.pre_norm = np.ones(graph.shape[1], dtype=np.float32)
        self.post_norm = np.ones(graph.shape[1], dtype=np.float32)
        if self.beta > 0:
            self.pre_norm = np.power(np.maximum(self.item_degree, 1), -self.beta)
            self.post_norm = np.power(np.maximum(self.item_degree, 1), self.beta)
            self.pre_norm[self.item_degree == 0] = 0
            self.post_norm[self.item_degree == 0] = 0
        self.fit_seconds = time.perf_counter() - begin
        return self

    def _shifted_laplacian(self, values):
        # Columns are query signals. This exactly factors I - 2*A.T*A.
        return values - 2 * (self.norm_inter.T @ (self.norm_inter @ values))

    def predict_batch(self, history):
        components = self.predict_components(history, [self.phi])
        scores = components["polynomial"][self.phi]
        if len(self.vt):
            scores += self.alpha * components["ideal"]
        return np.ascontiguousarray(scores, dtype=np.float32)

    def predict_components(self, history, phis):
        """Share all sparse passes for multiple phi values at fixed K/eta/beta.

        Return ``{'polynomial': {float_phi: scores}, 'ideal': scores}`` with both
        terms already degree-normalized. A grid score is polynomial[phi] +
        alpha*ideal. The ideal term does not include alpha; fit with alpha>0 to
        retain it. Only bounded query batches, not all users, should be passed.
        """
        if self.norm_inter is None:
            raise RuntimeError("Call fit before prediction")
        phis = tuple(dict.fromkeys(float(value) for value in phis))
        if not phis:
            raise ValueError("At least one phi is required")
        coefficients = {phi: author_coefficients(self.K, phi) for phi in phis}
        history = _csr(history)
        if history.shape[1] != self.shape[1]:
            raise ValueError("History item dimension differs from fitting graph")
        initial = np.ascontiguousarray(history.toarray() * self.pre_norm, dtype=np.float32).T
        previous = initial
        current = self._shifted_laplacian(initial)
        outputs = {phi: coeffs[0] * previous + coeffs[1] * current
                   for phi, coeffs in coefficients.items()}
        for k in range(2, self.K + 1):
            following = 2 * self._shifted_laplacian(current) - previous
            for phi in phis:
                outputs[phi] += coefficients[phi][k] * following
            previous, current = current, following
        ideal = np.zeros(history.shape, dtype=np.float32)
        if len(self.vt):
            ideal = np.ascontiguousarray((initial.T @ self.vt.T) @ self.vt, dtype=np.float32)
            ideal *= self.post_norm
        polynomials = {phi: np.ascontiguousarray(output.T * self.post_norm, dtype=np.float32)
                       for phi, output in outputs.items()}
        if not np.isfinite(ideal).all() or not all(np.isfinite(value).all() for value in polynomials.values()):
            raise FloatingPointError("ChebyCF produced nonfinite scores")
        return {"polynomial": polynomials, "ideal": ideal}

    def components(self, history, phis):
        """Alias for runners sharing one recurrence across the bounded grid."""
        return self.predict_components(history, phis)

    def metadata(self):
        return {"model": "ChebyCF formula-equivalent SciPy reference", "author_repository": AUTHOR_URL,
                "author_commit": AUTHOR_COMMIT, "K": self.K, "phi": self.phi,
                "eta": self.eta, "alpha": self.alpha, "beta": self.beta, "seed": self.seed,
                "interpolation": "Pinned author rounded plateau targets and root-node coefficient convention",
                "decomposition": "SciPy ARPACK svds, explicit random_state; no automatic rank reduction",
                "factorization_reused": getattr(self, "factorization_reused", False),
                "graph_sha256": getattr(self, "graph_sha256", None),
                "no_dense_item_gram": True,
                "scope": "Author-formula reproduction; not independently tuned or official executable output"}
