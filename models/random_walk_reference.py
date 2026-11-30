"""Unpruned P3-alpha / RP3-beta actions on binary implicit-feedback graphs.

P3-alpha raises every one-step transition probability to alpha before taking
three steps.  The original RP3-beta instead fixes alpha=1 and divides the
destination score by its fitting degree to beta.  This class permits their
joint parametrization, but the experiment runner must name and constrain the
two original families separately.  No top-k similarity pruning or additional
similarity normalization is performed.

References:
  Cooper et al., WWW Companion 2014, doi:10.1145/2567948.2579244.
  Paudel et al., ACM TiiS 7(1), 2017, doi:10.1145/2955101, Eq. (2).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import scipy.sparse as sp


def _binary_csr(matrix, name):
    if not sp.issparse(matrix) or matrix.ndim != 2:
        raise TypeError(f"{name} must be a two-dimensional sparse matrix")
    if np.iscomplexobj(matrix.data) or not np.isfinite(matrix.data).all():
        raise ValueError(f"{name} must contain finite real binary interactions")
    value = sp.csr_matrix(matrix, dtype=np.float64, copy=True)
    value.sum_duplicates()
    value.eliminate_zeros()
    value.sort_indices()
    if not np.all(value.data == 1):
        raise ValueError(f"{name} must contain binary interactions")
    return value


def _inverse_power(degree, exponent):
    """Isolated vertices have zero outgoing transitions, including at power 0."""
    result = np.zeros_like(degree, dtype=np.float64)
    active = degree > 0
    result[active] = np.power(degree[active], -exponent)
    return result


def _fingerprint(graph):
    digest = hashlib.sha256(str(graph.shape).encode("ascii"))
    for value in (graph.indptr, graph.indices, graph.data):
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


class RandomWalkReference:
    """Exact-formula sparse action with dense buffers bounded by query batch.

    For a binary history H, the score is
      D_H^-alpha H D_I^-alpha R.T D_U^-alpha R D_I^-beta.
    Fitting degrees D_U and D_I never include fold-in query users.  D_H is the
    query's own observed-history degree.  With a fitting row as query and beta
    zero this is exactly its row of the cubed, elementwise-powered bipartite
    transition matrix.  For a new user the initial transitions are induced by
    its history, and the subsequent transitions use only the fitted graph.

    Storage excludes any item-item matrix.  predict_batch allocates dense
    item-by-batch and user-by-batch workspaces; callers must pass bounded
    batches, as the returned full-catalog scores themselves have that shape.
    """

    def __init__(self, alpha=1.0, beta=0.0):
        self.alpha, self.beta = float(alpha), float(beta)
        if (not np.isfinite(self.alpha) or not np.isfinite(self.beta)
                or self.alpha < 0 or self.beta < 0):
            raise ValueError("alpha and beta must be finite and nonnegative")
        self.graph = None

    def fit(self, graph):
        start = time.perf_counter()
        graph = _binary_csr(graph, "fitting graph")
        if min(graph.shape) < 1:
            raise ValueError("Fitting graph must have nonempty user and item dimensions")
        self.graph = graph
        self.shape = graph.shape
        self.graph_sha256 = _fingerprint(graph)
        self.user_degree = np.asarray(graph.sum(axis=1)).ravel()
        self.item_degree = np.asarray(graph.sum(axis=0)).ravel()
        self.user_weight = _inverse_power(self.user_degree, self.alpha)
        self.item_weight = _inverse_power(self.item_degree, self.alpha)
        self.destination_weight = _inverse_power(self.item_degree, self.beta)
        self.fit_seconds = time.perf_counter() - start
        return self

    def predict_batch(self, history):
        if self.graph is None:
            raise RuntimeError("Call fit before prediction")
        history = _binary_csr(history, "history")
        if history.shape[1] != self.shape[1]:
            raise ValueError("History item dimension differs from fitting graph")
        if history.shape[0] == 0:
            return np.empty((0, self.shape[1]), dtype=np.float64)
        degree = np.asarray(history.sum(axis=1)).ravel()
        query = history.toarray()
        query *= _inverse_power(degree, self.alpha)[:, None]
        query *= self.item_weight[None, :]
        # Two sparse-dense passes, never a dense/sparse item-item Gram product.
        intermediate = self.graph @ query.T
        del query
        intermediate *= self.user_weight[:, None]
        scores = self.graph.T @ intermediate
        del intermediate
        scores *= self.destination_weight[:, None]
        result = np.ascontiguousarray(scores.T, dtype=np.float64)
        if not np.isfinite(result).all():
            raise FloatingPointError("Random-walk scores are nonfinite")
        return result

    def metadata(self):
        return {
            "model": "Unpruned exact-formula random-walk reference",
            "alpha": self.alpha,
            "beta": self.beta,
            "P3alpha_definition": "elementwise-powered one-step transitions, followed by three-step action; beta=0",
            "original_RP3beta_definition": "P3 scores divided by destination fitting degree**beta; alpha=1",
            "query_normalization": "query history degree**(-alpha), including fold-in queries",
            "fold_in": "fixed fitting item/user degrees; query introduces only initial outgoing transitions",
            "dtype": "float64",
            "similarity_pruning": None,
            "extra_similarity_normalization": False,
            "no_item_gram_matrix": True,
            "working_memory": "sparse fitting graph plus dense item-by-batch and user-by-batch buffers",
            "graph_sha256": getattr(self, "graph_sha256", None),
            "shape": list(self.shape) if self.graph is not None else None,
            "fit_seconds": getattr(self, "fit_seconds", None),
            "references": ["https://doi.org/10.1145/2567948.2579244",
                           "https://doi.org/10.1145/2955101"],
        }
