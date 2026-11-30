"""Experimental same-support structural controls and spectral deflation.

This candidate is separate from the historical CM score. It uses fixed unit
damping and no resolvent. All projections are in coordinates BEFORE output
degree weighting; output-weighted residuals are not Euclidean-orthogonal.
"""
from __future__ import annotations

import inspect
import time

import numpy as np
import scipy.sparse as sp

from models.mathematical_modules import lib
from models.proposed_model import CMGegenCF


def _csr(value):
    matrix = sp.csr_matrix(value, dtype=np.float32).copy()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    matrix.indices = np.ascontiguousarray(matrix.indices, dtype=np.int32)
    matrix.indptr = np.ascontiguousarray(matrix.indptr, dtype=np.int32)
    matrix.data = np.ascontiguousarray(matrix.data, dtype=np.float32)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("Interactions must be finite and nonnegative")
    return matrix


def positive_top_m(values, m_keep):
    """Positive top-M, ties resolved by smaller item ID, in ascending ID order.

    This is the existing native cavity kernel's support policy: ascending scan,
    strictly greater replacement, and larger item IDs first at the heap root.
    """
    if int(m_keep) != m_keep or m_keep < 1:
        raise ValueError("m_keep must be a positive integer")
    values = np.asarray(values)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Support selection needs a finite vector")
    positive = np.flatnonzero(values > 0)
    if len(positive) <= m_keep:
        return positive
    cutoff = np.partition(values[positive], len(positive) - m_keep)[-m_keep]
    greater = positive[values[positive] > cutoff]
    equal = positive[values[positive] == cutoff][:m_keep - len(greater)]
    return np.sort(np.concatenate((greater, equal)))


class StructuralCorrection:
    """A fixed-damping local/spectral candidate with matched structural controls.

    ``nb`` is native Top-M non-backtracking four-edge propagation. ``ordinary``
    is (P-D) TopM(c), with c=(P-D)x and exactly the same selected middle items.
    Their difference, ``echo``, isolates middle-user returns in exact arithmetic.
    Using this difference as a scoring penalty is only an exploratory hypothesis;
    it is not an exact cancellation of noise in the first-hop score.
    """
    MODES = ("nb", "ordinary", "echo")
    SHARED_PARAMETERS = ("alpha", "power", "eta_in", "eta_out", "svd_rank",
                         "c_morozov", "gegenbauer_alpha", "tau_gegen")

    def __init__(self, config, mode="nb", deflate=True, beta=None, spectral_weight=None):
        defaults = {key: value.default for key, value in inspect.signature(CMGegenCF).parameters.items()}
        supplied = dict(config)
        supplied.pop("batch_size", None)
        if set(supplied) - set(defaults):
            raise ValueError("Unknown model fields: " + str(sorted(set(supplied) - set(defaults))))
        self.config = {**defaults, **supplied}
        self.config.update(gamma_res=0.0, sure_clip_min=1.0, sure_clip_max=1.0)
        if mode not in self.MODES:
            raise ValueError("Unknown structural mode: " + str(mode))
        self.mode, self.deflate = mode, bool(deflate)
        self.beta = float(self.config["w2_loc"] if beta is None else beta)
        self.spectral_weight = float(self.config["w2_spec"] if spectral_weight is None else spectral_weight)
        self._check_weights(self.beta, self.spectral_weight)
        if int(self.config["m_keep"]) != self.config["m_keep"] or self.config["m_keep"] < 1:
            raise ValueError("m_keep must be a positive integer")
        self.model = None

    @staticmethod
    def _check_weights(beta, alpha):
        if not np.isfinite([beta, alpha]).all() or beta < 0 or alpha < 0:
            raise ValueError("Correction weights must be finite and nonnegative")

    @property
    def op_data(self):
        return None if self.model is None else self.model.op_data

    def _verify_shared(self, matrix, model):
        if model.op_data is None:
            raise ValueError("The shared model must already be fitted")
        for name in self.SHARED_PARAMETERS:
            if getattr(model, name) != self.config[name]:
                raise ValueError("Shared-model parameter differs: " + name)
        a = model.op_data["R_bar"]
        # Check the actual normalized fitting matrix, not merely its shape.
        ud = np.asarray(matrix.sum(axis=1)).ravel()
        idg = np.asarray(matrix.sum(axis=0)).ravel()
        ud, idg = np.where(ud == 0, 1e-12, ud), np.where(idg == 0, 1e-12, idg)
        expected = (sp.diags(ud ** -self.config["alpha"]) @ matrix @
                    sp.diags(idg ** (self.config["alpha"] - 1))).astype(np.float32).tocsr()
        expected.sort_indices()
        if self.config["power"] != 1:
            expected.data = expected.data ** self.config["power"]
        if (a.shape != expected.shape or not np.array_equal(a.indptr, expected.indptr)
                or not np.array_equal(a.indices, expected.indices)
                or not np.allclose(a.data, expected.data, rtol=1e-6, atol=0)):
            raise ValueError("Shared model was fitted on a different graph")

    def fit(self, csr, shared_model=None):
        start = time.perf_counter()
        matrix = _csr(csr)
        if min(matrix.shape) < 4 or matrix.nnz == 0:
            raise ValueError("Use a nonempty graph with at least four users and items")
        if shared_model is None:
            model = CMGegenCF(**self.config).fit(matrix)
        else:
            self._verify_shared(matrix, shared_model)
            model = shared_model
        self.model = model
        self._shape, self._nnz = tuple(matrix.shape), int(matrix.nnz)
        self._m_keep = min(int(self.config["m_keep"]), matrix.shape[1])
        self._shared = shared_model is not None
        # svds returns approximately orthonormal FP32 vectors. QR defines a true
        # numerical projector onto their span rather than assuming V.T @ V == I.
        self._projector_q, _ = np.linalg.qr(self.op_data["vt_svd"].T.astype(np.float64), mode="reduced")
        self.fit_seconds = time.perf_counter() - start
        return self

    def components(self, csr):
        """Return reusable unweighted bases; combine() applies output gauge once.

        ``support`` contains the UNNORMALIZED first cavity values selected by
        Top-M. All dense score bases are normalized. ``*_perp`` is orthogonal to
        span(V) before output gauge, to numerical precision. Native FP32 errors
        can produce tiny negative echo values; they are preserved, not clipped.
        """
        if self.model is None:
            raise RuntimeError("Call fit before constructing components")
        h = _csr(csr)
        if h.shape[1] != self._shape[1]:
            raise ValueError("History item space differs from fitting graph")
        op = self.op_data
        a, at = op["R_bar"], op["R_bar_T"]
        count, ni = h.shape
        raw_first, raw_second, cavity, nb_native = [np.zeros((count, ni), dtype=np.float32) for _ in range(4)]
        if count:
            lib.fast_cavity_1hop_and_2hop(count, a.shape[0], ni, self._m_keep,
                h.indptr, h.indices, h.data, self.model.w_in,
                at.indptr, at.indices, at.data, a.indptr, a.indices, a.data,
                op["d_I2"], op["d_U2"], raw_first, raw_second, cavity, nb_native)
        del raw_first, raw_second
        indices, data, indptr = [], [], [0]
        for row in cavity:
            selected = positive_top_m(row, self._m_keep)
            indices.extend(selected.tolist())
            data.extend(row[selected].tolist())
            indptr.append(len(indices))
        support = sp.csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                                 np.asarray(indptr, dtype=np.int32)), shape=h.shape)
        # Both controls use support selected from c, not TopM(Px) for one arm.
        user_messages = support @ at
        ordinary = (user_messages @ a - support.multiply(op["d_I2"])).toarray().astype(np.float64)
        s = float(op["s_morozov"])
        base = cavity.astype(np.float64) / s
        nb = nb_native.astype(np.float64) / (s * s)
        ordinary /= s * s
        echo = ordinary - nb
        vt = op["vt_svd"].astype(np.float64)
        spectral = ((base @ vt.T) * self.model.lam_norm.astype(np.float64)) @ vt
        q = self._projector_q
        nb_perp = nb - (nb @ q) @ q.T
        ordinary_perp = ordinary - (ordinary @ q) @ q.T
        return {"base": base, "nb": nb, "ordinary": ordinary, "echo": echo,
                "spectral": spectral, "nb_perp": nb_perp, "ordinary_perp": ordinary_perp,
                "echo_perp": ordinary_perp - nb_perp, "support": support,
                "w_out": self.model.w_out.copy()}

    @staticmethod
    def combine(parts, mode="nb", deflate=True, beta=1.0, alpha=1.0):
        """Score D_out [base - beta*local - alpha*spectral], with no other branch."""
        if mode not in StructuralCorrection.MODES:
            raise ValueError("Unknown structural mode: " + str(mode))
        StructuralCorrection._check_weights(beta, alpha)
        local = parts[mode + "_perp" if deflate else mode]
        scores = (parts["base"] - beta * local - alpha * parts["spectral"]) * parts["w_out"]
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite structural candidate scores")
        return np.ascontiguousarray(scores, dtype=np.float32)

    def predict_batch(self, csr):
        return self.combine(self.components(csr), self.mode, self.deflate, self.beta, self.spectral_weight)

    def metadata(self):
        if self.model is None:
            raise RuntimeError("Call fit before metadata")
        return {"model": "experimental_structural_correction", "mode": self.mode,
                "deflate": self.deflate, "beta": self.beta, "spectral_weight": self.spectral_weight,
                "fit_shape": list(self._shape), "fit_nnz": self._nnz,
                "m_keep_actual": self._m_keep, "rank_actual": self._projector_q.shape[1],
                "shared_factors": self._shared, "adaptive_damping": False, "resolvent_score": False,
                "support_policy": "Positive top-M first cavity values; smaller item ID breaks ties",
                "ordinary_control": "(P-D) TopM((P-D)x); exactly matched middle-item support",
                "deflation": "QR projector onto span(V) before output degree weighting",
                "orthogonality_scope": "Pre-output-gauge Euclidean coordinates; output-weighted coordinates use D_out^-2 inner product",
                "spectral_branch": "Original V and Gegenbauer gains applied to normalized first cavity signal",
                "echo_scope": "Same-support ordinary minus NB4; scoring penalty is exploratory, not proven noise cancellation",
                "config": self.config}
