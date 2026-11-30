"""Device execution of the already-fitted ChebyCF author-formula reference.

Only the numerical backend changes: SciPy's fitted sparse operator, degree
weights and singular factors are copied to torch FP32. No factorization,
parameter fitting or dense item Gram is performed here. CPU and CUDA execution
are explicit, with no automatic fallback. Small CPU/CUDA oracles compare this
backend against models.chebycf_reference.ChebyCFReference.
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np
import torch

from models.chebycf_reference import ChebyCFReference, _csr, author_coefficients


def _sparse_copy(matrix, device):
    """Copy CSR storage, retaining a sparse user-item operator on the device."""
    matrix = matrix.tocsr()
    return torch.sparse_csr_tensor(
        torch.tensor(matrix.indptr, dtype=torch.int64, device=device),
        torch.tensor(matrix.indices, dtype=torch.int64, device=device),
        torch.tensor(matrix.data, dtype=torch.float32, device=device),
        size=matrix.shape, dtype=torch.float32, device=device,
    )


class ChebyCFDeviceReference:
    """Run a fitted ChebyCFReference on a specified CPU or CUDA device.

    Fit the CPU reference with alpha > 0 to retain its ideal-filter factors
    when comparing both zero and nonzero ideal weights. Only phi and alpha
    may change through set_parameters; graph, K, beta, rank and factors remain
    those of the supplied fitted reference. Query batches should stay bounded
    (for example, 32 users) because full-catalog outputs are dense.
    """

    @torch.inference_mode()
    def __init__(self, fitted_reference, device="cuda"):
        if (not isinstance(fitted_reference, ChebyCFReference)
                or fitted_reference.norm_inter is None or fitted_reference.vt is None):
            raise RuntimeError("A fitted ChebyCFReference is required")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("ChebyCF device must be CPU or CUDA; no automatic fallback")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no automatic fallback")

        ref = fitted_reference
        self.K, self.eta, self.beta, self.seed = ref.K, ref.eta, ref.beta, ref.seed
        self.shape = tuple(ref.shape)
        if (ref.norm_inter.shape != self.shape
                or ref.pre_norm.shape != (self.shape[1],)
                or ref.post_norm.shape != (self.shape[1],)
                or ref.vt.ndim != 2 or ref.vt.shape[1] != self.shape[1]):
            raise ValueError("Inconsistent fitted ChebyCF operator or factor dimensions")
        values = (ref.norm_inter.data, ref.pre_norm, ref.post_norm, ref.vt)
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError("Fitted ChebyCF arrays must be finite")
        self.norm_inter = _sparse_copy(ref.norm_inter, self.device)
        self.norm_inter_t = _sparse_copy(ref.norm_inter.T, self.device)
        self.pre_norm = torch.tensor(ref.pre_norm, dtype=torch.float32, device=self.device)
        self.post_norm = torch.tensor(ref.post_norm, dtype=torch.float32, device=self.device)
        self.vt = torch.tensor(ref.vt, dtype=torch.float32, device=self.device)
        self.ideal_rank = int(self.vt.shape[0])
        self.graph_sha256 = ref.graph_sha256
        self._reference_metadata = copy.deepcopy(ref.metadata())
        self._factor_sha256 = {
            name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for name, value in (('pre_norm', ref.pre_norm), ('post_norm', ref.post_norm),
                                ('vt', ref.vt))
        }
        self.set_parameters(ref.phi, ref.alpha)

    def set_parameters(self, phi, alpha):
        """Select scoring coefficients without changing any fitted quantities."""
        phi, alpha = float(phi), float(alpha)
        coefficients = author_coefficients(self.K, phi)
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if alpha > 0 and self.eta > 0 and self.ideal_rank == 0:
            raise ValueError("Ideal factors were not fitted; initialize the CPU reference with alpha > 0")
        self.phi, self.alpha = phi, alpha
        self.coefficients = coefficients.copy()
        return self

    def _shifted_laplacian(self, values):
        # Columns are query signals. The exact operator is I - 2*A.T*A.
        intermediate = torch.sparse.mm(self.norm_inter, values)
        return values - 2 * torch.sparse.mm(self.norm_inter_t, intermediate)

    @torch.inference_mode()
    def predict_components(self, history, phis):
        """Return degree-weighted polynomial/ideal terms as CPU FP32 arrays.

        One Chebyshev recurrence supplies every requested phi. Its coefficients
        preserve the pinned author's rounded targets and interpolation nodes.
        The ideal output excludes alpha, as in the existing CPU reference.
        """
        phis = tuple(dict.fromkeys(float(value) for value in phis))
        if not phis:
            raise ValueError("At least one phi is required")
        coefficients = {phi: author_coefficients(self.K, phi) for phi in phis}
        history = _csr(history)
        if history.shape[1] != self.shape[1]:
            raise ValueError("History item dimension differs from fitting graph")
        if history.shape[0] == 0:
            return {"polynomial": {phi: np.empty(history.shape, dtype=np.float32) for phi in phis},
                    "ideal": np.empty(history.shape, dtype=np.float32)}
        dense = torch.tensor(history.toarray(), dtype=torch.float32, device=self.device)
        initial = (dense * self.pre_norm).T.contiguous()
        previous = initial
        current = self._shifted_laplacian(initial)
        outputs = {
            phi: float(coeffs[0]) * previous + float(coeffs[1]) * current
            for phi, coeffs in coefficients.items()
        }
        for k in range(2, self.K + 1):
            following = 2 * self._shifted_laplacian(current) - previous
            for phi in phis:
                outputs[phi] += float(coefficients[phi][k]) * following
            previous, current = current, following
        ideal = np.zeros(history.shape, dtype=np.float32)
        if self.ideal_rank:
            result = ((initial.T @ self.vt.T) @ self.vt) * self.post_norm
            ideal = np.array(result.cpu().numpy(), dtype=np.float32, copy=True, order="C")
        polynomial = {
            phi: np.array((value.T * self.post_norm).cpu().numpy(),
                          dtype=np.float32, copy=True, order="C")
            for phi, value in outputs.items()
        }
        if not np.isfinite(ideal).all() or not all(np.isfinite(value).all() for value in polynomial.values()):
            raise FloatingPointError("ChebyCF device backend produced nonfinite scores")
        return {"polynomial": polynomial, "ideal": ideal}

    def components(self, history, phis):
        return self.predict_components(history, phis)

    def predict_batch(self, history):
        components = self.predict_components(history, [self.phi])
        scores = components["polynomial"][self.phi]
        if self.ideal_rank:
            scores += self.alpha * components["ideal"]
        return np.ascontiguousarray(scores, dtype=np.float32)

    def metadata(self):
        return {
            **copy.deepcopy(self._reference_metadata),
            "model": "ChebyCF author-formula reference with torch sparse execution",
            "backend": "torch sparse CSR SpMM and dense FP32 spectral reconstruction",
            "device": str(self.device), "dtype": "float32", "torch_version": str(torch.__version__),
            "K": self.K, "phi": self.phi, "alpha": self.alpha,
            "actual_ideal_rank": self.ideal_rank,
            "copied_factor_sha256": dict(self._factor_sha256),
            "copied_from_fitted_cpu_reference": True,
            "factorization_performed_by_adapter": False,
            "automatic_device_fallback": False,
            "no_dense_item_gram": True,
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "scope": "Same pinned author formula and copied fitted factors; numerical backend change, not a new algorithm or pristine official execution",
        }
