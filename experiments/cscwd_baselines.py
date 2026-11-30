"""Pinned official Mem-GF candidates and a sparse first-order reference.

The official recurrence is reused across orders, including the pinned source's
tridiagonal construction. It is not replaced by an exact polynomial. Inputs
are supplied fitting/query matrices; no benchmark data loaders are called.
"""
from __future__ import annotations

import hashlib
import numbers
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from scripts.verify_memgf_reference import load_official, official_shared, normalize, torch_sparse


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'results/verification_20261123/sources'
OFFICIAL_COMMIT = 'ef70fc4826543f84d6ca5ba2a8e8c5f0becd626e'
OFFICIAL_SHA256 = {
    'official_utils.py': '983aadbb06702d5b44d3026115fe6c6ae7b4b8632be77ac73fd873ac1002cb72',
    'official_models.py': '8e8c2826d3204d7272fd6d9636e67c98ee281b865c6226d436f6004658a8ded9',
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _matrix(value, name):
    if np.iscomplexobj(value.data if sp.issparse(value) else value):
        raise ValueError(name + ' must be a finite nonnegative real matrix')
    matrix = sp.csr_matrix(value, dtype=np.float32, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError(name + ' must be a finite nonnegative real matrix')
    return matrix


class MemGFGrid:
    """Nine externally selected official candidates by default, always on CPU."""

    def __init__(self, alpha=.5, powers=(.9, 1., 1.1), orders=(1, 2, 5)):
        if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, numbers.Real)
                or not np.isfinite(alpha) or not 0 <= alpha <= 1):
            raise ValueError('alpha must be finite and between zero and one')
        powers, orders = tuple(powers), tuple(orders)
        if (not powers or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, numbers.Real)
                or not np.isfinite(p) or p <= 0 for p in powers)
                or len(set(powers)) != len(powers)):
            raise ValueError('powers must be distinct positive finite scalars')
        if (not orders or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
                or n not in (1, 2, 5) for n in orders) or len(set(orders)) != len(orders)):
            raise ValueError('orders must be distinct members of (1, 2, 5)')
        self.alpha = float(alpha)
        self.powers = tuple(float(p) for p in powers)
        self.orders = tuple(int(n) for n in orders)
        self.device = torch.device('cpu')
        self._utils = None
        self._operators = {}

    @torch.inference_mode()
    def fit(self, fit):
        # Fail before importing anything if a supposedly pinned source changed.
        for name, expected in OFFICIAL_SHA256.items():
            if _sha256(SOURCE_DIR / name) != expected:
                raise ValueError('Pinned official Mem-GF source hash mismatch: ' + name)
        matrix = _matrix(fit, 'fit')
        if min(matrix.shape) < 1 or matrix.nnz == 0:
            raise ValueError('fit must be a nonempty fitting graph')
        torch.set_num_threads(1)
        self._utils, _ = load_official(SOURCE_DIR)
        normalized, _ = normalize(matrix, self.alpha)
        base = torch_sparse(normalized, self.device)
        # The power operation matches official Mem_GF.__init__, including FP32
        # torch arithmetic. Power .9 is also retained for the fixed reference.
        self._operators = {p: (base ** p).coalesce() for p in dict.fromkeys((*self.powers, .9))}
        if any(not bool(torch.isfinite(op.values()).all()) for op in self._operators.values()):
            raise FloatingPointError('Nonfinite normalized Mem-GF operator')
        self.fit_shape, self.fit_nnz = matrix.shape, int(matrix.nnz)
        self._source_hashes = dict(OFFICIAL_SHA256)
        self._helper_sha256 = _sha256(ROOT / 'scripts/verify_memgf_reference.py')
        return self

    def _history(self, history):
        if self._utils is None:
            raise RuntimeError('Call fit before scoring')
        matrix = _matrix(history, 'history')
        if matrix.shape[1] != self.fit_shape[1]:
            raise ValueError('Query item dimension differs from fitting graph')
        if np.any(np.diff(matrix.indptr) == 0):
            raise ValueError('Empty history rows are not supported by the raw official recurrence')
        torch.set_num_threads(1)
        return matrix, torch.as_tensor(matrix.toarray(), device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def score_batch(self, history):
        """Return {(power, order): FP32 scores}; one recurrence per power.

        A zero-row batch returns empty arrays. Any actual empty-history row
        raises explicitly instead of silently repairing the official algorithm.
        Raw histories, not normalized query signals, initialize Lanczos.
        """
        matrix, x = self._history(history)
        if matrix.shape[0] == 0:
            return {(p, n): np.empty(matrix.shape, dtype=np.float32)
                    for p in self.powers for n in self.orders}
        result = {}
        for power in self.powers:
            shared = official_shared(self._utils, self._operators[power], x, self.orders)
            for order in self.orders:
                scores = np.ascontiguousarray(shared[order].cpu().numpy(), dtype=np.float32)
                if scores.shape != matrix.shape or not np.isfinite(scores).all():
                    raise FloatingPointError('Invalid official Mem-GF score')
                result[power, order] = scores
        return result

    @torch.inference_mode()
    def onehop_batch(self, history):
        """Fixed power-.9 first-order reference h A.T A, via sparse factors.

        This separately labelled reference is not a replacement for the raw
        official order-1 recurrence and is not a full LGCN/TurboCF reproduction.
        """
        matrix, x = self._history(history)
        if matrix.shape[0] == 0:
            return np.empty(matrix.shape, dtype=np.float32)
        a = self._operators[.9]
        scores = torch.sparse.mm(a.transpose(0, 1), torch.sparse.mm(a, x.T)).T
        result = np.ascontiguousarray(scores.cpu().numpy(), dtype=np.float32)
        if result.shape != matrix.shape or not np.isfinite(result).all():
            raise FloatingPointError('Invalid first-order reference score')
        return result

    def metadata(self):
        if self._utils is None:
            raise RuntimeError('Call fit before requesting metadata')
        return {
            'baseline': 'Mem-GF pinned official recurrence shared across orders',
            'official_commit': OFFICIAL_COMMIT,
            'official_commit_url': 'https://github.com/jindeok/Mem-GF/commit/' + OFFICIAL_COMMIT,
            'official_source_sha256': self._source_hashes,
            'shared_helper_path': 'scripts/verify_memgf_reference.py',
            'shared_helper_sha256': self._helper_sha256,
            'alpha': self.alpha, 'powers': list(self.powers), 'orders': list(self.orders),
            'candidate_count': len(self.powers) * len(self.orders),
            'coefficients': {str(n): self._utils.get_polynomial_coeffs(n) for n in self.orders},
            'device': 'cpu', 'torch_threads': 1, 'dtype': 'float32',
            'torch_version': torch.__version__, 'inference_mode': True,
            'fit_shape': list(self.fit_shape), 'fit_nnz': self.fit_nnz,
            'query_initialization': 'Raw supplied query histories; official row norm normalization',
            'empty_history_policy': 'Reject empty rows; return empty arrays for zero-row batch',
            'exact_polynomial_substitution': False,
            'first_order_reference': 'first_order_power0.9_reference: h A.T A via sparse factors',
            'selection': 'External validation protocol; no automatic candidate selection',
        }
