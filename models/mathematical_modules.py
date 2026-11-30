"""Sparse graph operators and native-kernel bindings for recommendation.

The native library contains both model and reference-evaluation kernels. Shared
fitting constructs empirical spectral scales and fixed training-subset damping
anchors. It does not provide the withdrawn tail-error or optimality guarantees.
"""
import os
import ctypes
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from trainers.optimizer import SpectralFilter
from data.split import perturb_edge_dropout

_LIB_NAME = "libfast_kernels.dll" if os.name == "nt" else "libfast_kernels.so"
_LIB_PATH = os.environ.get("CM_GEGENCF_KERNEL_LIBRARY", os.path.join(os.path.dirname(os.path.abspath(__file__)), _LIB_NAME))
lib = ctypes.CDLL(_LIB_PATH)

lib.csr_mm_dense.argtypes = [
    ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.csr_spmm_gram_transposed.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_cavity_1hop_and_2hop.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_cavity_1hop_2hop_and_lgcn.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_per_user_spectral_projection.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ctypes.c_float,
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_sparse_spectral_projection.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_official_lgcn_gfcf_svdae.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_exact_untruncated_memgf_and_turbocf.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_exact_memgf2_only.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
]
_i32_1d = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_f32_1d = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
_f64_1d = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
_f32_2d = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
lib.fast_sparse_1hop_gram.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _i32_1d, _i32_1d, _f32_1d,
    ctypes.c_void_p,
    _i32_1d, _i32_1d, _f32_1d,
    _i32_1d, _i32_1d, _f32_1d,
    _f32_2d,
]
lib.fast_exact_memgf_single_order.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _i32_1d, _i32_1d, _f32_1d,
    _i32_1d, _i32_1d, _f32_1d,
    _i32_1d, _i32_1d, _f32_1d,
    ctypes.c_int, _f64_1d,
    _f32_2d,
]

lib.eval_batch_top20.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
]
lib.eval_batch_top20_with_tail.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
]
lib.eval_multi_models_top20.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=3, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
]
lib.eval_17models_official_top20.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
]
lib.fast_cm_gegencf_bases_and_sure.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ctypes.c_float, ctypes.c_float,
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
]



lib.fast_woodbury_resolvent_add.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _i32_1d, _i32_1d, _f32_1d,
    _f32_1d,
    _f32_2d,
    _f32_1d,
    _f32_1d,
    _f32_2d,
]



lib.fast_woodbury_sparse_proj.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _i32_1d, _i32_1d, _f32_1d,
    _f32_1d,
    _f32_2d,
    _f32_1d,
    _f32_2d,
]


def apply_woodbury_resolvent_inplace(R_b, w_in, op, scores, w_out=None):
    r_res = int(op.get("r_res", 0))
    if float(op.get("gamma_res", 0.0)) == 0.0 or r_res <= 0:
        return
    B, n_i = scores.shape
    C_batch = np.empty((B, r_res), dtype=np.float32)
    lib.fast_woodbury_sparse_proj(
        B, n_i, r_res,
        R_b.indptr.astype(np.int32), R_b.indices.astype(np.int32), R_b.data.astype(np.float32),
        w_in, op["vt_res"], op["dg_res"], C_batch,
    )
    if "vt_res_wout" not in op:
        if w_out is not None:
            op["vt_res_wout"] = np.ascontiguousarray(op["vt_res"] * w_out[None, :], dtype=np.float32)
        else:
            op["vt_res_wout"] = op["vt_res"]
    scores += C_batch @ op["vt_res_wout"]


def fast_randomized_svd(A: sp.csr_matrix, k: int, n_oversamples: int = 16, n_iter: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    m, n = A.shape
    l = min(k + n_oversamples, min(m, n) - 1)
    k_eff = min(k, l)
    Omega = rng.standard_normal((n, l)).astype(np.float32)
    Y = A @ Omega
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = A.T @ Q
        Q, _ = np.linalg.qr(Z, mode="reduced")
        Y = A @ Q
    Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ A
    G = (B @ B.T).astype(np.float64)
    eigvals, U_g = np.linalg.eigh(G)
    idx = np.argsort(eigvals)[::-1][:k_eff]
    S = np.sqrt(np.maximum(eigvals[idx], 1e-12)).astype(np.float32)
    U_k = U_g[:, idx].astype(np.float32)
    Vt = ((U_k.T @ B) / S[:, None]).astype(np.float32)
    return np.ascontiguousarray(S, dtype=np.float32), np.ascontiguousarray(Vt, dtype=np.float32)


def _baseline_reconstruction_factors(R_fit, left_vectors, singular_values):
    """Build SVD-AE factors only when baseline diagnostics explicitly request them."""
    projected = R_fit.T.dot(left_vectors).T
    return np.ascontiguousarray(
        projected * (1.0 / np.maximum(singular_values[:, None], 1e-12)), dtype=np.float32
    )


def build_normalized_bipartite_operator(
    R_fit: sp.csr_matrix,
    alpha: float = 0.5,
    power: float = 0.9,
    svd_rank: int = 48,
    eta_in: float = 0.45,
    eta_out: float = 0.25,
    m_keep: int = 128,
    c_morozov: float = 0.05,
    gegenbauer_alpha: float = 1.0,
    tau_gegen: float = 0.08,
    include_s1_baselines: bool = False,
    r_res: int = 48,
    mu_res: float = 0.25,
    gamma_res: float = 0.0,
):
    """Fit model factors and anchors, optionally retaining reference-model factors.

    ``include_s1_baselines`` opts into the separate unpowered baseline graph and
    SVD-AE reconstruction factors. Without it, baseline-only dictionary entries
    ``u_svd``, ``u_svd_s1``, ``ut_m_svdae`` and ``ut_m_svdae_s1`` are None.
    """
    u_deg = np.array(R_fit.sum(axis=1)).flatten()
    i_deg = np.array(R_fit.sum(axis=0)).flatten()
    u_deg_s = np.where(u_deg == 0, 1e-12, u_deg)
    i_deg_s = np.where(i_deg == 0, 1e-12, i_deg)

    R_norm1 = (
        sp.diags(np.power(u_deg_s, -alpha))
        .dot(R_fit)
        .dot(sp.diags(np.power(i_deg_s, alpha - 1.0)))
        .astype(np.float32)
        .tocsr()
    )
    R_norm1.sort_indices()
    R_norm1_T = None
    if power == 1.0 or include_s1_baselines:
        R_norm1_T = R_norm1.T.tocsr()
        R_norm1_T.sort_indices()

    if power != 1.0:
        if include_s1_baselines:
            R_bar = R_norm1.copy()
        else:
            R_bar = R_norm1
            R_norm1 = None
            R_norm1_T = None
        R_bar.data = np.power(R_bar.data, power)
        R_bar.sort_indices()
        R_bar_T = R_bar.T.tocsr()
        R_bar_T.sort_indices()
    else:
        R_bar = R_norm1
        R_bar_T = R_norm1_T

    R_bar_sq = R_bar.copy()
    R_bar_sq.data = R_bar_sq.data ** 2
    d_I2 = np.array(R_bar_sq.sum(axis=0)).flatten().astype(np.float32)
    d_U2 = np.array(R_bar_sq.sum(axis=1)).flatten().astype(np.float32)

    k_eff = min(svd_rank, min(R_fit.shape) - 2)
    u_svd, s_svd, vt_svd = svds(R_bar, k=k_eff, random_state=42)
    idx_s = np.argsort(-s_svd)
    u_svd = np.ascontiguousarray(u_svd[:, idx_s], dtype=np.float32) if include_s1_baselines else None
    s_svd = np.ascontiguousarray(s_svd[idx_s], dtype=np.float32)
    vt_svd = np.ascontiguousarray(vt_svd[idx_s, :], dtype=np.float32)
    sigma1_sq = float(s_svd[0] ** 2)

    ut_m_svdae = _baseline_reconstruction_factors(R_fit, u_svd, s_svd) if include_s1_baselines else None

    if include_s1_baselines and power != 1.0:
        u_s1, s_s1, vt_s1 = svds(R_norm1, k=k_eff, random_state=42)
        idx_s1 = np.argsort(-s_s1)
        u_svd_s1 = np.ascontiguousarray(u_s1[:, idx_s1], dtype=np.float32)
        s_svd_s1 = np.ascontiguousarray(s_s1[idx_s1], dtype=np.float32)
        vt_svd_s1 = np.ascontiguousarray(vt_s1[idx_s1, :], dtype=np.float32)
        ut_m_svdae_s1 = _baseline_reconstruction_factors(R_fit, u_svd_s1, s_svd_s1)
    else:
        u_svd_s1 = u_svd
        s_svd_s1 = s_svd
        vt_svd_s1 = vt_svd
        ut_m_svdae_s1 = ut_m_svdae

    opt = SpectralFilter(c_morozov=c_morozov, alpha=gegenbauer_alpha, tau_gegen=tau_gegen)
    delta_morozov, s_morozov, contracted_radius = opt.normalization_parameters(
        sigma1_sq, R_fit.shape[0], R_fit.shape[1], R_fit.nnz
    )
    gegenbauer_gains = opt.eval_gegenbauer_spectral_gains(s_svd, s_morozov)
    gegenbauer_coeffs = opt.compute_gegenbauer_recurrence_coeffs(K=3)

    n_u_fit, n_i = R_bar.shape
    n_cal = min(256, n_u_fit)
    R_cal = perturb_edge_dropout(R_fit[:n_cal].astype(np.float32).tocsr(), 0.20, seed=42)
    R_cal.sort_indices()
    cal_deg = np.ascontiguousarray(np.array(R_cal.sum(axis=1)).flatten(), dtype=np.float32)
    mean_log_du_fit = float(np.mean(np.log1p(np.maximum(cal_deg, 1.0)))) + 1e-10

    w_in = np.ascontiguousarray(np.power(i_deg_s, -eta_in), dtype=np.float32)
    w_out = np.ascontiguousarray(np.power(i_deg_s, eta_out), dtype=np.float32)

    X1_raw_c = np.empty((n_cal, n_i), dtype=np.float32)
    X2_raw_c = np.empty((n_cal, n_i), dtype=np.float32)
    X1_cav_c = np.empty((n_cal, n_i), dtype=np.float32)
    X2_cav_loc_c = np.empty((n_cal, n_i), dtype=np.float32)
    lib.fast_cavity_1hop_and_2hop(
        n_cal, n_u_fit, n_i, m_keep,
        R_cal.indptr, R_cal.indices, R_cal.data,
        w_in,
        R_bar_T.indptr, R_bar_T.indices, R_bar_T.data,
        R_bar.indptr, R_bar.indices, R_bar.data,
        d_I2, d_U2,
        X1_raw_c, X2_raw_c, X1_cav_c, X2_cav_loc_c,
    )
    B2_c = np.empty((n_cal, n_i), dtype=np.float32)
    B3_c = np.empty((n_cal, n_i), dtype=np.float32)
    B4_c = np.empty((n_cal, n_i), dtype=np.float32)
    alpha_c = np.empty(n_cal, dtype=np.float32)
    inv_s_mor = float(1.0 / s_morozov)
    inv_s_mor_sq = float(1.0 / (s_morozov * s_morozov))
    lib.fast_cm_gegencf_bases_and_sure(
        n_cal, n_i, k_eff,
        R_cal.indptr, R_cal.indices, R_cal.data,
        w_in, d_I2, s_svd,
        X1_cav_c, X2_cav_loc_c,
        ctypes.c_float(inv_s_mor), ctypes.c_float(inv_s_mor_sq),
        vt_svd, gegenbauer_gains, w_out,
        cal_deg,
        ctypes.c_float(1.0), ctypes.c_float(float(mean_log_du_fit)),
        ctypes.c_float(0.1), ctypes.c_float(10.0),
        B2_c, B3_c, B4_c, alpha_c,
    )
    norm1_c = np.linalg.norm(B2_c.astype(np.float64), axis=1) + 1e-10
    norm2_c = np.linalg.norm((B3_c + B4_c).astype(np.float64), axis=1) + 1e-10
    mean_rho_fit = float(np.mean(norm2_c / norm1_c)) + 1e-10

    if float(gamma_res) != 0.0 and int(r_res) > 0:
        r_res_eff = min(int(r_res), min(R_fit.shape) - 2)
        s_res, vt_res = fast_randomized_svd(R_bar, k=r_res_eff, n_oversamples=16, n_iter=3, seed=42)
        lam_res = (s_res.astype(np.float64) ** 2) / float(s_morozov)
        dg_res = np.ascontiguousarray(
            float(gamma_res) * ((lam_res / (lam_res + float(mu_res))) - lam_res),
            dtype=np.float32,
        )
    else:
        r_res_eff = 0
        vt_res = np.zeros((1, R_fit.shape[1]), dtype=np.float32)
        dg_res = np.zeros(1, dtype=np.float32)

    return {
        "R_bar": R_bar,
        "R_bar_T": R_bar_T,
        "R_norm1": R_norm1,
        "R_norm1_T": R_norm1_T,
        "u_deg": u_deg_s.astype(np.float32),
        "i_deg": i_deg_s.astype(np.float32),
        "d_I2": d_I2,
        "d_U2": d_U2,
        "u_svd": u_svd,
        "s_svd": s_svd,
        "vt_svd": vt_svd,
        "ut_m_svdae": ut_m_svdae,
        "u_svd_s1": u_svd_s1,
        "s_svd_s1": s_svd_s1,
        "vt_svd_s1": vt_svd_s1,
        "ut_m_svdae_s1": ut_m_svdae_s1,
        "sigma1_sq": sigma1_sq,
        "delta_morozov": delta_morozov,
        "s_morozov": s_morozov,
        "contracted_radius": contracted_radius,
        "gegenbauer_gains": gegenbauer_gains,
        "gegenbauer_coeffs": gegenbauer_coeffs,
        "mean_rho_fit": mean_rho_fit,
        "mean_log_du_fit": mean_log_du_fit,
        "vt_res": vt_res,
        "dg_res": dg_res,
        "r_res": r_res_eff,
        "mu_res": float(mu_res),
        "gamma_res": float(gamma_res),
    }
