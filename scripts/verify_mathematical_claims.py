"""Independent, reproducible audits of CM-GegenCF mathematical claims.

No production source is changed. A refuted claim is an audit finding, not an
execution error. ``--skip-model`` needs no native library. ``--library-path``
optionally substitutes a compiled library only while importing the model.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.special import eval_gegenbauer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainers.optimizer import MorozovSUREOptimizer


def nb4_recurrence(a, x, support):
    """Dense reference of fast_kernels.c:245-330, including return messages."""
    p = a.T @ a
    y = a @ x
    first = p @ x - np.diag(p) * x
    messages = np.zeros_like(a)
    for j in support:
        messages[:, j] = a[:, j] * (
            first[j] - a[:, j] * (y - a[:, j] * x[j])
        )
    return a.T @ messages.sum(axis=1) - (a * messages).sum(axis=0)


def nb4_enumeration(a, x, support):
    """Enumerate i->u->j->v->k with j!=i, v!=u, and k!=j."""
    nu, ni = a.shape
    result = np.zeros(ni, dtype=np.float64)
    for i in range(ni):
        for u in range(nu):
            for j in support:
                if j == i:
                    continue
                for v in range(nu):
                    if v == u:
                        continue
                    for k in range(ni):
                        if k != j:
                            result[k] += (
                                x[i] * a[u, i] * a[u, j] * a[v, j] * a[v, k]
                            )
    return result


def counterexample_data():
    # Binary complete K_(3,4), alpha=0.5, power=1, eta_in=eta_out=0.
    # It also satisfies the actual solve_morozov_damping density formula.
    a = np.ones((3, 4), dtype=np.float64) / np.sqrt(12.0)
    x = np.array([1.0, 0.0, 0.0, 0.0])
    p = a.T @ a
    _, singular, vt = np.linalg.svd(a, full_matrices=True)
    delta, s_mor, _ = MorozovSUREOptimizer().solve_morozov_damping(
        float(singular[0] ** 2), 3, 4, 12
    )
    first = p @ x - np.diag(p) * x
    support = np.array([1], dtype=np.int64)  # Deterministic choice among ties.
    full = nb4_recurrence(a, x, np.arange(4))
    local = nb4_recurrence(a, x, support)
    projector = np.eye(4) - np.outer(vt[0], vt[0])
    return a, x, singular, delta, s_mor, first, support, full, local, projector


def check_nonbacktracking_tail_bound():
    a, x, singular, delta, s, first, support, full, local, proj = counterexample_data()
    brute_full = nb4_enumeration(a, x, np.arange(4))
    brute_local = nb4_enumeration(a, x, support)
    trunc = np.zeros_like(first)
    trunc[support] = first[support]
    enumeration_error = max(
        float(np.max(np.abs(full - brute_full))),
        float(np.max(np.abs(local - brute_local))),
    )
    actual = float(np.linalg.norm(proj @ (full - local)) / s**2)
    # Paper theorem 3(3), with w2_loc=1 and unnormalized first-hop input.
    rhs = float(singular[1] ** 2 / s * np.linalg.norm(first - trunc))
    return {
        "status": "claim_refuted" if actual > rhs + 1e-12 else "not_refuted",
        "claim": "Theorem 3(3) tail bound interpreted as the actual NB4 Top-M error",
        "source": "paper/CM_GegenCF_CSCWD2027.tex:207",
        "test_gap": "tests/test_gradients.py:123 uses P_hat @ x_tilde, not NB4",
        "graph": "Complete binary bipartite graph K_(3,4)",
        "normalization": {"alpha": 0.5, "power": 1.0, "eta_in": 0.0, "eta_out": 0.0},
        "rank": 1,
        "m_keep": 1,
        "w2_loc": 1.0,
        "x0": x.tolist(),
        "selected_middle_items": support.tolist(),
        "delta_morozov": delta,
        "s_morozov": s,
        "singular_values": singular.tolist(),
        "sigma_r_plus_1_squared_mathematically": 0.0,
        "first_hop": first.tolist(),
        "full_nb4": full.tolist(),
        "top_m_nb4": local.tolist(),
        "recurrence_vs_bruteforce_max_abs_error": enumeration_error,
        "recurrence_matches_bruteforce": enumeration_error < 1e-12,
        "normalized_orthogonal_tail_error": actual,
        "claimed_upper_bound_float64": rhs,
        "scope": "Counterexample to this bound, not a claim that NB4 recurrence is incorrect",
    }


def binary_graph(seed, nu, ni, density):
    rng = np.random.default_rng(seed)
    r = (rng.random((nu, ni)) < density).astype(np.float32)
    r[np.arange(nu), np.arange(nu) % ni] = 1.0
    r[np.arange(ni) % nu, np.arange(ni)] = 1.0
    return r


def check_one_hop_mask(seed):
    r = binary_graph(seed, 20, 28, 0.25).astype(np.float64)
    du, di = r.sum(axis=1), r.sum(axis=0)
    a = (du[:, None] ** -0.5 * r * di[None, :] ** -0.5) ** 0.9
    p = a.T @ a
    win, wout = di**-0.45, di**0.25
    errors, rank_differences, history_changes = [], 0, []
    for row in r:
        x = row * win
        raw = p @ x
        cavity = raw - np.diag(p) * x
        candidates = np.flatnonzero(row == 0)
        errors.append(float(np.max(np.abs((raw - cavity)[candidates]))))
        history_changes.append(float(np.max(np.abs((raw - cavity)[row != 0]))))
        raw_order = candidates[np.argsort(-(raw * wout)[candidates], kind="stable")]
        cavity_order = candidates[np.argsort(-(cavity * wout)[candidates], kind="stable")]
        rank_differences += int(not np.array_equal(raw_order, cavity_order))
    maximum = max(errors)
    return {
        "status": "verified" if maximum == 0.0 and rank_differences == 0 else "failed",
        "source": "models/fast_kernels.c:245-250",
        "users_checked": len(r),
        "max_unobserved_score_difference": maximum,
        "users_with_different_unobserved_ranking": rank_differences,
        "max_history_score_change": max(history_changes),
        "scope": "Fixed gauge and normalization; first-hop-only recommendation with history masked",
        "interpretation": "One-hop diagonal removal alone cannot change candidate ranking; later stages can",
    }


def check_gegenbauer():
    xi = np.linspace(-1.0, 1.0, 257)
    singular = np.linspace(1.4, 0.01, 65, dtype=np.float64)
    s_mor = float(singular[0] ** 2 + 0.07)
    cases = []
    for alpha in (0.001, 0.5, 1.0, 2.0):
        opt = MorozovSUREOptimizer(alpha=alpha, tau_gegen=0.08)
        c_previous, c_current = np.ones_like(xi), 2 * alpha * xi
        recurrence_error = 0.0
        for degree, coeff_a, coeff_b in opt.compute_gegenbauer_recurrence_coeffs(K=3):
            c_next = coeff_a * xi * c_current - coeff_b * c_previous
            recurrence_error = max(
                recurrence_error,
                float(np.max(np.abs(c_next - eval_gegenbauer(degree, alpha, xi)))),
            )
            c_previous, c_current = c_current, c_next
        # Independent formula uses scipy.special, not repository recurrence.
        sq = singular**2
        lam = sq**2 / (sq[0] * (sq + (s_mor - sq[0])))
        c21 = eval_gegenbauer(2, alpha, 1.0)
        c20 = eval_gegenbauer(2, alpha, 0.0)
        reference = lam * (
            c21 / (c21 - c20)
            - 0.08 * eval_gegenbauer(3, alpha, 2 * lam - 1)
            / eval_gegenbauer(3, alpha, 1.0)
        )
        production = opt.eval_gegenbauer_spectral_gains(singular, s_mor)
        gain_error = float(np.max(np.abs(production - reference)))
        cases.append({
            "alpha": alpha,
            "recurrence_max_abs_error_float64": recurrence_error,
            "spectral_gain_max_abs_error_float32": gain_error,
            "passed": recurrence_error < 1e-12 and gain_error < 1e-7,
        })
    return {
        "status": "verified" if all(case["passed"] for case in cases) else "failed",
        "source": "trainers/optimizer.py:48-115",
        "reference": "scipy.special.eval_gegenbauer",
        "cases": cases,
        "filter_degree_in_lambda": 4,
        "degree_note": "lambda times a cubic C3(2*lambda-1); three-term recurrence is not degree three",
    }


@contextlib.contextmanager
def library_override(path):
    original = ctypes.CDLL
    if path is not None:
        def load_library(name, *args, **kwargs):
            target = Path(os.fspath(name)) if isinstance(name, (str, os.PathLike)) else None
            if target is not None and target.name in ("libfast_kernels.so", "libfast_kernels.dll"):
                name = str(path.resolve())
            return original(name, *args, **kwargs)
        ctypes.CDLL = load_library
    try:
        yield
    finally:
        ctypes.CDLL = original


def native_counterexample(lib):
    a, x, _, _, s, _, _, _, _, proj = counterexample_data()
    matrix = sp.csr_matrix(a.astype(np.float32))
    transpose = matrix.T.tocsr()
    inputs = sp.csr_matrix(x[None, :].astype(np.float32))
    win = np.ones(4, dtype=np.float32)
    di = np.asarray(matrix.power(2).sum(axis=0)).ravel().astype(np.float32)
    du = np.asarray(matrix.power(2).sum(axis=1)).ravel().astype(np.float32)
    outputs = []
    for m in (4, 1):
        buffers = [np.empty((1, 4), dtype=np.float32) for _ in range(4)]
        lib.fast_cavity_1hop_and_2hop(
            1, 3, 4, m, inputs.indptr, inputs.indices, inputs.data, win,
            transpose.indptr, transpose.indices, transpose.data,
            matrix.indptr, matrix.indices, matrix.data, di, du, *buffers,
        )
        outputs.append(buffers[3][0].copy())
    error = float(np.linalg.norm(proj @ (outputs[0] - outputs[1]).astype(np.float64)) / s**2)
    return {
        "status": "claim_refuted" if error > 1e-6 else "not_refuted",
        "full_nb4_native": outputs[0].tolist(),
        "top_m_nb4_native": outputs[1].tolist(),
        "normalized_orthogonal_tail_error": error,
        "claimed_upper_bound_mathematically": 0.0,
    }


def masked_top20(scores, observed):
    masked = scores.copy()
    masked[observed.toarray() != 0] = -np.inf
    return np.argsort(-masked, axis=1, kind="stable")[:, :20]


def check_full_model(seed, native_path):
    try:
        with library_override(native_path):
            module = importlib.import_module("models.proposed_model")
    except (OSError, ImportError) as exc:
        return {
            "status": "skipped",
            "reason": f"Native model could not be imported: {type(exc).__name__}: {exc}",
            "remedy": "Compile fast_kernels.c for this OS and pass --library-path PATH",
        }
    r = sp.csr_matrix(binary_graph(seed + 1, 72, 96, 0.16), dtype=np.float32)
    r.sort_indices()
    inputs = r[:32]
    configuration = {
        "svd_rank": 12, "m_keep": 32, "r_res": 16,
        "mu_res": 0.25, "gamma_res": 0.4,
    }
    model = module.CMGegenCF(**configuration).fit(r)
    reference = np.vstack([model.predict_batch(inputs[i:i+1]) for i in range(len(inputs.indptr)-1)])
    top_reference = masked_top20(reference, inputs)
    cases = []
    for batch_size in (7, 32):
        scores = np.vstack([
            model.predict_batch(inputs[i:i+batch_size])
            for i in range(0, inputs.shape[0], batch_size)
        ])
        absolute = np.abs(scores.astype(np.float64) - reference.astype(np.float64))
        top = masked_top20(scores, inputs)
        cases.append({
            "batch_size": batch_size,
            "max_abs_difference": float(np.max(absolute)),
            "mean_abs_difference": float(np.mean(absolute)),
            "bitwise_identical": bool(np.array_equal(reference, scores)),
            "different_score_entries": int(np.count_nonzero(reference != scores)),
            "all_finite": bool(np.isfinite(scores).all()),
            "approximately_equal_rtol_1e-5_atol_1e-6": bool(np.allclose(reference, scores, rtol=1e-5, atol=1e-6)),
            "users_with_different_ordered_top20": int(np.any(top_reference != top, axis=1).sum()),
        })
    matched = all(case["all_finite"] and case["approximately_equal_rtol_1e-5_atol_1e-6"] for case in cases)
    return {
        "status": "verified" if matched else "failed",
        "claim_tested": "Approximate batch consistency of full model with nonzero gamma_res",
        "configuration": configuration,
        "fit_graph_shape": list(r.shape),
        "evaluation_users": int(inputs.shape[0]),
        "reference_batch_size": 1,
        "reference_all_finite": bool(np.isfinite(reference).all()),
        "cases": cases,
        "bitwise_claim_verified_on_this_run": all(case["bitwise_identical"] for case in cases),
        "native_tail_counterexample": native_counterexample(module.lib),
        "scope": "One seeded synthetic graph and current compiler/BLAS; not a universal bitwise guarantee",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "verification_20261123")
    parser.add_argument("--output-name", default="mathematical_claims.json")
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--library-path", type=Path)
    args = parser.parse_args()
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "library_path_override": str(args.library_path.resolve()) if args.library_path else None,
            "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
            "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        },
        "checks": {},
    }
    checks = [
        ("actual_nb4_tail_bound", check_nonbacktracking_tail_bound),
        ("one_hop_mask_invariance", lambda: check_one_hop_mask(args.seed)),
        ("gegenbauer_vs_scipy", check_gegenbauer),
    ]
    if args.skip_model:
        report["checks"]["full_model_batch_consistency"] = {
            "status": "skipped", "reason": "Explicit --skip-model; independent mathematics only",
        }
    else:
        checks.append(("full_model_batch_consistency", lambda: check_full_model(args.seed, args.library_path)))
    for name, function in checks:
        start = time.perf_counter()
        try:
            result = function()
        except Exception as exc:
            result = {"status": "error", "error": str(exc), "traceback": traceback.format_exc()}
        result["elapsed_seconds"] = time.perf_counter() - start
        report["checks"][name] = result
        print(f"{name}: {result['status']}", flush=True)
    report["interpretation"] = "claim_refuted is an observed counterexample; skipped means not executed"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / args.output_name
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {destination.resolve()}")
    return int(any(result["status"] in ("error", "failed") for result in report["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
