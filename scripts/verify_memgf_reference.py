"""Verify pinned Mem-GF code and run explicitly labelled matrix-free references.

Full runs share the official Lanczos recurrence across orders. Small checks compare
this reuse against direct calls to the unmodified official Mem_GF class. No full
item Gram matrix is constructed except in the tiny numerical oracle check.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "verification_20261123"
ORDERS = (1, 2, 3, 5)
PAPER = {1: [1.0], 2: [2.0, -1.0], 3: [0.71, 0.1, -0.01],
         5: [8.0, 3.1, -11.2, 6.2, -1.1]}
PROJECT = {**PAPER, 3: [0.7067, 0.1003, -0.0107],
           5: [7.974865109143177, 3.1018304070759397, -11.201654823809385,
               6.208991135386687, -1.06302647725054]}
PARAMETERS = {"lastfm": (0.5, [0.9]), "gowalla": (0.5, [0.9]),
              "yelp2018": (0.55, [0.9]), "amazon-book": (0.5, [0.9]),
              "ml20m": (0.5, [1.0, 1.1])}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_official(source_dir):
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    utils = load("_verified_memgf_utils", source_dir / "official_utils.py")
    # The pinned source uses `from utils import *`; contain that alias only while
    # loading, and never import it under the project's `models` package name.
    sentinel = object()
    previous = sys.modules.get("utils", sentinel)
    sys.modules["utils"] = utils
    try:
        models = load("_verified_memgf_models", source_dir / "official_models.py")
    finally:
        if previous is sentinel:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous
    return utils, models


def load_c_kernel():
    filename = "libfast_kernels.dll" if os.name == "nt" else "libfast_kernels.so"
    path = ROOT / "models" / filename
    lib = ctypes.CDLL(str(path))
    i32 = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    mat = np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS")
    lib.fast_exact_memgf_single_order.argtypes = [ctypes.c_int] * 4 + [
        i32, i32, f32, i32, i32, f32, i32, i32, f32, ctypes.c_int, f64, mat]
    lib.fast_exact_memgf_single_order.restype = None
    lib.fast_exact_untruncated_memgf_and_turbocf.argtypes = [ctypes.c_int] * 3 + [
        i32, i32, f32, mat, i32, i32, f32, i32, i32, f32, mat, mat, mat, mat, mat]
    lib.fast_exact_untruncated_memgf_and_turbocf.restype = None
    return lib, path


def csr32(matrix):
    matrix = sp.csr_matrix(matrix, dtype=np.float32)
    matrix.sort_indices()
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    return matrix


def c_predict(lib, operator, history, order, coefficients):
    r, rt, x = csr32(operator), csr32(operator.T), csr32(history)
    out = np.empty(x.shape, dtype=np.float32)
    lib.fast_exact_memgf_single_order(
        x.shape[0], r.shape[0], r.shape[1], order + 1,
        x.indptr, x.indices, x.data, r.indptr, r.indices, r.data,
        rt.indptr, rt.indices, rt.data, len(coefficients),
        np.ascontiguousarray(coefficients, dtype=np.float64), out)
    return out


def c_predict_combined(lib, operator, history):
    r, rt, x = csr32(operator), csr32(operator.T), csr32(history)
    x1 = np.ascontiguousarray((r.T @ (r @ x.T)).T.toarray(), dtype=np.float32)
    out = [np.empty(x.shape, dtype=np.float32) for _ in range(5)]
    lib.fast_exact_untruncated_memgf_and_turbocf(
        x.shape[0], r.shape[0], r.shape[1], x.indptr, x.indices, x.data, x1,
        r.indptr, r.indices, r.data, rt.indptr, rt.indices, rt.data, *out)
    return dict(zip((2, 3, 5), out[2:]))


def official_shared(utils, operator, history, orders):
    norms = history.norm(dim=1, keepdim=True)
    if torch.any(norms == 0):
        raise ValueError("Exclude empty histories before raw official Lanczos")
    K = max(orders) + 1
    Q, alpha, beta = utils.lanczos_algorithm(operator, history / norms, K, history.device)
    result = {}
    for order in orders:
        k = order + 1
        T = utils.compute_T(alpha[:k], beta[:k], history.device)
        fT = utils.polynomial_filter(T, utils.get_polynomial_coeffs(order), history.device)
        basis = Q[:k].permute(1, 0, 2)
        result[order] = norms * torch.bmm(fT[:, :, :1].transpose(1, 2), basis).squeeze(1)
    return result


@torch.inference_mode()
def small_check(utils, models, output):
    torch.manual_seed(2022)
    operator = torch.rand((9, 8), dtype=torch.float32) * 0.2
    history = torch.rand((3, 8), dtype=torch.float32)
    gram = operator.double().T @ operator.double()  # Tiny 8x8 oracle only.
    shared = official_shared(utils, operator, history, ORDERS)
    sparse_power_checks = []
    for power in [0.9, 1.1]:
        sparse_operator = operator.to_sparse().coalesce()
        powered = sparse_operator ** power
        shared_powered = official_shared(utils, powered, history, ORDERS)
        for order in ORDERS:
            model = models.Mem_GF(SimpleNamespace(power=power), sparse_operator, order,
                                  utils.get_polynomial_coeffs(order), torch.device("cpu"))
            sparse_power_checks.append({"power": power, "order": order,
                "direct_class_vs_shared_max_abs": float((model.predict_batch(history) - shared_powered[order]).abs().max())})
    lib, lib_path = load_c_kernel()
    combined = c_predict_combined(lib, operator.numpy(), history.numpy())
    rows = []
    for order in ORDERS:
        coeff = utils.get_polynomial_coeffs(order)
        direct_class = models.Mem_GF(SimpleNamespace(power=1.0), operator,
                                    order, coeff, torch.device("cpu"))
        raw = direct_class.predict_batch(history)
        for coeff_source, coefficients in [("official", coeff), ("paper_literal", PAPER[order]),
                                            ("project", PROJECT[order])]:
            oracle = torch.zeros_like(history, dtype=torch.float64)
            term = history.double()
            for coefficient in coefficients:
                term = term @ gram
                oracle += coefficient * term
            c_result = c_predict(lib, operator.numpy(), history.numpy(), order, coefficients)
            same_coeff_class = models.Mem_GF(SimpleNamespace(power=1.0), operator,
                                             order, coefficients, torch.device("cpu"))
            same_coeff_raw = same_coeff_class.predict_batch(history)
            rows.append({
                "order": order, "K": order + 1, "coefficient_source": coeff_source,
                "coefficients": coefficients,
                "raw_official_vs_exact_max_abs": float((raw.double() - oracle).abs().max()),
                "project_c_vs_exact_max_abs": float(np.max(np.abs(c_result - oracle.numpy()))),
                "project_c_single_vs_raw_same_coeff_max_abs": float(np.max(np.abs(c_result - same_coeff_raw.numpy()))),
                "project_c_combined_vs_exact_max_abs": (float(np.max(np.abs(combined[order] - oracle.numpy())))
                                                        if order in combined and coeff_source == "project" else None),
                "direct_class_vs_shared_max_abs": float((raw - shared[order]).abs().max()),
            })
    report = {"seed": 2022, "operator_shape": [9, 8], "batch_size": 3,
              "torch_version": torch.__version__, "c_library": str(lib_path),
              "c_library_sha256": sha256(lib_path), "rows": rows,
              "sparse_power_checks": sparse_power_checks,
              "shared_matches_direct_class": all(r["direct_class_vs_shared_max_abs"] < 1e-5 for r in rows + sparse_power_checks),
              "project_c_matches_exact": all(r["project_c_vs_exact_max_abs"] < 1e-4 for r in rows),
              "raw_official_matches_exact": all(r["raw_official_vs_exact_max_abs"] < 1e-4 for r in rows if r["coefficient_source"] == "official")}
    write_json(output / "memgf_reference_small_check.json", report)
    if not report["shared_matches_direct_class"]:
        raise AssertionError("Shared-official mismatch; inspect small-check JSON")
    print(json.dumps({key: report[key] for key in ["shared_matches_direct_class", "project_c_matches_exact", "raw_official_matches_exact"]}), flush=True)
    return report


def torch_sparse(matrix, device):
    coo = matrix.tocoo()
    indices = torch.as_tensor(np.vstack((coo.row, coo.col)), dtype=torch.int64, device=device)
    return torch.sparse_coo_tensor(indices, torch.as_tensor(coo.data, device=device),
                                  coo.shape, device=device).coalesce()


def load_dataset(name, directory):
    filenames = (["ml20m_fit_train.npz", "ml20m_eval_in.npz", "ml20m_eval_gt.npz"]
                 if name == "ml20m" else [f"{name}_train.npz", f"{name}_train.npz", f"{name}_test.npz"])
    fit, history, truth = [csr32(sp.load_npz(directory / file)) for file in filenames]
    hashes = {file: sha256(directory / file) for file in sorted(set(filenames))}
    return fit, history, truth, hashes


def normalize(fit, alpha):
    du = np.maximum(np.asarray(fit.sum(axis=1)).ravel(), 1e-12)
    di = np.maximum(np.asarray(fit.sum(axis=0)).ravel(), 1e-12)
    return csr32(sp.diags(du ** -alpha) @ fit @ sp.diags(di ** (alpha - 1))), di


def metric_batch(scores, history, truth):
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError("Non-finite scores before masking")
    scores = scores.clone()
    rows = np.repeat(np.arange(history.shape[0]), np.diff(history.indptr))
    scores[torch.as_tensor(rows, device=scores.device),
           torch.as_tensor(history.indices.astype(np.int64), device=scores.device)] = -torch.inf
    top_scores, top = torch.topk(scores, min(20, scores.shape[1]), dim=1)
    top, candidates_valid = top.cpu().numpy(), torch.isfinite(top_scores).cpu().numpy()
    discounts = 1.0 / np.log2(np.arange(2, 22))
    metrics = np.zeros((history.shape[0], 4), dtype=np.float64)
    gt_count = np.diff(truth.indptr)
    selected_truth = truth[np.arange(history.shape[0])[:, None], top]
    selected_truth = selected_truth.toarray() if sp.issparse(selected_truth) else np.asarray(selected_truth)
    hit = (selected_truth > 0) & candidates_valid
    for offset, k in [(0, 10), (2, 20)]:
        h = hit[:, :k]
        np.divide(h.sum(axis=1), gt_count, out=metrics[:, offset], where=gt_count > 0)
        # Match the original summation order for every ground-truth cardinality.
        ideal_by_count = np.array([discounts[:n].sum() for n in range(k + 1)])
        ideal = ideal_by_count[np.minimum(k, gt_count)]
        dcg = (h * discounts[:h.shape[1]]).sum(axis=1)
        np.divide(dcg, ideal, out=metrics[:, offset + 1], where=ideal > 0)
    return metrics


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run_dataset(args, utils, name, power, input_mode, output):
    alpha = PARAMETERS[name][0]
    fit, history, truth, data_hashes = load_dataset(name, args.data_dir)
    if args.max_users:
        history, truth = history[:args.max_users], truth[:args.max_users]
    normalized, item_degrees = normalize(fit, alpha)
    bar = normalized.copy()
    bar.data **= power
    operator = torch_sparse(bar, args.device)
    operator_t = operator.transpose(0, 1).coalesce()
    if input_mode == "normalized":
        degrees = np.maximum(np.asarray(history.sum(axis=1)).ravel(), 1e-12)
        signal = csr32(sp.diags(degrees ** -alpha) @ history @ sp.diags(item_degrees ** (alpha - 1)))
        signal.data **= power
    else:
        signal = history
    labels = [f"{track}_N{order}" for track in ["raw_official_shared", "exact_official_coeff", "exact_paper_literal", "exact_project_coeff"] for order in args.orders]
    coeff_sets = {"exact_official_coeff": {n: utils.get_polynomial_coeffs(n) for n in args.orders},
                  "exact_paper_literal": PAPER, "exact_project_coeff": PROJECT}
    labels_by_coeff = {}
    for track, coefficients in coeff_sets.items():
        for order in args.orders:
            labels_by_coeff.setdefault(tuple(coefficients[order]), []).append(f"{track}_N{order}")
    arrays = {label: np.zeros((history.shape[0], 4), dtype=np.float64) for label in labels}
    valid = np.diff(truth.indptr) > 0
    start_time = time.perf_counter()
    for start in range(0, history.shape[0], args.batch_size):
        stop = min(start + args.batch_size, history.shape[0])
        hb, tb = history[start:stop], truth[start:stop]
        x = torch.as_tensor(signal[start:stop].toarray(), device=args.device)
        nonempty = x.norm(dim=1) > 0
        raw = {order: torch.zeros_like(x) for order in args.orders}
        if bool(nonempty.any()):
            shared = official_shared(utils, operator, x[nonempty], args.orders)
            for order in args.orders:
                raw[order][nonempty] = shared[order]
        for order, scores in raw.items():
            arrays[f"raw_official_shared_N{order}"][start:stop] = metric_batch(scores, hb, tb)
        del raw
        exact = {coefficients: torch.zeros_like(x) for coefficients in labels_by_coeff}
        term = x
        for degree in range(1, max(args.orders) + 1):
            term = torch.sparse.mm(operator_t, torch.sparse.mm(operator, term.T)).T
            for coefficients, scores in exact.items():
                if degree <= len(coefficients):
                    scores.add_(term, alpha=float(coefficients[degree - 1]))
        for coefficients, scores in exact.items():
            metrics = metric_batch(scores, hb, tb)
            for label in labels_by_coeff[coefficients]:
                arrays[label][start:stop] = metrics
        del exact, term, x
        if start == 0 or stop == history.shape[0] or stop % (args.batch_size * 20) == 0:
            print(f"{name} power={power} input={input_mode}: {stop}/{history.shape[0]}", flush=True)
    synchronize(args.device)
    elapsed = time.perf_counter() - start_time
    run_id = f"{name}_s{power:g}_{input_mode}"
    np.savez_compressed(output / f"memgf_{run_id}_per_user.npz", valid_mask=valid, **arrays)
    rows = []
    for label, values in arrays.items():
        means = values[valid].mean(axis=0)
        rows.append({"dataset": name, "alpha": alpha, "power": power,
                     "input_mode": input_mode, "variant": label, "n_users": int(len(valid)),
                     "n_valid_users": int(valid.sum()), "R@10": means[0], "N@10": means[1],
                     "R@20": means[2], "N@20": means[3],
                     "all_users_R@20": float(values[:, 2].mean()),
                     "shared_run_seconds": elapsed})
    write_json(output / f"memgf_{run_id}_summary.json", {
        "rows": rows, "data_sha256": data_hashes, "device": str(args.device),
        "batch_size": args.batch_size, "max_users": args.max_users,
        "unique_exact_coefficient_sets": len(labels_by_coeff),
        "topk_tie_policy": "torch.topk on the selected device; tied item ordering is not guaranteed and can differ from the project's C top-k implementation, especially among zero scores.",
        "timing_note": "Shared computation across variants; not isolated per-model timings.",
        "raw_track": "Unmodified official recurrence and functions reused across orders; verified against direct class in small check.",
        "split_note": "Local supplied NPZ. ML20M differs from paper interaction split; LastFM/Gowalla extend beyond the paper.",
        "normalized_signal_note": "Normalized and powered fold-in; row scalar does not affect within-user ranking."})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=list(PARAMETERS), default=list(PARAMETERS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_OUTPUT / "sources")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "npz")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--orders", type=int, nargs="+", choices=ORDERS, default=list(ORDERS))
    parser.add_argument("--input-modes", choices=["raw", "normalized"], nargs="+", default=["raw"])
    parser.add_argument("--max-users", type=int, default=0, help="Explicit partial smoke run; 0 evaluates all users")
    args = parser.parse_args()
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(2022)
    args.device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    utils, models = load_official(args.source_dir)
    small_check(utils, models, args.output_dir)
    if args.small_only:
        return
    rows = []
    for name in args.datasets:
        for power in PARAMETERS[name][1]:
            for mode in args.input_modes:
                rows.extend(run_dataset(args, utils, name, power, mode, args.output_dir))
                with (args.output_dir / "memgf_reference_results.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    print(f"Saved {len(rows)} labelled reference results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
