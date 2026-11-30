"""Check and rerun GF-CF/SVD-AE at pinned official ranks without item Gram matrices.

The full runner uses sparse torch.svd_lowrank and the unchanged official scoring
formulas. It reports rank-48 controls separately. No rank is reduced after OOM.
Only the tiny formula oracle instantiates a dense official GF_CF filter.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import time

import numpy as np
import scipy.sparse as sp
import torch

from verify_memgf_reference import (
    ROOT, DEFAULT_OUTPUT, PARAMETERS, csr32, load_dataset, load_official,
    metric_batch, sha256, synchronize, torch_sparse, write_json,
)


def gf_scores(history, normalized, normalized_t, singular, vectors, item_in, item_out):
    linear = torch.sparse.mm(normalized_t, torch.sparse.mm(normalized, history.T)).T
    ideal = (((history * item_in) @ vectors) * singular) @ vectors.T
    return linear + 0.1 * ideal * item_out


def svdae_scores(normalized_history, singular, users, vectors, fit_t):
    # Preserve the official left-to-right factorization; never construct V S^-1 U^T R.
    user_signal = ((normalized_history @ vectors) / singular) @ users.T
    return torch.sparse.mm(fit_t, user_signal.T).T


@torch.inference_mode()
def small_check(utils, models, output, device):
    rng = np.random.default_rng(2022)
    raw = (rng.random((12, 50)) < 0.30).astype(np.float32)
    raw[:, 0] = 1.0
    raw[0, :] = 1.0
    fit = csr32(raw)
    alpha = 0.55  # Exercise the asymmetric normalization, not only alpha=0.5.
    norm, item_in, item_out = utils.normalize_sparse_adjacency_matrix_sparse(fit, alpha)
    norm = csr32(norm)
    dense = torch.as_tensor(norm.toarray(), device=device)
    sparse = torch_sparse(norm, device)
    sparse_t = sparse.transpose(0, 1).coalesce()
    fit_t = torch_sparse(fit.T, device)
    history = torch.as_tensor(raw[:3], device=device)
    norm_history = dense[:3]
    weights_in = torch.as_tensor(item_in.diagonal(), device=device)
    weights_out = torch.as_tensor(item_out.diagonal(), device=device)
    u, singular, vt = torch.linalg.svd(dense, full_matrices=False)
    v = vt.T
    rows = []
    for model_name in ["gf-cf", "svd-ae"]:
        rank = 4 if model_name == "gf-cf" else int(fit.shape[1] * 0.04)
        decomposition = (u[:, :rank], singular[:rank], v[:, :rank])
        # Supply exactly the same decomposition to the unmodified official class
        # and factorized formula, isolating algebra from randomized SVD variation.
        with patch("torch.svd_lowrank", return_value=decomposition) as mocked:
            if model_name == "gf-cf":
                official = models.GF_CF(SimpleNamespace(), dense, item_in, item_out,
                                        device, k=rank)
                observed = official.predict_batch(history)
                computed = gf_scores(history, sparse, sparse_t, decomposition[1],
                                     decomposition[2], weights_in, weights_out)
                assert mocked.call_args.kwargs == {"q": rank}
                niter = 2
            else:
                official = models.SVD_AE(SimpleNamespace(), dense,
                                         torch.as_tensor(raw, device=device), device)
                observed = official.predict_batch(norm_history)
                computed = svdae_scores(norm_history, decomposition[1], decomposition[0],
                                         decomposition[2], fit_t)
                assert mocked.call_args.kwargs == {"q": rank, "niter": 3, "M": None}
                niter = 3
        err = float((computed - observed).abs().max())
        scale = max(float(observed.abs().max()), 1e-12)
        rows.append({"model": model_name, "toy_rank": rank, "official_niter": niter,
                     "same_decomposition_max_abs_error": err,
                     "same_decomposition_relative_max_error": err / scale,
                     "formula_matches": bool(torch.allclose(computed, observed, atol=2e-6, rtol=2e-5))})
    report = {"shape": list(fit.shape), "alpha": alpha, "device": str(device),
              "seed": 2022, "torch_version": torch.__version__, "rows": rows,
              "GF_CF_toy_rank_note": "Rank 4 is only for this 12x50 toy check; full runs use exactly 400.",
              "full_default_ranks": {"gf-cf": 400, "svd-ae": "int(n_items*0.04)"},
              "all_formulas_match": all(row["formula_matches"] for row in rows)}
    write_json(output / "svd_baseline_small_check.json", report)
    print(json.dumps(report), flush=True)
    if not report["all_formulas_match"]:
        raise AssertionError("Matrix-free formula differs from same-decomposition official class")


@torch.inference_mode()
def run_one(args, utils, dataset, model_name, rank_mode):
    fit, history, truth, hashes = load_dataset(dataset, args.data_dir)
    if args.max_users:
        history, truth = history[:args.max_users], truth[:args.max_users]
    alpha = PARAMETERS[dataset][0]
    official_rank = 400 if model_name == "gf-cf" else int(fit.shape[1] * 0.04)
    rank = official_rank if rank_mode == "official_default" else 48
    niter = 2 if model_name == "gf-cf" else 3
    run_id = f"{dataset}_{model_name}_{rank_mode}"
    write_json(args.output_dir / f"svd_{run_id}_run_config.json", {
        "dataset": dataset, "model": model_name, "rank_mode": rank_mode,
        "requested_rank": rank, "official_default_rank": official_rank,
        "svd_niter": niter, "alpha": alpha, "power": 1.0,
        "fit_shape": list(fit.shape), "n_eval_users": history.shape[0],
        "device": str(args.device), "seed": args.seed,
        "rank_reduction_allowed": False, "data_sha256": hashes})
    if not 0 < rank <= min(fit.shape):
        raise ValueError(f"Requested rank {rank} is not supported by shape {fit.shape}; rank will not be reduced")
    print(f"{dataset} {model_name} {rank_mode}: rank={rank}, niter={niter}, starting SVD", flush=True)
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    synchronize(args.device)
    prep_start = time.perf_counter()
    norm, item_in, item_out = utils.normalize_sparse_adjacency_matrix_sparse(fit, alpha)
    normalized = torch_sparse(csr32(norm), args.device)
    normalized_t = normalized.transpose(0, 1).coalesce()
    torch.manual_seed(args.seed)
    # GF_CF uses default niter=2; SVD_AE explicitly uses niter=3. Sparse input
    # avoids the official GF_CF conversion of the entire interaction matrix.
    users, singular, vectors = torch.svd_lowrank(normalized, q=rank, niter=niter, M=None)
    if singular.numel() != rank:
        raise RuntimeError(f"SVD returned rank {singular.numel()} instead of requested {rank}")
    if not bool(torch.isfinite(singular).all()) or bool((singular <= 0).any()):
        raise FloatingPointError("Nonpositive or nonfinite singular values; no implicit clipping or rank reduction")
    weights_in = torch.as_tensor(item_in.diagonal(), device=args.device)
    weights_out = torch.as_tensor(item_out.diagonal(), device=args.device)
    fit_t = torch_sparse(fit.T, args.device) if model_name == "svd-ae" else None
    if model_name == "gf-cf":
        signal = history
        del users
    else:
        # The main.py input for SVD_AE is a normalized row. For disjoint ML20M
        # users use their fold-in degree and the fitting graph's item degrees.
        history_degrees = np.maximum(np.asarray(history.sum(axis=1)).ravel(), 1e-12)
        signal = csr32(sp.diags(history_degrees ** -alpha) @ history @ item_out)
    synchronize(args.device)
    prep_seconds = time.perf_counter() - prep_start
    metrics = np.zeros((history.shape[0], 4), dtype=np.float64)
    infer_start = time.perf_counter()
    for start in range(0, history.shape[0], args.batch_size):
        stop = min(start + args.batch_size, history.shape[0])
        query = torch.as_tensor(signal[start:stop].toarray(), device=args.device)
        if model_name == "gf-cf":
            scores = gf_scores(query, normalized, normalized_t, singular,
                               vectors, weights_in, weights_out)
        else:
            scores = svdae_scores(query, singular, users, vectors, fit_t)
        metrics[start:stop] = metric_batch(scores, history[start:stop], truth[start:stop])
        if start == 0 or stop == history.shape[0] or stop % (args.batch_size * 20) == 0:
            print(f"{dataset} {model_name} {rank_mode}: {stop}/{history.shape[0]}", flush=True)
    synchronize(args.device)
    infer_seconds = time.perf_counter() - infer_start
    valid = np.diff(truth.indptr) > 0
    mean = metrics[valid].mean(axis=0)
    np.savez_compressed(args.output_dir / f"svd_{run_id}_per_user.npz",
                        metrics=metrics, valid_mask=valid)
    row = {"dataset": dataset, "model": model_name, "rank_mode": rank_mode,
           "rank": rank, "official_default_rank": official_rank, "svd_niter": niter,
           "alpha": alpha, "power": 1.0, "status": "complete", "error": "",
           "R@10": float(mean[0]), "N@10": float(mean[1]),
           "R@20": float(mean[2]), "N@20": float(mean[3]),
           "n_users": len(valid), "n_valid_users": int(valid.sum()),
           "prep_seconds": prep_seconds, "inference_including_evaluation_seconds": infer_seconds,
           "peak_cuda_allocated_bytes": (torch.cuda.max_memory_allocated(args.device)
                                         if args.device.type == "cuda" else None)}
    write_json(args.output_dir / f"svd_{run_id}_summary.json", {
        "row": row, "seed": args.seed, "device": str(args.device), "torch_version": torch.__version__,
        "data_sha256": hashes, "max_users": args.max_users, "batch_size": args.batch_size,
        "implementation": "Sparse randomized SVD with the pinned official q/niter and identical factorized scoring; no dense full interaction or item Gram matrix. Sparse-vs-dense FP32 SVD need not be bit-identical.",
        "input": "raw history" if model_name == "gf-cf" else "normalized history",
        "GF_CF_spectrum": "singular values S, not S squared, with ideal weight 0.1",
        "SVD_AE_inverse": "Exact reciprocal of returned singular values; no clipping",
        "topk_tie_policy": "torch.topk; tied scores may differ from C item ordering",
        "split_note": "Local supplied splits. ML20M fold-in differs from the Mem-GF paper split.",
        "source_sha256": {name: sha256(args.source_dir / name)
                          for name in ["official_models.py", "official_utils.py", "official_main.py"]}})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=list(PARAMETERS), default=list(PARAMETERS))
    parser.add_argument("--models", nargs="+", choices=["gf-cf", "svd-ae"], default=["gf-cf", "svd-ae"])
    parser.add_argument("--rank-modes", nargs="+", choices=["official_default", "rank48"], default=["official_default", "rank48"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "svd_defaults")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_OUTPUT / "sources")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "npz")
    parser.add_argument("--max-users", type=int, default=0)
    args = parser.parse_args()
    args.device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(args.torch_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    utils, models = load_official(args.source_dir)
    small_check(utils, models, args.output_dir, args.device)
    if args.small_only:
        return
    rows = []
    for dataset in args.datasets:
        for model_name in args.models:
            for rank_mode in args.rank_modes:
                try:
                    row = run_one(args, utils, dataset, model_name, rank_mode)
                except Exception as exc:
                    oom = isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)) or "out of memory" in str(exc).lower()
                    row = {"dataset": dataset, "model": model_name, "rank_mode": rank_mode,
                           "status": "out_of_memory" if oom else "error",
                           "error": f"{type(exc).__name__}: {exc}",
                           "rank_policy": "Requested rank was not reduced; failures are not reported as successful default-rank evaluations"}
                    config_path = args.output_dir / f"svd_{dataset}_{model_name}_{rank_mode}_run_config.json"
                    if config_path.exists():
                        config = json.loads(config_path.read_text(encoding="utf-8"))
                        row.update({key: config[key] for key in ["requested_rank", "official_default_rank", "svd_niter", "alpha"]})
                    write_json(args.output_dir / f"svd_{dataset}_{model_name}_{rank_mode}_failure.json", row)
                    print(json.dumps(row), flush=True)
                rows.append(row)
                fieldnames = list(dict.fromkeys(key for row_ in rows for key in row_))
                with (args.output_dir / "svd_baseline_results.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                gc.collect()
                if args.device.type == "cuda":
                    torch.cuda.empty_cache()
    print(f"Saved {len(rows)} explicit success/failure records to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
