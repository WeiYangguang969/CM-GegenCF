"""Run the unchanged CM-GegenCF core on synthetic or supplied benchmark data.

This portable runner writes a new experiment; it never replaces paper results.
The declared tie rule is descending score, then ascending item ID.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASETS = ("lastfm", "gowalla", "yelp2018", "amazon-book", "ml20m")
METRIC_LABELS = {"R@10": "Recall@10", "N@10": "NDCG@10", "R@20": "Recall@20", "N@20": "NDCG@20"}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def filenames(dataset):
    if dataset == "ml20m":
        return ("ml20m_fit_train.npz", "ml20m_eval_in.npz", "ml20m_eval_gt.npz")
    return (f"{dataset}_train.npz", f"{dataset}_train.npz", f"{dataset}_test.npz")


def validate_matrices(fit, history, truth, canonical):
    import numpy as np
    values = []
    for label, matrix in (("fit", fit), ("history", history), ("truth", truth)):
        matrix = canonical(matrix)
        if min(matrix.shape) < 1 or not np.all(matrix.data == 1):
            raise ValueError(f"{label} must be a nonempty-shape binary interaction matrix")
        values.append(matrix)
    fit, history, truth = values
    if fit.nnz == 0 or history.shape != truth.shape or fit.shape[1] != history.shape[1]:
        raise ValueError("Fitting/query item columns and history/target row mappings must agree")
    if history.multiply(truth).nnz:
        raise ValueError("Observed query history overlaps evaluation targets")
    if not np.any(np.diff(truth.indptr) > 0):
        raise ValueError("At least one evaluation user must have a nonempty target set")
    return fit, history, truth


def synthetic_data():
    import numpy as np
    import scipy.sparse as sp
    rng = np.random.default_rng(20261130)
    fit_rows, fit_items, target_rows, target_items = [], [], [], []
    for user in range(64):
        items = rng.choice(96, 12, replace=False)
        fit_rows.extend([user] * 9)
        fit_items.extend(items[:9].tolist())
        target_rows.extend([user] * 3)
        target_items.extend(items[9:].tolist())
    fit = sp.csr_matrix((np.ones(len(fit_rows), dtype=np.float32), (fit_rows, fit_items)), shape=(64, 96))
    truth = sp.csr_matrix((np.ones(len(target_rows), dtype=np.float32), (target_rows, target_items)), shape=(64, 96))
    return fit, fit.copy(), truth


def run(args):
    # Set before NumPy/SciPy/native imports. Each command runs in a fresh process.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    import numpy as np
    import scipy
    import scipy.sparse as sp
    import yaml
    from experiments.paper_protocol import csr32, evaluate_model
    try:
        from models.proposed_model import CMGegenCF
        from models.mathematical_modules import _LIB_PATH
    except OSError as exc:
        raise RuntimeError("Native kernel could not be loaded. Run: python scripts/build_native.py") from exc

    source_files = ("models/proposed_model.py", "models/mathematical_modules.py", "models/fast_kernels.c",
                    "trainers/optimizer.py", "data/split.py", "experiments/paper_protocol.py",
                    "scripts/run_model.py", "reproduce.py")
    hashes = {name: digest(ROOT / name) for name in source_files}
    data_hashes = {}
    if args.smoke:
        fit, history, truth = synthetic_data()
        params = {"svd_rank": 8, "r_res": 8, "m_keep": 8, "gamma_res": 0.2}
        configured_batch = 8
        dataset = "synthetic-smoke"
        scope = "Synthetic integration check only; these are NOT paper benchmark results."
    else:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        params = dict(cfg["datasets"][args.dataset])
        configured_batch = int(params.pop("batch_size", 128))
        unique_names = dict.fromkeys(filenames(args.dataset))
        matrices = {}
        for name in unique_names:
            path = args.data_dir / name
            data_hashes[name] = digest(path)
            matrices[name] = sp.load_npz(path)
            if digest(path) != data_hashes[name]:
                raise ValueError("Dataset changed during loading: " + name)
        fit, history, truth = (matrices[name] for name in filenames(args.dataset))
        hashes["configuration"] = digest(args.config)
        dataset = args.dataset
        scope = ("New full-catalog run of CM-GegenCF using the supplied YAML configuration on all supplied evaluation rows. "
                 "Not a new blind confirmation or a replacement for recorded paper results.")
    # Include constructor defaults as well as explicit YAML settings in the record.
    bound = inspect.signature(CMGegenCF).bind(**params)
    bound.apply_defaults()
    params = dict(bound.arguments)
    fit, history, truth = validate_matrices(fit, history, truth, csr32)
    # The model supports rank clipping internally; a benchmark run must not silently use it.
    rank_limit = min(fit.shape) - 2
    for key in ("svd_rank", "r_res"):
        active = key == "svd_rank" or float(params.get("gamma_res", 0)) != 0
        if active and int(params.get(key, 48)) > rank_limit:
            raise ValueError(f"Requested {key} exceeds fit dimensions; use the supplied benchmark, not a rank-reduced substitute")
    batch = args.batch_size or configured_batch
    if batch < 1:
        raise ValueError("Configured batch_size must be positive")
    metadata = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "dataset": dataset,
        "scope": scope, "model": "CM-GegenCF", "configuration": params,
        "batch_size": batch, "threads_requested": args.threads,
        "matrix_shapes": {"fit": list(fit.shape), "history": list(history.shape), "truth": list(truth.shape)},
        "matrix_nnz": {"fit": int(fit.nnz), "history": int(history.nnz), "truth": int(truth.nnz)},
        "data_file_sha256": data_hashes, "source_sha256": hashes,
        "native_kernel": {"filename": Path(_LIB_PATH).name, "sha256": digest(_LIB_PATH)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "system": platform.system(), "machine": platform.machine()},
        "evaluation": {"candidate_catalog": "All item columns", "user_sampling": "None: every supplied evaluation row",
                       "seen_items": "Masked before ranking", "ties": "Descending score, then ascending item ID",
                       "aggregation": "Mean over users with nonempty target sets", "cutoffs": [10, 20],
                       "per_user_metric_columns": list(METRIC_LABELS.values()),
                       "per_user_row_mapping": "Same row order as the supplied history and target matrices"},
        "comparison_note": "Historical methods use different tie rules/search budgets. Numerical libraries and batch sizes can affect last digits; this runner does not assert bitwise equality to published rows.",
    }
    output = args.output.resolve() if args.output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "metadata.json", metadata)
    try:
        model = CMGegenCF(**params)
        begin = time.perf_counter()
        model.fit(fit)
        fitting_seconds = time.perf_counter() - begin
        result = evaluate_model(model, history, truth, batch_size=batch)
        if args.smoke:
            for user, ranking in enumerate(result["top20"]):
                seen = history.indices[history.indptr[user]:history.indptr[user + 1]]
                if np.intersect1d(seen, ranking[ranking >= 0]).size:
                    raise AssertionError("Smoke check found an observed item in the recommendations")
            if not np.isfinite(result["metrics"]).all() or np.any(result["metrics"] < 0) or np.any(result["metrics"] > 1 + 1e-12):
                raise AssertionError("Smoke metrics are not finite values in [0, 1]")
        summary = {"status": "passed_synthetic_smoke" if args.smoke else "completed_model_evaluation",
                   "dataset": dataset, "scope": scope, "users": result["n_users"], "valid_users": result["n_valid_users"],
                   "items": history.shape[1], "metrics": {METRIC_LABELS[k]: float(v) for k, v in result["means"].items()},
                   "fitting_seconds": fitting_seconds, "scoring_seconds": result["score_seconds"],
                   "ranking_and_metrics_seconds": result["metric_seconds"],
                   "timing_note": "Descriptive run timings; not the paper's isolated fresh-process efficiency benchmark."}
        if output is not None:
            with (output / "per_user.npz").open("xb") as stream:
                np.savez_compressed(stream, metrics=result["metrics"], valid_mask=result["valid_mask"], top20=result["top20"])
            with (output / "aggregate.csv").open("x", encoding="utf-8", newline="") as stream:
                row = {"dataset": dataset, "model": "CM-GegenCF", **summary["metrics"], "users": summary["users"], "valid_users": summary["valid_users"]}
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            summary["artifacts_sha256"] = {name: digest(output / name) for name in ("metadata.json", "aggregate.csv", "per_user.npz")}
            write_json(output / "completed.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        if output is not None:
            write_json(output / "failed.json", {"status": "failed", "exception": type(exc).__name__, "message": str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use a small synthetic graph; no external dataset")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/npz")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/proposed_model.yaml")
    parser.add_argument("--output", type=Path, help="New directory; any existing directory is rejected")
    parser.add_argument("--batch-size", type=positive_int, help="Default: the dataset configuration's batch size")
    parser.add_argument("--threads", type=positive_int, default=1)
    args = parser.parse_args(argv)
    if args.smoke and args.dataset:
        parser.error("--smoke and --dataset cannot be combined")
    if not args.smoke and (args.dataset is None or args.output is None):
        parser.error("Model evaluation requires --dataset and --output")
    if args.output is not None and args.output.exists():
        parser.error("--output already exists; choose a new directory")
    try:
        return run(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
