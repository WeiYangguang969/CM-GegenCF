"""Fit-only validation splits and exact, bounded-memory paper evaluation.

Split generation never opens benchmark test files. User and item row mappings are
explicit and immutable; stochastic model seeds do not change a prepared split.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("lastfm", "gowalla", "yelp2018", "amazon-book", "ml20m")
METRIC_NAMES = ("R@10", "N@10", "R@20", "N@20")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _seed(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("seed must be a nonnegative integer")
    return int(value)


def csr32(matrix):
    """Return canonical CSR float32 with checked native int32 sparse indices.

    Values are not silently binarized. Explicit zeros are removed and duplicate
    entries are summed. Binary-only callers validate values after canonicalizing.
    """
    if not sp.issparse(matrix) or matrix.ndim != 2:
        raise ValueError("Expected a two-dimensional sparse matrix")
    if max(matrix.shape, default=0) > np.iinfo(np.int32).max or matrix.nnz > np.iinfo(np.int32).max:
        raise ValueError("Sparse shape/nnz exceeds native int32 index capacity")
    matrix = matrix.copy()
    if hasattr(matrix, "check_format"):
        matrix.check_format(full_check=True)
    matrix = matrix.tocsr(copy=False)
    matrix.check_format(full_check=True)
    if np.iscomplexobj(matrix.data) or not np.isfinite(matrix.data).all():
        raise ValueError("Sparse values must be finite real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        result = sp.csr_matrix(matrix, dtype=np.float32, copy=True)
        result.sum_duplicates()
    if not np.isfinite(result.data).all():
        raise ValueError("Sparse values overflow float32")
    result.eliminate_zeros()
    result.sort_indices()
    result.indices = result.indices.astype(np.int32, copy=False)
    result.indptr = result.indptr.astype(np.int32, copy=False)
    return result


def _binary(matrix, name):
    result = csr32(matrix)
    if not np.all(result.data == 1):
        raise ValueError(f"{name} must contain binary interactions")
    return result


def _source_filename(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    return "ml20m_fit_train.npz" if dataset == "ml20m" else f"{dataset}_train.npz"


def _check_split(source, fit, history, truth, fit_ids, users, strong):
    if history.shape != truth.shape or history.shape != (len(users), source.shape[1]):
        raise ValueError("Validation matrix shapes do not match their user/item mappings")
    if fit.shape != (len(fit_ids), source.shape[1]):
        raise ValueError("Fitting matrix shape does not match its user/item mapping")
    for ids in (users, fit_ids):
        if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= source.shape[0]):
            raise ValueError("Invalid, duplicate, or out-of-range source user IDs")
        if len(ids) > 1 and np.any(np.diff(ids) <= 0):
            raise ValueError("User mappings must be in ascending original-row order")
    if not len(users) or np.any(np.diff(history.indptr) == 0) or np.any(np.diff(truth.indptr) == 0):
        raise ValueError("Prepared validation users require nonempty history and truth")
    if history.multiply(truth).nnz or (history + truth != source[users]).nnz:
        raise ValueError("Validation history/truth overlap or fail to reconstruct original fitting rows")
    if strong:
        if np.intersect1d(fit_ids, users).size or len(fit_ids) + len(users) != source.shape[0]:
            raise ValueError("Strong-generalization fit and validation user sets overlap or are incomplete")
        if (fit != source[fit_ids]).nnz:
            raise ValueError("Strong-generalization fit contains altered or validation-user interactions")
    else:
        if not np.array_equal(fit_ids, np.arange(source.shape[0])) or (history != fit[users]).nnz:
            raise ValueError("Shared-user fitting/query row mapping is inconsistent")
        coo = truth.tocoo()
        restored = fit + sp.csr_matrix((coo.data, (users[coo.row], coo.col)), shape=source.shape)
        if (restored != source).nnz:
            raise ValueError("Shared-user fitting graph does not remove exactly the validation truth edges")


def prepare_split(dataset, output_dir: Path, seed=20261125, validation_users=10000,
                  holdout=.2, data_dir=ROOT / "data" / "npz"):
    """Create one immutable validation split using only the original fit file.

    user_ids.npy maps history/truth rows to original-fit row IDs. ML fitting rows
    use the ascending complementary IDs, while shared-user fitting rows retain
    their original positions. Every original item column is retained.
    """
    filename = _source_filename(dataset)
    seed = _seed(seed)
    validation_users = _positive_integer(validation_users, "validation_users")
    if not np.isfinite(holdout) or not 0 < holdout < 1:
        raise ValueError("holdout must be strictly between zero and one")
    output_dir, source_path = Path(output_dir), (Path(data_dir) / filename).resolve()
    targets = ("fit.npz", "history.npz", "truth.npz", "user_ids.npy", "manifest.json")
    if any((output_dir / name).exists() for name in targets):
        raise FileExistsError("Split artifacts already exist; refusing to overwrite or resume an incomplete split")
    source_hash = _hash(source_path)
    source = _binary(sp.load_npz(source_path), "original fit")
    if _hash(source_path) != source_hash:
        raise ValueError("Original fitting file changed while preparing the split")
    eligible = np.flatnonzero(np.diff(source.indptr) >= 2)
    if not len(eligible):
        raise ValueError("Original fit has no users with at least two interactions")
    rng = np.random.default_rng(seed)
    users = np.sort(rng.choice(eligible, min(validation_users, len(eligible)), replace=False)).astype(np.int64)
    held_rows, held_items = [], []
    for row, user in enumerate(users):
        items = source.indices[source.indptr[user]:source.indptr[user + 1]]
        count = min(len(items) - 1, max(1, int(np.floor(holdout * len(items)))))
        selected = rng.choice(items, count, replace=False)
        held_rows.extend([row] * count)
        held_items.extend(selected.tolist())
    truth = csr32(sp.csr_matrix((np.ones(len(held_items), dtype=np.float32),
                                (held_rows, held_items)), shape=(len(users), source.shape[1])))
    history = csr32(source[users] - truth)
    strong = dataset == "ml20m"
    if strong:
        fit_ids = np.setdiff1d(np.arange(source.shape[0], dtype=np.int64), users)
        fit = csr32(source[fit_ids])
    else:
        fit_ids = np.arange(source.shape[0], dtype=np.int64)
        coo = truth.tocoo()
        removed = sp.csr_matrix((coo.data, (users[coo.row], coo.col)), shape=source.shape)
        fit = csr32(source - removed)
    if fit.shape[0] == 0 or fit.nnz == 0:
        raise ValueError("The requested split leaves no fitting interactions")
    _check_split(source, fit, history, truth, fit_ids, users, strong)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive manifest creation also reserves an incomplete attempt against a
    # second process. An interrupted attempt is deliberately not overwritten.
    with (output_dir / "manifest.json").open("x", encoding="utf-8") as manifest_stream:
        matrices = {"fit": fit, "history": history, "truth": truth}
        files = {}
        for role, matrix in matrices.items():
            path = output_dir / f"{role}.npz"
            sp.save_npz(path, matrix)
            files[role] = {"name": path.name, "sha256": _hash(path), "shape": list(matrix.shape), "nnz": int(matrix.nnz)}
        ids_path = output_dir / "user_ids.npy"
        with ids_path.open("xb") as stream:
            np.save(stream, users, allow_pickle=False)
        files["user_ids"] = {"name": ids_path.name, "sha256": _hash(ids_path), "shape": list(users.shape)}
        manifest = {
            "schema_version": 1, "dataset": dataset,
            "protocol": "strong_generalization_user_holdout" if strong else "shared_user_edge_holdout",
            "seed": seed, "holdout": float(holdout), "requested_validation_users": validation_users,
            "validation_users": len(users), "eligible_users": len(eligible),
            "source_fit": {"path": str(source_path), "sha256": source_hash, "shape": list(source.shape), "nnz": int(source.nnz)},
            "files": files, "split_fit_sha256": files["fit"]["sha256"],
            "row_mapping": {"fit_source_user_ids": fit_ids.tolist(), "evaluation_source_user_ids": users.tolist(),
                            "item_indices": "identity", "n_items": source.shape[1]},
            "original_test_read": False,
            "sampling": "One seeded RNG: select eligible users without replacement, then sample held-out items in ascending user order; per-user truth count=max(1,min(degree-1,floor(holdout*degree))).",
        }
        json.dump(manifest, manifest_stream, ensure_ascii=False, indent=2, allow_nan=False)
        manifest_stream.write("\n")
    return manifest


def load_split(path):
    """Verify all saved hashes, original fit provenance, and user/edge isolation."""
    path = Path(path)
    directory = path.parent if path.name == "manifest.json" else path
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or manifest["original_test_read"] is not False:
        raise ValueError("Unsupported or non-fit-only split manifest")
    filename = _source_filename(manifest["dataset"])
    source_path = Path(manifest["source_fit"]["path"])
    if source_path.name != filename or _hash(source_path) != manifest["source_fit"]["sha256"]:
        raise ValueError("Original fitting source name/hash does not match the split")
    for role, expected_name in (("fit", "fit.npz"), ("history", "history.npz"), ("truth", "truth.npz"), ("user_ids", "user_ids.npy")):
        entry = manifest["files"][role]
        if entry["name"] != expected_name or _hash(directory / expected_name) != entry["sha256"]:
            raise ValueError(f"Split {role} name/hash mismatch")
    if manifest["split_fit_sha256"] != manifest["files"]["fit"]["sha256"]:
        raise ValueError("Split fitting fingerprint mismatch")
    source = _binary(sp.load_npz(source_path), "original fit")
    if list(source.shape) != manifest["source_fit"]["shape"] or source.nnz != manifest["source_fit"]["nnz"]:
        raise ValueError("Original fitting source dimensions/nnz mismatch")
    matrices = {role: _binary(sp.load_npz(directory / f"{role}.npz"), role) for role in ("fit", "history", "truth")}
    for role, matrix in matrices.items():
        if list(matrix.shape) != manifest["files"][role]["shape"] or matrix.nnz != manifest["files"][role]["nnz"]:
            raise ValueError(f"Split {role} dimensions/nnz mismatch")
    users = np.load(directory / "user_ids.npy", allow_pickle=False)
    if users.dtype.kind not in "iu" or users.ndim != 1:
        raise ValueError("Saved validation user mapping must be an integer vector")
    if list(users.shape) != manifest["files"]["user_ids"]["shape"]:
        raise ValueError("Saved validation user mapping dimensions mismatch")
    mapping = manifest["row_mapping"]
    fit_ids = np.asarray(mapping["fit_source_user_ids"])
    if fit_ids.dtype.kind not in "iu":
        raise ValueError("Fitting row mapping must contain integer user IDs")
    if mapping["item_indices"] != "identity" or mapping["n_items"] != source.shape[1]:
        raise ValueError("Original item mapping was not preserved")
    if not np.array_equal(users, mapping["evaluation_source_user_ids"]) or len(users) != manifest["validation_users"]:
        raise ValueError("Saved and manifest validation user mappings differ")
    strong = manifest["dataset"] == "ml20m"
    expected_protocol = "strong_generalization_user_holdout" if strong else "shared_user_edge_holdout"
    if manifest["protocol"] != expected_protocol:
        raise ValueError("Dataset and split protocol do not agree")
    _check_split(source, matrices["fit"], matrices["history"], matrices["truth"], fit_ids, users, strong)
    return matrices["fit"], matrices["history"], matrices["truth"], manifest


def evaluate_model(model, history, truth, batch_size=128, mask_history=None):
    """Score bounded user batches and evaluate the entire item catalog exactly.

    predict_batch(history_batch) is preferred; score(history_batch) is supported.
    mask_history defaults to history. For query-dropout experiments pass the clean
    history as mask_history so dropped observed items never become candidates.
    Ties are resolved by ascending item ID. top20 is an N-by-20 int32 array, with
    -1 padding when fewer than 20 candidates remain. Empty-truth users retain
    recommendations but have zero metrics and are excluded from means;
    empty-history users with truth remain valid.
    """
    batch_size = _positive_integer(batch_size, "batch_size")
    history, truth = _binary(history, "history"), _binary(truth, "truth")
    mask = history if mask_history is None else _binary(mask_history, "mask_history")
    if history.shape != truth.shape or mask.shape != history.shape or history.shape[1] == 0:
        raise ValueError("History, truth, and mask must have the same nonempty item space")
    if history.multiply(mask).nnz != history.nnz:
        raise ValueError("Ranking mask must contain every observed query interaction")
    if mask.multiply(truth).nnz:
        raise ValueError("Ranking mask and truth overlap")
    valid = np.diff(truth.indptr) > 0
    if not valid.any():
        raise ValueError("Evaluation requires at least one user with nonempty ground truth")
    predictor = getattr(model, "predict_batch", None)
    if not callable(predictor):
        predictor = getattr(model, "score", None)
    if not callable(predictor):
        raise TypeError("Model must expose predict_batch(history_batch) or score(history_batch)")
    metrics = np.zeros((history.shape[0], 4), dtype=np.float64)
    top20 = np.full((history.shape[0], 20), -1, dtype=np.int32)
    discounts = 1 / np.log2(np.arange(2, 22, dtype=np.float64))
    score_seconds = metric_seconds = 0.0
    for start in range(0, history.shape[0], batch_size):
        stop = min(start + batch_size, history.shape[0])
        query = history[start:stop]
        begin = time.perf_counter()
        scores = np.asarray(predictor(query))
        score_seconds += time.perf_counter() - begin
        begin = time.perf_counter()
        if scores.shape != (stop - start, history.shape[1]):
            raise ValueError(f"Model scores have incorrect user/item shape: {scores.shape}")
        if not np.issubdtype(scores.dtype, np.number) or np.iscomplexobj(scores) or not np.isfinite(scores).all():
            raise ValueError("Model scores must be finite real numbers for every user and item")
        for local, user in enumerate(range(start, stop)):
            row = scores[local].astype(np.float64, copy=True)
            seen = mask.indices[mask.indptr[user]:mask.indptr[user + 1]]
            row[seen] = -np.inf
            k = min(20, len(row) - len(seen))
            if not k:
                continue
            # Argpartition avoids sorting the full catalog. Reconstruct ties at
            # its threshold explicitly, independent of partition's arbitrary order.
            preliminary = np.argpartition(row, len(row) - k)[-k:]
            threshold = row[preliminary].min()
            better = np.flatnonzero(row > threshold)
            ties = np.flatnonzero(row == threshold)[:k - len(better)]
            top = np.concatenate((better, ties))
            top = top[np.lexsort((top, -row[top]))]
            top20[user, :len(top)] = top
            if not valid[user]:
                continue
            relevant = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
            hits = np.isin(top, relevant)
            for cutoff, rcol, ncol in ((10, 0, 1), (20, 2, 3)):
                metrics[user, rcol] = hits[:cutoff].sum() / len(relevant)
                metrics[user, ncol] = np.dot(hits[:cutoff], discounts[:min(cutoff, len(hits))]) / discounts[:min(cutoff, len(relevant))].sum()
        metric_seconds += time.perf_counter() - begin
    if not np.isfinite(metrics).all():
        raise ValueError("Evaluation produced nonfinite metrics")
    return {"metrics": metrics, "valid_mask": valid, "top20": top20,
            "means": dict(zip(METRIC_NAMES, metrics[valid].mean(axis=0).tolist())),
            "n_users": history.shape[0], "n_valid_users": int(valid.sum()),
            "score_seconds": score_seconds, "metric_seconds": metric_seconds}


def bootstrap_delta(a, b, seed=20261125, n_boot=2000):
    """Paired user bootstrap of mean(a-b), with a percentile 95% interval."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Paired bootstrap requires equal, nonempty finite user vectors")
    n_boot, seed = _positive_integer(n_boot, "n_boot"), _seed(seed)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = a - b
    if not np.isfinite(delta).all():
        raise ValueError("Paired differences overflowed")
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_boot, dtype=np.float64)
    # Bound index and sampled-value allocations independently of user count.
    chunk = max(1, min(n_boot, 1_000_000 // a.size))
    for start in range(0, n_boot, chunk):
        stop = min(n_boot, start + chunk)
        indices = rng.integers(0, a.size, size=(stop - start, a.size))
        with np.errstate(over="ignore", invalid="ignore"):
            bootstrap_means[start:stop] = delta[indices].mean(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        mean_delta = float(delta.mean())
        ci95 = np.quantile(bootstrap_means, [.025, .975])
    if not np.isfinite(mean_delta) or not np.isfinite(bootstrap_means).all() or not np.isfinite(ci95).all():
        raise ValueError("Bootstrap summary overflowed")
    return {"mean_delta": mean_delta, "ci95": ci95.tolist(),
            "n_users": int(a.size), "n_boot": n_boot, "seed": seed}


def holm(values):
    """Holm step-down adjusted p-values, returned in the original order."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Holm requires a finite one-dimensional p-value vector in [0,1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def _drop_edges(matrix, fraction, seed, role):
    matrix = _binary(matrix, role)
    seed = _seed(seed)
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Drop fraction must be between zero and one")
    count = int(np.floor(fraction * matrix.nnz))
    if count:
        # A fixed ordering makes dropped-edge sets nested across fractions for
        # the same seed and canonical source matrix, with exact floor counts.
        selected = np.random.default_rng(seed).permutation(matrix.nnz)[:count]
        matrix.data[selected] = 0
        matrix.eliminate_zeros()
    return matrix


def drop_history(history, fraction, seed):
    """Remove query edges only; preserve clean history separately for ranking mask."""
    return _drop_edges(history, fraction, seed, "query history")


def drop_fit(fit, fraction, seed):
    """Remove training-graph edges; caller must refit and keep the query separate.

    The default experiment is training_graph_dropout_fixed_query: clean histories
    remain model inputs and ranking masks. All user/item indices are retained.
    """
    return _drop_edges(fit, fraction, seed, "fitting graph")
