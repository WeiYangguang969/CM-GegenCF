"""New fit-only tuning/confirmation splits with explicit user exclusions.

The saved core schema is compatible with ``paper_protocol.load_split``. Both
partitions share one fitting graph with all held-out truth removed. Benchmark
test files are never opened. Historical split code remains unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from experiments.paper_protocol import (
    ROOT, _binary, _check_split, _hash, _positive_integer, _seed,
    _source_filename, csr32,
)


HOLDOUT = 0.2


def _excluded_ids(values, n_users):
    """Canonicalize an exclusion set without accepting float/bool user IDs."""
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("excluded_user_ids must be a one-dimensional ID sequence")
    if values.size and values.dtype.kind not in "iu":
        raise ValueError("excluded_user_ids must contain integer source user IDs")
    if values.size and (np.any(values < 0) or np.any(values >= n_users)):
        raise ValueError("excluded_user_ids contain out-of-range source user IDs")
    return np.unique(values.astype(np.int64))


def _check_partition(users, tune_rows, confirm_rows, excluded):
    all_rows = np.concatenate((tune_rows, confirm_rows))
    if (not len(tune_rows) or not len(confirm_rows)
            or not np.array_equal(np.sort(all_rows), np.arange(len(users)))):
        raise ValueError("Tuning and confirmation rows must partition all evaluation users")
    for rows in (tune_rows, confirm_rows):
        if np.any(np.diff(rows) <= 0):
            raise ValueError("Each partition must be in ascending original-user order")
    if np.intersect1d(users, excluded).size:
        raise ValueError("A selected user belongs to the excluded user set")


def prepare_cscwd_split(dataset, output_dir, seed, tuning_users,
                        confirmation_users, excluded_user_ids,
                        data_dir=ROOT / "data" / "npz"):
    """Save one immutable split, returning its standard-schema manifest.

    Select exactly tuning_users + confirmation_users from eligible source users
    outside excluded_user_ids. A seeded permutation assigns roles before each
    role is sorted. Core history/truth rows follow combined ascending source IDs.
    Item holdout uses a separate seeded RNG stream and a fixed 20% fraction.
    Insufficient eligible users is an error; counts are never silently reduced.
    """
    filename = _source_filename(dataset)
    seed = _seed(seed)
    tuning_users = _positive_integer(tuning_users, "tuning_users")
    confirmation_users = _positive_integer(confirmation_users, "confirmation_users")
    total = tuning_users + confirmation_users
    output_dir = Path(output_dir)
    targets = ("fit.npz", "history.npz", "truth.npz", "user_ids.npy",
               "partition.npz", "excluded_user_ids.npy", "manifest.json")
    if any((output_dir / name).exists() for name in targets):
        raise FileExistsError("Split artifacts already exist; refusing to overwrite or resume")

    source_path = (Path(data_dir) / filename).resolve()
    source_hash = _hash(source_path)
    source = _binary(sp.load_npz(source_path), "original fit")
    if _hash(source_path) != source_hash:
        raise ValueError("Original fitting file changed while preparing the split")
    excluded = _excluded_ids(excluded_user_ids, source.shape[0])
    eligible = np.flatnonzero(np.diff(source.indptr) >= 2)
    available = np.setdiff1d(eligible, excluded, assume_unique=True)
    if len(available) < total:
        raise ValueError(f"Need {total} eligible nonexcluded users, found {len(available)}")

    selection_stream, holdout_stream = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(selection_stream)
    selected = rng.choice(available, total, replace=False)
    tune_ids = np.sort(selected[:tuning_users]).astype(np.int64)
    confirm_ids = np.sort(selected[tuning_users:]).astype(np.int64)
    users = np.sort(selected).astype(np.int64)
    tune_rows = np.searchsorted(users, tune_ids).astype(np.int64)
    confirm_rows = np.searchsorted(users, confirm_ids).astype(np.int64)
    _check_partition(users, tune_rows, confirm_rows, excluded)

    edge_rng = np.random.default_rng(holdout_stream)
    held_rows, held_items = [], []
    for row, user in enumerate(users):
        items = source.indices[source.indptr[user]:source.indptr[user + 1]]
        count = min(len(items) - 1, max(1, int(np.floor(HOLDOUT * len(items)))))
        held_items.extend(edge_rng.choice(items, count, replace=False).tolist())
        held_rows.extend([row] * count)
    truth = csr32(sp.csr_matrix(
        (np.ones(len(held_items), dtype=np.float32), (held_rows, held_items)),
        shape=(total, source.shape[1])))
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
    # An exclusive manifest reserves a failed/incomplete attempt against reuse.
    with (output_dir / "manifest.json").open("x", encoding="utf-8") as stream:
        files = {}
        for role, matrix in (("fit", fit), ("history", history), ("truth", truth)):
            path = output_dir / f"{role}.npz"
            sp.save_npz(path, matrix)
            files[role] = {"name": path.name, "sha256": _hash(path),
                           "shape": list(matrix.shape), "nnz": int(matrix.nnz)}
        for role, array in (("user_ids", users), ("excluded_user_ids", excluded)):
            path = output_dir / f"{role}.npy"
            with path.open("xb") as array_stream:
                np.save(array_stream, array, allow_pickle=False)
            files[role] = {"name": path.name, "sha256": _hash(path), "shape": list(array.shape)}
        partition_path = output_dir / "partition.npz"
        with partition_path.open("xb") as partition_stream:
            np.savez_compressed(partition_stream, tune_rows=tune_rows, confirm_rows=confirm_rows,
                                tune_user_ids=tune_ids, confirm_user_ids=confirm_ids)
        files["partition"] = {"name": partition_path.name, "sha256": _hash(partition_path),
                              "tuning_users": tuning_users, "confirmation_users": confirmation_users}
        manifest = {
            "schema_version": 1, "dataset": dataset,
            "protocol": "strong_generalization_user_holdout" if strong else "shared_user_edge_holdout",
            "seed": seed, "holdout": HOLDOUT, "requested_validation_users": total,
            "validation_users": total, "eligible_users": len(eligible),
            "available_nonexcluded_users": len(available),
            "source_fit": {"path": str(source_path), "sha256": source_hash,
                           "shape": list(source.shape), "nnz": int(source.nnz)},
            "files": files, "split_fit_sha256": files["fit"]["sha256"],
            "row_mapping": {"fit_source_user_ids": fit_ids.tolist(),
                            "evaluation_source_user_ids": users.tolist(),
                            "item_indices": "identity", "n_items": source.shape[1]},
            "original_test_read": False,
            "sampling": "SeedSequence(seed).spawn(2): selection stream samples nonexcluded eligible users without replacement, assigns tuning then confirmation before sorting; separate holdout stream samples items in ascending combined source-user order; per-user truth count=max(1,min(degree-1,floor(0.2*degree))).",
            "cscwd_partition": {
                "schema_version": 1, "tuning_users": tuning_users,
                "confirmation_users": confirmation_users, "excluded_users": len(excluded),
                "row_mapping": "partition rows index combined history/truth/user_ids; each role sorted by source user ID",
                "fit_policy": "One common graph removes truth of BOTH tuning and confirmation; ML20M instead removes BOTH user sets entirely",
                "excluded_policy": "Caller-supplied historical source-user exclusion set; canonical sorted unique IDs saved and hashed",
                "extra_artifact_verification": "Verify files.partition and files.excluded_user_ids hashes before using partitions; standard load_split verifies only core artifacts",
            },
        }
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest
