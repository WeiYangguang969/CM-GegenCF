"""Memory-bounded BNB/MNB from the fixed 2026 Naive-Bayes paper implementation.

Both variants belong to ONE paper (arXiv:2610.34402). Exact algebraic sparse
offsets replace dense smoothed Gram matrices; no weights or candidates are pruned.
Hyperparameters are selected on fit-only validation, never on the test metrics.
"""
import argparse
import ast
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "extension_20261124" / "naive_bayes"
SOURCE = ROOT / "results" / "extension_20261124" / "sources" / "naive_bayes"
sys.path.insert(0, str(ROOT))
from data.preprocess import load_dataset


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def published_candidates():
    """Read only the six selected final-run identifiers, never their test metrics."""
    manifest = json.loads((SOURCE / "source_manifest.json").read_text(encoding="utf-8"))
    output = []
    for dataset in ("amazon_books", "mind", "ml25m"):
        relative = f"results/{dataset}_final.csv"
        path = SOURCE / relative
        if sha256(path) != manifest["files"][relative]["sha256"]:
            raise ValueError(f"Published parameter source changed: {relative}")
        with path.open(newline="", encoding="utf-8") as stream:
            identifiers = sorted({row["identifier"] for row in csv.DictReader(stream)
                                  if row["identifier"].startswith(("BernoulliNB(", "MultinomialNB("))})
        if len(identifiers) != 2:
            raise ValueError(f"Expected one selected parameter set per variant in {relative}")
        for identifier in identifiers:
            variant, arguments = identifier[:-1].split("(", 1)
            config = {"variant": variant}
            for part in arguments.split(","):
                key, value = part.split("=", 1)
                try:
                    config[key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    if value not in {"bernoulli", "multinomial", "history", "constant", "loghistory",
                                     "uniform", "empirical1", "empirical2"}:
                        raise ValueError(f"Unexpected unquoted published value: {value}")
                    config[key] = value
            if variant == "MultinomialNB":
                # Old final identifiers omit these fields. They were fixed throughout
                # the official run_ablation.py, and max_k=None disables pruning.
                config.setdefault("centering", False)
                config.setdefault("absolute_pruning", True)
            if config["max_k"] is not None:
                raise ValueError("This exact unpruned runner cannot silently prune a published model")
            output.append((config, {"kind": "published_final_transfer", "source_dataset": dataset,
                "file": relative, "file_sha256": sha256(path), "identifier": identifier,
                "source_commit": manifest["sha"],
                "note": "Parameters selected by authors on another dataset/split; not claimed locally optimal. MNB omitted centering=False/absolute_pruning=True follow official run_ablation.py."}))
    return output


def parameter_grid():
    """30 bounded grid points plus six independently preselected published transfers."""
    configs = []
    for strength in (1.0, 100.0):
        for bias in (0.0, 1.0, 10.0):
            for complement in (0.0, 0.5, 1.0):
                configs.append({"variant": "BernoulliNB", "bias_event_model": "bernoulli",
                    "bias_weight": bias, "bias_weight_modifier": "history", "bias_smoothing": 1.0,
                    "weights_smoothing_strength": strength, "weights_smoothing_type": "uniform",
                    "weights_complement_weight": 1.0 if complement == 0 else complement,
                    "model_complement_weight": complement, "max_k": None})
            for smoothing in ("uniform", "empirical1"):
                configs.append({"variant": "MultinomialNB", "bias_event_model": "multinomial",
                    "bias_weight": bias, "bias_weight_modifier": "history", "bias_smoothing": 1.0,
                    "weights_smoothing_strength": strength, "weights_smoothing_type": smoothing,
                    "centering": False, "absolute_pruning": True, "max_k": None})
    configs.extend(config for config, _ in published_candidates())
    return configs


def parameter_origins():
    return ([{"kind": "predeclared_bounded_grid"} for _ in range(30)] +
            [origin for _, origin in published_candidates()])


def prepare_fit(matrix):
    matrix = matrix.tocsr().astype(np.int32)
    matrix.sort_indices()
    if not matrix.has_canonical_format or not np.all(matrix.data == 1):
        raise ValueError("Only canonical binary interaction matrices are supported")
    degrees = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    item_degrees = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    return {"matrix": matrix, "transpose": matrix.T.tocsr(), "users": matrix.shape[0],
            "items": matrix.shape[1], "item_degrees": item_degrees,
            "co_sums_offdiag": np.maximum(np.asarray(matrix.T @ (degrees - 1)).ravel(), 1.0)}


def build_block(fit, start, stop):
    co = (fit["transpose"] @ fit["matrix"][:, start:stop]).tocoo()
    # Handle every diagonal explicitly, including items absent from the fitting graph.
    keep = co.row != co.col + start
    return co.row[keep], co.col[keep], co.data[keep].astype(np.float64)


def parameter_state(fit, history, config):
    if config["max_k"] is not None:
        raise ValueError("Pruning is unsupported; never silently ignore max_k")
    if config["weights_smoothing_strength"] <= 0:
        raise ValueError("This runner requires strictly positive smoothing")
    deg = np.asarray(history.sum(axis=1)).ravel().astype(np.float64)
    successes = fit["item_degrees"] + config["bias_smoothing"]
    trials = (fit["users"] + 2 * config["bias_smoothing"]
              if config["bias_event_model"] == "bernoulli" else successes.sum())
    state = {"degree": deg, "log_popularity": np.log(successes / trials)}
    modifier = config["bias_weight_modifier"]
    if modifier not in ("constant", "history", "loghistory"):
        raise ValueError(f"Unknown bias modifier: {modifier}")
    state["bias_weight"] = config["bias_weight"] * (deg if modifier == "history" else
        np.log1p(deg) if modifier == "loghistory" else np.ones_like(deg))
    if config["variant"] == "MultinomialNB" and config["weights_smoothing_type"] != "empirical2":
        strength = config["weights_smoothing_strength"]
        alpha = (np.full(fit["items"], strength) if config["weights_smoothing_type"] == "uniform"
                 else strength * (fit["item_degrees"] + 1) / (fit["item_degrees"].sum() + fit["items"]))
        state["alpha"] = alpha
        state["row_logalpha"] = np.asarray(history @ np.log(alpha)).ravel()
    generic = (config["weights_smoothing_type"] == "empirical2" or
               (config["variant"] == "BernoulliNB" and config["weights_smoothing_type"] == "empirical1"))
    if generic:
        # Equal source-item frequencies imply identical smoothed zero-cooccurrence
        # weights. Grouping is an exact algebraic compression, not a truncation.
        occurrence = (np.maximum(fit["item_degrees"], 1) if config["variant"] == "BernoulliNB"
                      else fit["item_degrees"])
        unique, groups, multiplicity = np.unique(occurrence, return_inverse=True, return_counts=True)
        grouping = sp.csr_matrix((np.ones(fit["items"]), (np.arange(fit["items"]), groups)),
                                 shape=(fit["items"], len(unique)))
        state.update(groups=groups, group_counts=multiplicity, history_groups=(history @ grouping).tocsr())
        strength = config["weights_smoothing_strength"]
        if config["variant"] == "BernoulliNB":
            probability = (unique + 1) / (fit["users"] + 2)
            if config["weights_smoothing_type"] == "empirical1":
                state["pseudo_success"] = (strength * probability + 1) - 1
                state["pseudo_failure"] = (strength * (1 - probability) + 1) - 1
            else:
                state["pseudo_success"] = np.full(len(unique), (strength + 1) - 1)
                state["pseudo_failure"] = (strength * (1 / probability - 1) + 1) - 1
        else:
            probability = (unique + 1) / (fit["item_degrees"].sum() + fit["items"])
            state["pseudo_success"] = np.full(len(unique), (strength + 1) - 1)
            state["pseudo_total"] = strength / probability + fit["items"] - fit["items"]
    if config["variant"] == "MultinomialNB" and config["centering"]:
        state["centering_offset"] = np.asarray(history @ state["log_popularity"]).ravel()
    return state


def official_log(values):
    """The reference implementation uses -1000 for every non-positive argument."""
    return np.log(values, where=values > 0, out=np.full_like(values, -1000.0))


def grouped_score_block(fit, history, config, state, block, start, stop):
    rows, cols, counts = block
    candidates = np.arange(start, stop)
    diagonal_cols = np.arange(stop - start)
    group = state["groups"]
    pseudo = state["pseudo_success"]
    if config["variant"] == "BernoulliNB":
        cw, mw = config["weights_complement_weight"], config["model_complement_weight"]
        denominator0 = (cw * np.maximum(fit["item_degrees"][start:stop], 1)[None, :] +
                        pseudo[:, None] + state["pseudo_failure"][:, None])
        p0 = pseudo[:, None] / denominator0
        log1m0 = official_log(1 - p0)
        base = official_log(p0) - mw * log1m0
        p = (counts + pseudo[group[rows]]) / ((1 - cw) * counts + denominator0[group[rows], cols])
        log1m = official_log(1 - p)
        correction = official_log(p) - mw * log1m - base[group[rows], cols]
        # Include every zero/co-occurring source item and remove the diagonal's
        # zero-case contribution: the official diagonal has P=0 and log(1-P)=0.
        adjustment = mw * (state["group_counts"] @ log1m0 - log1m0[group[candidates], diagonal_cols] +
            np.bincount(cols, weights=log1m - log1m0[group[rows], cols], minlength=stop - start))
    else:
        denominator0 = fit["co_sums_offdiag"][None, start:stop] + state["pseudo_total"][:, None]
        base = official_log(pseudo[:, None] / denominator0)
        p = (counts + pseudo[group[rows]]) / denominator0[group[rows], cols]
        correction = official_log(p) - base[group[rows], cols]
        adjustment = 0.0
    diagonal = -1000.0 - base[group[candidates], diagonal_cols]
    sparse = sp.csr_matrix((np.concatenate((correction, diagonal)),
        (np.concatenate((rows, candidates)), np.concatenate((cols, diagonal_cols)))),
        shape=(fit["items"], stop - start))
    return (history @ sparse).toarray() + state["history_groups"] @ base + adjustment


def score_block(fit, history, config, state, block, start, stop):
    rows, cols, counts = block
    candidates = np.arange(start, stop)
    diagonal_cols = np.arange(stop - start)
    degree = state["degree"]
    strength = config["weights_smoothing_strength"]
    if "groups" in state:
        scores = grouped_score_block(fit, history, config, state, block, start, stop)
    elif config["variant"] == "MultinomialNB":
        alpha = state["alpha"]
        log_denominator = np.log(fit["co_sums_offdiag"][start:stop] + alpha.sum())
        correction = np.log1p(counts / alpha[rows])
        diag_correction = -1000.0 - np.log(alpha[candidates]) + log_denominator
        sparse = sp.csr_matrix((np.concatenate((correction, diag_correction)),
                               (np.concatenate((rows, candidates)), np.concatenate((cols, diagonal_cols)))),
                              shape=(fit["items"], stop - start))
        scores = (history @ sparse).toarray()
        scores += state["row_logalpha"][:, None] - degree[:, None] * log_denominator[None, :]
    else:
        cw, mw = config["weights_complement_weight"], config["model_complement_weight"]
        # Official Bernoulli code clamps zero item counts to one before conditioning.
        denominator0 = cw * np.maximum(fit["item_degrees"][start:stop], 1.0) + 2 * strength
        p0 = strength / denominator0
        log1m0 = np.log1p(-p0)
        base = np.log(p0) - mw * log1m0
        p = (counts + strength) / ((1 - cw) * counts + denominator0[cols])
        log1m = np.log1p(-p)
        correction = np.log(p) - mw * log1m - base[cols]
        sparse = sp.csr_matrix((np.concatenate((correction, -1000.0 - base)),
                               (np.concatenate((rows, candidates)), np.concatenate((cols, diagonal_cols)))),
                              shape=(fit["items"], stop - start))
        adjustment = mw * ((fit["items"] - 1) * log1m0 +
                          np.bincount(cols, weights=log1m - log1m0[cols], minlength=stop - start))
        scores = (history @ sparse).toarray()
        scores += degree[:, None] * base[None, :] + adjustment[None, :]
    if "centering_offset" in state:
        scores -= state["centering_offset"][:, None]
    scores += state["bias_weight"][:, None] * state["log_popularity"][None, start:stop]
    scores[degree == 0] = 0.0  # Official predict() returns zero rows for empty histories.
    return scores


def metrics_from_top(top, truth):
    result = np.zeros((truth.shape[0], 4), dtype=np.float64)
    discount = 1 / np.log2(np.arange(2, 22, dtype=np.float64))
    valid = np.diff(truth.indptr) > 0
    for user in np.flatnonzero(valid):
        relevant = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
        hit = np.isin(top[user], relevant)
        for cutoff, recall_col, ndcg_col in ((10, 0, 1), (20, 2, 3)):
            result[user, recall_col] = hit[:cutoff].sum() / len(relevant)
            result[user, ndcg_col] = np.dot(hit[:cutoff], discount[:min(cutoff, len(hit))]) / discount[:min(cutoff, len(relevant))].sum()
    return result, valid


def evaluate_configs(fit, history, truth, configs, block_size, label):
    history = history.astype(np.float64).tocsr()
    states = [parameter_state(fit, history, config) for config in configs]
    n_users, n_items = history.shape
    k = min(20, n_items)
    top_scores = [np.full((n_users, k), -np.inf) for _ in configs]
    top_ids = [np.full((n_users, k), n_items, dtype=np.int32) for _ in configs]
    elapsed = [0.0] * len(configs)
    shared_start = time.perf_counter()
    for start in range(0, n_items, block_size):
        stop = min(start + block_size, n_items)
        block = build_block(fit, start, stop)
        observed = history[:, start:stop].tocoo()
        candidate_ids = np.broadcast_to(np.arange(start, stop, dtype=np.int32), (n_users, stop - start))
        for index, (config, state) in enumerate(zip(configs, states)):
            begin = time.perf_counter()
            scores = score_block(fit, history, config, state, block, start, stop)
            scores[observed.row, observed.col] = -np.inf
            combined_scores = np.concatenate((top_scores[index], scores), axis=1)
            combined_ids = np.concatenate((top_ids[index], candidate_ids), axis=1)
            order = np.lexsort((combined_ids, -combined_scores), axis=1)[:, :k]
            top_scores[index] = np.take_along_axis(combined_scores, order, axis=1)
            top_ids[index] = np.take_along_axis(combined_ids, order, axis=1)
            elapsed[index] += time.perf_counter() - begin
            del scores, combined_scores, combined_ids, order
        if start == 0 or stop == n_items or stop % (block_size * 50) == 0:
            print(f"{label}: item columns {stop}/{n_items}, configurations={len(configs)}", flush=True)
    total_seconds = time.perf_counter() - shared_start
    results = []
    for index, config in enumerate(configs):
        top_ids[index][~np.isfinite(top_scores[index])] = -1
        metrics, valid = metrics_from_top(top_ids[index], truth)
        results.append({"config": config, "metrics": metrics, "valid_mask": valid, "top20": top_ids[index],
                        "means": metrics[valid].mean(axis=0).tolist(), "scoring_and_topk_seconds": elapsed[index]})
    return results, total_seconds


def check_ranking_metrics():
    """Check streaming merges against independent dense sort and C metric kernel."""
    from evaluation.metrics import evaluate_single_model_full_ranking
    rng = np.random.default_rng(1847)
    users, items = 17, 73
    scores = rng.integers(-4, 5, (users, items)).astype(np.float64)
    history = (rng.random((users, items)) < .12).astype(np.int32)
    history[0] = 0
    history[1, :68] = 1  # Fewer candidates than either requested cutoff.
    truth = ((rng.random((users, items)) < .1) & (history == 0)).astype(np.int32)
    truth[2] = 0
    history, truth = sp.csr_matrix(history), sp.csr_matrix(truth)
    c_metrics = np.asarray(evaluate_single_model_full_ranking(scores, history, truth)).T
    errors = []
    for block_size in (1, 7, 31, 73):
        best_scores = np.full((users, 20), -np.inf)
        best_ids = np.full((users, 20), items, dtype=np.int32)
        for start in range(0, items, block_size):
            stop = min(start + block_size, items)
            part = scores[:, start:stop].copy()
            seen = history[:, start:stop].tocoo()
            part[seen.row, seen.col] = -np.inf
            values = np.concatenate((best_scores, part), axis=1)
            ids = np.concatenate((best_ids, np.broadcast_to(np.arange(start, stop), part.shape)), axis=1)
            order = np.lexsort((ids, -values), axis=1)[:, :20]
            best_scores, best_ids = np.take_along_axis(values, order, 1), np.take_along_axis(ids, order, 1)
        best_ids[~np.isfinite(best_scores)] = -1
        actual, valid = metrics_from_top(best_ids, truth)
        # Independent eligible-item full sort, with no block/merge operation.
        dense_top = np.full((users, 20), -1, dtype=np.int32)
        for user in range(users):
            eligible = np.setdiff1d(np.arange(items), history.indices[history.indptr[user]:history.indptr[user + 1]])
            ranked = eligible[np.lexsort((eligible, -scores[user, eligible]))[:20]]
            dense_top[user, :len(ranked)] = ranked
        if not np.array_equal(best_ids, dense_top):
            raise AssertionError("Streaming top-k differs from independent eligible-item full sorting")
        error = float(np.max(np.abs(actual - c_metrics)))
        if error > 1e-12 or not np.array_equal(valid, np.diff(truth.indptr) > 0):
            raise AssertionError(f"Recall/NDCG differs from C evaluator: {error}")
        errors.append({"item_block": block_size, "max_absolute_metric_error": error})
    return {"passing": True, "metrics": ["R@10", "N@10", "R@20", "N@20"],
            "includes_score_ties_empty_history_empty_truth_and_fewer_than_20_candidates": True,
            "cases": errors}


def small_check(output):
    sys.path.insert(0, str(SOURCE / "src"))
    from naive_bayes.algorithms.bernoulli import BernoulliNB
    from naive_bayes.algorithms.multinomial import MultinomialNB
    rng = np.random.default_rng(20261124)
    raw = (rng.random((31, 29)) < 0.28).astype(np.int32)
    raw[:, -1] = 0  # Cold item checks explicit diagonal and smoothing behavior.
    query = (rng.random((11, 29)) < 0.23).astype(np.int32)
    query[0] = 0
    matrix, history = sp.csr_matrix(raw), sp.csr_matrix(query)
    fit = prepare_fit(matrix)
    checks = []
    for index, config in enumerate(parameter_grid()):
        kwargs = {k: v for k, v in config.items() if k != "variant"}
        official = (BernoulliNB if config["variant"] == "BernoulliNB" else MultinomialNB)(**kwargs)
        official.fit(sp.csr_array(matrix))
        expected = official.predict(sp.csr_array(history)).toarray()
        state = parameter_state(fit, history, config)
        actual = np.concatenate([score_block(fit, history, config, state, build_block(fit, a, min(a + 7, 29)), a, min(a + 7, 29))
                                 for a in range(0, 29, 7)], axis=1)
        error = float(np.max(np.abs(actual - expected)))
        if not np.allclose(actual, expected, rtol=1e-11, atol=1e-9):
            raise AssertionError(f"Official score mismatch for config {index}: {error}")
        mask = query.astype(bool)
        actual[mask], expected[mask] = -np.inf, -np.inf
        ids = np.broadcast_to(np.arange(29), actual.shape)
        top_actual = np.lexsort((ids, -actual), axis=1)[:, :20]
        top_expected = np.lexsort((ids, -expected), axis=1)[:, :20]
        checks.append({"config_index": index, "variant": config["variant"], "max_absolute_score_error": error,
                       "identical_top20": bool(np.array_equal(top_actual, top_expected))})
    report = {"passing_score_equivalence": True, "source_manifest_sha256": sha256(SOURCE / "source_manifest.json"),
              "tiny_shape": [31, 29], "query_shape": [11, 29], "includes_empty_history_and_cold_item": True,
              "note": "Top-k discrepancies at machine-epsilon ties are recorded, not hidden.", "checks": checks,
              "ranking_metric_check": check_ranking_metrics()}
    dump(output / "small_graph_equivalence.json", report)
    print(f"All {len(checks)} official-vs-blockwise score equivalence checks passed.", flush=True)
    return report


def fit_only_validation(matrix, seed, budget):
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(np.diff(matrix.indptr) >= 2)
    users = np.sort(rng.choice(eligible, min(budget, len(eligible)), replace=False))
    held_rows, held_items = [], []
    for user in users:
        items = matrix.indices[matrix.indptr[user]:matrix.indptr[user + 1]]
        count = min(len(items) - 1, max(1, int(np.floor(0.2 * len(items)))))
        selected = rng.choice(items, count, replace=False)
        held_rows.extend([user] * count)
        held_items.extend(selected)
    holdout = sp.csr_matrix((np.ones(len(held_rows), dtype=np.float32), (held_rows, held_items)), shape=matrix.shape)
    graph = (matrix - holdout).tocsr()
    graph.eliminate_zeros()
    return graph, graph[users].tocsr(), holdout[users].tocsr(), users


def ml_validation(matrix, split_path, seed, budget):
    """Require an externally fixed 10000-user strong-generalization validation split."""
    if split_path is None:
        raise ValueError("ML20M requires --ml-validation-split: user IDs/history/groundtruth from the shared fit-only split")
    directory = split_path if split_path.is_dir() else split_path.parent
    ids_path = directory / "user_split_ids.npz"
    manifest = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
    design = json.loads((directory / "design_manifest.json").read_text(encoding="utf-8"))
    if sha256(directory / "design_manifest.json") != manifest["design_sha256"]:
        raise ValueError("Shared ML validation design fingerprint mismatch")
    if sha256(ROOT / "data" / "npz" / "ml20m_fit_train.npz") != design["source_sha256"]:
        raise ValueError("Shared ML validation split used a different fitting dataset")
    if sha256(ids_path) != manifest["ids_sha256"]:
        raise ValueError("Shared ML validation user-ID fingerprint mismatch")
    with np.load(ids_path, allow_pickle=False) as archive:
        users = np.asarray(archive["validation_user_ids"], dtype=np.int64)
        fitting_users = np.asarray(archive["fit_user_ids"], dtype=np.int64)
    if len(users) != 10000 or len(np.unique(users)) != len(users) or users.min() < 0 or users.max() >= matrix.shape[0]:
        raise ValueError("ML validation IDs must identify 10000 distinct original fitting users")
    if np.intersect1d(users, fitting_users).size or len(users) + len(fitting_users) != matrix.shape[0]:
        raise ValueError("Shared ML validation user sets overlap or are incomplete")
    matrices = {}
    for role in ("fit", "history", "truth"):
        path = directory / manifest["files"][role]["name"]
        if sha256(path) != manifest["files"][role]["sha256"]:
            raise ValueError(f"Shared ML validation {role} fingerprint mismatch")
        matrices[role] = sp.load_npz(path).tocsr()
    if (matrices["fit"] != matrix[fitting_users]).nnz:
        raise ValueError("Shared ML fitting matrix does not match its user IDs")
    if (matrices["history"] + matrices["truth"] != matrix[users]).nnz:
        raise ValueError("Shared ML validation histories/holdouts do not match user IDs")
    if matrices["history"].multiply(matrices["truth"]).nnz:
        raise ValueError("Shared ML history/holdout overlap")
    eligible = np.flatnonzero((np.diff(matrices["history"].indptr) > 0) & (np.diff(matrices["truth"].indptr) > 0))
    subset = np.sort(np.random.default_rng(seed).choice(eligible, min(budget, len(eligible)), replace=False))
    return matrices["fit"], matrices["history"][subset], matrices["truth"][subset], users[subset]


def run_dataset(args, dataset):
    output = args.output_dir / dataset
    output.mkdir(parents=True, exist_ok=True)
    fit_file = "ml20m_fit_train.npz" if dataset == "ml20m" else f"{dataset}_train.npz"
    fit_matrix = sp.load_npz(ROOT / "data" / "npz" / fit_file).tocsr()
    if args.phase == "final":
        protocol = json.loads((output / "predeclared_protocol.json").read_text(encoding="utf-8"))
        validation = json.loads((output / "validation_results.json").read_text(encoding="utf-8"))
        if protocol["original_fit_sha256"] != sha256(ROOT / "data" / "npz" / fit_file):
            raise ValueError("Original fitting data changed since validation")
        if protocol["runner_sha256"] != sha256(Path(__file__)) or protocol["grid"] != parameter_grid():
            raise ValueError("Runner/candidate grid changed since validation; regenerate validation before testing")
        if validation["protocol_sha256"] != sha256(output / "predeclared_protocol.json"):
            raise ValueError("Validation protocol fingerprint mismatch")
        selected = []
        for variant in ("BernoulliNB", "MultinomialNB"):
            candidates = [row for row in validation["rows"] if row["config"]["variant"] == variant]
            best = max(candidates, key=lambda row: (row["means"]["R@20"], row["means"]["N@20"], -row["grid_index"]))
            frozen = json.loads((output / f"{variant}_selected.json").read_text(encoding="utf-8"))
            if frozen["config"] != best["config"] or frozen["grid_index"] != best["grid_index"]:
                raise ValueError("Frozen selection differs from the declared validation criterion")
            selected.append(frozen["config"])
        return run_final(args, dataset, fit_matrix, selected)
    if dataset == "ml20m":
        val_graph, val_history, val_truth, val_users = ml_validation(fit_matrix, args.ml_validation_split, args.seed, args.validation_users)
        validation_protocol = "10000 validation user rows excluded entirely from fitting graph; deterministic subset scored with 80/20 history/holdout"
    else:
        val_graph, val_history, val_truth, val_users = fit_only_validation(fit_matrix, args.seed, args.validation_users)
        validation_protocol = "Fit-only 20% edge holdout among deterministic sampled eligible users; held-out edges excluded from fitting graph"
    grid = parameter_grid()
    dump(output / "predeclared_protocol.json", {"dataset": dataset, "seed": args.seed, "validation_protocol": validation_protocol,
        "validation_users": len(val_users), "validation_user_ids": val_users.tolist(), "grid": grid,
        "candidate_origins": parameter_origins(), "runner_sha256": sha256(Path(__file__)),
        "selection": "Max validation Recall@20, then validation NDCG@20, then first grid index; each distribution selected separately",
        "test_used_for_selection": False, "no_pruning": True, "candidate_column_block": args.item_block,
        "shared_ml_validation_split": str(args.ml_validation_split) if dataset == "ml20m" else None,
        "original_fit_sha256": sha256(ROOT / "data" / "npz" / fit_file),
        "source_commit": json.loads((SOURCE / "source_manifest.json").read_text())["sha"],
        "limitation": "Bounded 30-point grid plus six fixed author-selected transfer candidates, not the paper's exhaustive multi-day search; one 2026 preprint, two distribution variants. AmazonBooks/MIND/ML25M source parameters are not locally optimal claims."})
    sp.save_npz(output / "validation_history.npz", val_history)
    sp.save_npz(output / "validation_groundtruth.npz", val_truth)
    validation_fit = prepare_fit(val_graph)
    results, seconds = evaluate_configs(validation_fit, val_history, val_truth, grid, args.item_block, f"{dataset} validation")
    selected = []
    validation_rows = []
    for index, result in enumerate(results):
        validation_rows.append({"grid_index": index, "config": result["config"], "means": dict(zip(("R@10", "N@10", "R@20", "N@20"), result["means"]))})
    for variant in ("BernoulliNB", "MultinomialNB"):
        candidates = [(index, result) for index, result in enumerate(results) if result["config"]["variant"] == variant]
        best_index, best = max(candidates, key=lambda pair: (pair[1]["means"][2], pair[1]["means"][3], -pair[0]))
        selected.append(best["config"])
        dump(output / f"{variant}_selected.json", {"grid_index": best_index, "config": best["config"], "validation_means": best["means"]})
    dump(output / "validation_results.json", {"rows": validation_rows, "shared_seconds": seconds,
         "protocol_sha256": sha256(output / "predeclared_protocol.json")})
    del results, validation_fit, val_graph, val_history, val_truth
    gc.collect()
    if args.phase == "validation":
        print(json.dumps({"dataset": dataset, "status": "validation_complete", "selected": selected}), flush=True)
        return
    return run_final(args, dataset, fit_matrix, selected)


def run_final(args, dataset, fit_matrix, selected):
    output = args.output_dir / dataset
    if (output / "summary.json").exists():
        raise FileExistsError("Final result already exists; refusing an accidental repeated original-test evaluation")
    # First access to the original test histories and labels occurs after selection is frozen.
    _, test_history, test_truth = load_dataset(dataset, str(ROOT / "data" / "npz"))
    final_fit = prepare_fit(fit_matrix)
    final, seconds = evaluate_configs(final_fit, test_history, test_truth, selected, args.item_block, f"{dataset} final test")
    rows = []
    for result in final:
        name = result["config"]["variant"]
        np.savez_compressed(output / f"{name}_per_user.npz", metrics=result["metrics"], valid_mask=result["valid_mask"], top20=result["top20"])
        row = {"dataset": dataset, "model": name, "paper": "arXiv:2610.34402 (2026 preprint)",
               "n_users": len(result["valid_mask"]), "n_valid_users": int(result["valid_mask"].sum()), "selected_config": result["config"],
               **dict(zip(("R@10", "N@10", "R@20", "N@20"), result["means"]))}
        rows.append(row)
    files = (["ml20m_fit_train.npz", "ml20m_eval_in.npz", "ml20m_eval_gt.npz"] if dataset == "ml20m" else [f"{dataset}_train.npz", f"{dataset}_test.npz"])
    dump(output / "summary.json", {"status": "complete", "rows": rows, "data_sha256": {f: sha256(ROOT / "data" / "npz" / f) for f in files},
         "protocol_sha256": sha256(output / "predeclared_protocol.json"),
         "validation_results_sha256": sha256(output / "validation_results.json"),
         "runner_sha256": sha256(Path(__file__)),
         "shared_final_seconds": seconds, "timing_note": "Shared co-occurrence block construction across two models, not isolated model latency; float64 CPU execution.",
         "ranking": "All candidate items excluding observed history; descending score then ascending item ID; empty-groundtruth users excluded from means."})
    print(json.dumps({"dataset": dataset, "status": "complete", "rows": rows}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--phase", choices=["validation", "final", "all"], default="validation")
    parser.add_argument("--datasets", nargs="+", choices=["lastfm", "gowalla", "yelp2018", "amazon-book", "ml20m"], default=["lastfm", "gowalla", "yelp2018", "amazon-book", "ml20m"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--item-block", type=int, default=128)
    parser.add_argument("--validation-users", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--ml-validation-split", type=Path,
                        default=ROOT / "results" / "ml20m_train_validation_20261124")
    args = parser.parse_args()
    if args.item_block < 1 or args.validation_users < 1:
        raise ValueError("Block and validation budget must be positive")
    args.output_dir.resolve().relative_to(ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    small_check(args.output_dir)
    if not args.small_only:
        for dataset in args.datasets:
            run_dataset(args, dataset)
            gc.collect()


if __name__ == "__main__":
    main()
