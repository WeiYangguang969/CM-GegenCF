"""Independently audit saved baseline-extension rankings, selection and splits.

This script never imports the runner, models, or its evaluation implementation.
It reconstructs metrics directly from ranked item IDs and ground-truth sets.
An all-dataset final audit is written exclusively once all datasets completed;
--dataset is a read-only pre-audit and never writes the final receipt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/cscwd_baseline_extension_20261124'
METRICS = ('R@10', 'N@10', 'R@20', 'N@20')
FAMILIES = ('p3alpha', 'rp3beta', 'chebycf')
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def binary(path):
    matrix = sp.load_npz(path).tocsr()
    require(matrix.has_canonical_format, f'Noncanonical source: {path}')
    require(np.isfinite(matrix.data).all() and np.all(matrix.data == 1),
            f'Nonbinary source: {path}')
    return matrix


def matrix_equal(a, b, label):
    require(a.shape == b.shape and (a != b).nnz == 0, f'Matrix mismatch: {label}')


def matrix_fingerprint(matrix, dtype):
    # Reconstruct the declared canonical matrix identity independently.
    value = sp.csr_matrix(matrix, dtype=dtype, copy=True)
    value.sum_duplicates()
    value.eliminate_zeros()
    value.sort_indices()
    result = hashlib.sha256(str(value.shape).encode('ascii'))
    for array in (value.indptr, value.indices, value.data):
        result.update(np.ascontiguousarray(array).tobytes())
    return result.hexdigest()


def file_names(dataset):
    if dataset == 'ml20m':
        return ('ml20m_fit_train.npz', 'ml20m_eval_in.npz', 'ml20m_eval_gt.npz')
    return (f'{dataset}_train.npz', f'{dataset}_train.npz', f'{dataset}_test.npz')


def check_split(folder, dataset, config, source):
    record = read(folder / 'validation_split.json')
    names = ('validation_fit.npz', 'validation_history.npz',
             'validation_truth.npz', 'validation_user_ids.npy')
    require(set(record['files_sha256']) == set(names), 'Unexpected validation files')
    for name in names:
        require(digest(folder / name) == record['files_sha256'][name],
                f'Validation file hash mismatch: {dataset}/{name}')
    fit, history, truth = [binary(folder / name) for name in names[:3]]
    users = np.load(folder / names[-1], allow_pickle=False)
    require(users.dtype.kind in 'iu' and users.ndim == 1, 'Invalid user-ID vector')
    require(len(users) == config['validation_users'] == record['users'], 'Wrong validation population')
    require(np.all(np.diff(users) > 0), 'Duplicate or unordered validation user IDs')
    require(np.all((users >= 0) & (users < source.shape[0])), 'User IDs out of range')
    require(history.shape == truth.shape == (len(users), source.shape[1]), 'Validation dimensions mismatch')
    require(fit.shape == source.shape, 'Fitting dimensions unexpectedly changed')
    require(history.multiply(truth).nnz == 0, 'Validation history/target overlap')
    matrix_equal(history + truth, source[users], 'history/target reconstruction')
    require(np.all(np.diff(history.indptr) > 0) and np.all(np.diff(truth.indptr) > 0),
            'Empty validation history or targets')

    # Reproduce random choices without invoking make_validation or the runner.
    seed = config['split_seed'] + config['datasets'].index(dataset)
    require(record['seed'] == seed, 'Validation seed mismatch')
    random = np.random.default_rng(seed)
    eligible = np.array([user for user in range(source.shape[0])
                         if source.indptr[user + 1] - source.indptr[user] >= 2])
    expected_users = np.sort(random.choice(eligible, config['validation_users'], replace=False))
    require(np.array_equal(users, expected_users), 'Seed does not reproduce selected users')
    for row, user in enumerate(users):
        items = source.indices[source.indptr[user]:source.indptr[user + 1]]
        count = min(len(items) - 1, max(1, math.floor(config['holdout_fraction'] * len(items))))
        offsets = random.choice(len(items), count, replace=False)
        selected = np.sort(items[offsets])
        actual = truth.indices[truth.indptr[row]:truth.indptr[row + 1]]
        require(np.array_equal(actual, selected), f'Seed target mismatch at user {user}')
    complement = np.setdiff1d(np.arange(source.shape[0]), users)
    matrix_equal(fit[complement], source[complement], 'unchanged nonvalidation users')
    if dataset == 'ml20m':
        require(fit[users].nnz == 0, 'ML validation users leaked into fitting graph')
        require(source.nnz - fit.nnz == source[users].nnz, 'ML fitting-edge removal mismatch')
        require(record['mode'] == 'disjoint-user fold-in', 'ML protocol label mismatch')
    else:
        matrix_equal(fit[users], history, 'shared-user graph/history equality')
        require(source.nnz - fit.nnz == truth.nnz, 'Shared-user edge removal mismatch')
        require(record['mode'] == 'shared-user edge holdout', 'Shared-user protocol label mismatch')
    for key, value in (('fitting_shape', list(fit.shape)), ('fitting_edges', fit.nnz),
                       ('history_edges', history.nnz), ('target_edges', truth.nnz)):
        require(record[key] == value, f'Split metadata differs: {key}')
    return fit, history, truth, users


def check_rankings(folder, row, history, truth, expected_array_name):
    require(row['arrays_file'] == expected_array_name, 'Unexpected score array filename')
    path = folder / expected_array_name
    require(digest(path) == row['arrays_sha256'], f'Ranking array hash mismatch: {path.name}')
    with np.load(path, allow_pickle=False) as arrays:
        require(set(arrays.files) == {'metrics', 'valid_mask', 'top20'}, 'Unexpected ranking array schema')
        saved_metrics = arrays['metrics']
        valid = arrays['valid_mask']
        top = arrays['top20']
    n, n_items = history.shape
    require(saved_metrics.shape == (n, 4), 'Metric dimensions mismatch')
    require(valid.dtype == np.bool_ and valid.shape == (n,), 'Validity mask schema mismatch')
    require(np.array_equal(valid, np.diff(truth.indptr) > 0), 'Empty-target mask differs')
    require(row['n_users'] == n and row['n_valid_users'] == int(valid.sum()), 'User count mismatch')
    require(top.dtype.kind in 'iu' and top.shape == (n, 20), 'Ranking dimensions or type mismatch')
    require(np.isfinite(saved_metrics).all(), 'Nonfinite saved metrics')
    require(np.all((saved_metrics >= 0) & (saved_metrics <= 1 + TOL)), 'Out-of-range metric')
    recomputed = np.zeros((n, 4), dtype=np.float64)
    discounts = [1.0 / math.log2(rank + 1) for rank in range(1, 21)]
    for user in range(n):
        observed = set(history.indices[history.indptr[user]:history.indptr[user + 1]].tolist())
        relevant = set(truth.indices[truth.indptr[user]:truth.indptr[user + 1]].tolist())
        require(not observed.intersection(relevant), f'Observed/target overlap at row {user}')
        expected_count = min(20, n_items - len(observed))
        recommendations = top[user, :expected_count].tolist()
        require(np.all(top[user, expected_count:] == -1), f'Noncanonical padding at row {user}')
        require(all(0 <= item < n_items for item in recommendations), f'Invalid recommended ID at row {user}')
        require(len(set(recommendations)) == expected_count, f'Duplicate recommendation at row {user}')
        require(not observed.intersection(recommendations), f'Observed item recommended at row {user}')
        if not relevant:
            continue
        for cutoff, recall_column, ndcg_column in ((10, 0, 1), (20, 2, 3)):
            hit_ranks = [rank for rank, item in enumerate(recommendations[:cutoff]) if item in relevant]
            recomputed[user, recall_column] = len(hit_ranks) / len(relevant)
            dcg = math.fsum(discounts[rank] for rank in hit_ranks)
            ideal = math.fsum(discounts[:min(cutoff, len(relevant))])
            recomputed[user, ndcg_column] = dcg / ideal
    difference = float(np.max(np.abs(recomputed - saved_metrics), initial=0))
    require(difference <= TOL, f'Saved metrics disagree with independent ranking metrics: {difference}')
    means = {}
    for column, metric in enumerate(METRICS):
        means[metric] = math.fsum(recomputed[valid, column].tolist()) / int(valid.sum())
        require(abs(means[metric] - row['means'][metric]) <= TOL,
                f'Saved mean mismatch: {path.name}/{metric}')
    return {'file': path.name, 'sha256': row['arrays_sha256'],
            'ranked_user_lists_checked': n, 'scalar_metrics_recomputed': n * 4,
            'valid_users': int(valid.sum()), 'valid_empty_history_users':
            int(np.sum((np.diff(history.indptr) == 0) & valid)),
            'max_abs_per_user_metric_error': difference, 'means': means}


def check_candidate(candidate, manifest_candidate):
    for key, value in manifest_candidate.items():
        require(candidate.get(key) == value, f'Candidate configuration changed: {candidate.get("id")}/{key}')


def check_device_checks(checks, label):
    require(bool(checks), f'Missing device checks: {label}')
    for item in checks:
        error, scale = item['max_abs_error'], item['scale']
        require(math.isfinite(error) and math.isfinite(scale) and scale >= 1 and 0 <= error <= 2e-5 * scale,
                f'Failed saved device check: {label}')


def audit_dataset(output, dataset, manifest):
    folder = output / dataset
    require((folder / 'completed.json').is_file(), f'{dataset} is not complete; no audit is written')
    done = read(folder / 'completed.json')
    config = manifest['config']
    fit_name, history_name, truth_name = file_names(dataset)
    for name in set((fit_name, history_name, truth_name)):
        require(digest(ROOT / 'data/npz' / name) == manifest['data_sha256'][name], f'Data hash mismatch: {name}')
        require(done['data_sha256'][name] == manifest['data_sha256'][name], 'Completed data hash mismatch')
    started = read(folder / 'started.json')
    require(started['manifest_sha256'] == digest(output / 'manifest.json'), 'Started manifest differs')
    source = binary(ROOT / 'data/npz' / fit_name)
    validation_fit, validation_history, validation_truth, ids = check_split(folder, dataset, config, source)
    val = read(folder / 'validation.json')
    sel = read(folder / 'selection.json')
    require(sel['selection_uses_only_validation'] is True and sel['benchmark_target_arrays_opened'] is False,
            'Selection protocol declaration differs')
    require(sel['validation_sha256'] == digest(folder / 'validation.json'), 'Selection validation hash differs')
    require(done['selection_sha256'] == digest(folder / 'selection.json'), 'Selection changed after test')
    require(datetime.fromisoformat(manifest['created_utc']) <= datetime.fromisoformat(started['utc'])
            <= datetime.fromisoformat(sel['frozen_utc']) <= datetime.fromisoformat(done['completed_utc']),
            'Inconsistent protocol/selection/completion timestamps')
    expected_candidates = {row['id']: row for row in manifest['candidates'][dataset]}
    rows = {row['id']: row for row in val['rows']}
    require(len(rows) == len(val['rows']) == 27 and set(rows) == set(expected_candidates), 'Validation candidate set differs')
    require(set(sel['winners']) == set(FAMILIES), 'Winner family set differs')
    validation_checks = {}
    for identity, row in rows.items():
        check_candidate(row, expected_candidates[identity])
        validation_checks[identity] = check_rankings(folder, row, validation_history, validation_truth,
                                                    'validation_' + identity + '.npz')
    winners = {}
    for family in FAMILIES:
        family_rows = [row for row in rows.values() if row['family'] == family]
        require(len(family_rows) == 9, 'Candidate budget differs from nine per family')
        # Re-select from independently recomputed means, not saved ranking order.
        ordered = sorted(family_rows, key=lambda row: (
            -validation_checks[row['id']]['means']['N@20'],
            -validation_checks[row['id']]['means']['R@20'], row['id']))
        winner = ordered[0]
        require(sel['winners'][family] == winner, f'Validation winner differs: {dataset}/{family}')
        winners[family] = winner['id']
    cheby_validation = val['cheby_fit_metadata']
    require(cheby_validation['graph_sha256'] == matrix_fingerprint(validation_fit, np.float32),
            'Cheby validation graph fingerprint differs')
    require(cheby_validation['eta'] == config['chebycf'][dataset]['eta'], 'Cheby validation rank changed')
    check_device_checks(val['device_checks'], dataset + '/validation')
    del validation_fit, validation_history, validation_truth

    history = source if dataset != 'ml20m' else binary(ROOT / 'data/npz' / history_name)
    truth = binary(ROOT / 'data/npz' / truth_name)
    require(history.shape == truth.shape and history.shape[1] == source.shape[1], 'Test dimensions differ')
    require(history.multiply(truth).nnz == 0, 'Benchmark history/target overlap')
    require(done['fit_shape'] == list(source.shape) and done['benchmark_users'] == history.shape[0]
            and done['benchmark_valid_users'] == int(np.sum(np.diff(truth.indptr) > 0)), 'Completed benchmark sizes differ')
    test_rows = {row['family']: row for row in done['test_rows']}
    require(len(done['test_rows']) == 3 and set(test_rows) == set(FAMILIES), 'Completed family set differs')
    test_checks = {}
    for family, row in test_rows.items():
        require(row['dataset'] == dataset and row['selected_candidate'] == sel['winners'][family],
                'Test config differs from frozen winner')
        require(read(folder / ('test_' + family + '.json')) == row, 'Completed and per-family records differ')
        test_checks[family] = check_rankings(folder, row, history, truth, 'test_' + family + '.npz')
        model_info = row['metadata']['fitted_cpu_representation'] if family == 'chebycf' else row['metadata']
        dtype = np.float32 if family == 'chebycf' else np.float64
        require(model_info['graph_sha256'] == matrix_fingerprint(source, dtype), 'Final refit graph fingerprint differs')
        if family == 'chebycf':
            for key in ('K', 'seed', 'eta', 'beta'):
                require(model_info[key] == sel['winners'][family][key], 'Cheby refit configuration differs')
            actual_scoring = row['metadata']['scoring_device']
            for key in ('K', 'seed', 'eta', 'beta', 'phi', 'alpha'):
                require(actual_scoring[key] == sel['winners'][family][key], 'Cheby scoring parameter differs')
            require(actual_scoring['graph_sha256'] == model_info['graph_sha256'], 'Cheby device graph differs')
            require(actual_scoring['actual_ideal_rank'] == sel['winners'][family]['eta'], 'Cheby device rank reduced')
            require(actual_scoring['copied_from_fitted_cpu_reference'] is True
                    and actual_scoring['automatic_device_fallback'] is False,
                    'Cheby device representation or execution differs')
            check_device_checks(row['metadata']['device_checks'], dataset + '/test')
        else:
            for key in ('alpha', 'beta'):
                require(model_info[key] == sel['winners'][family][key], 'Random-walk refit parameter differs')
    all_checks = list(validation_checks.values()) + list(test_checks.values())
    return {'status': 'passed', 'selection_ids': winners, 'validation_users': len(ids),
            'benchmark_users': history.shape[0], 'benchmark_valid_users': int(np.sum(np.diff(truth.indptr) > 0)),
            'ranked_user_lists_checked': sum(row['ranked_user_lists_checked'] for row in all_checks),
            'scalar_metrics_recomputed': sum(row['scalar_metrics_recomputed'] for row in all_checks),
            'max_abs_per_user_metric_error': max(row['max_abs_per_user_metric_error'] for row in all_checks),
            'validation': validation_checks, 'test': test_checks,
            'selection_sha256': digest(folder / 'selection.json'), 'completion_sha256': digest(folder / 'completed.json'),
            'split_reconstruction_and_seed_reproduction': True, 'final_refit_fingerprint_verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--dataset', choices=['lastfm', 'gowalla', 'yelp2018', 'amazon-book', 'ml20m'])
    args = parser.parse_args()
    output = args.output.resolve()
    final_path = output / 'independent_audit.json'
    if not args.dataset:
        require(not final_path.exists(), 'Final audit already exists; refusing to overwrite')
    manifest = read(output / 'manifest.json')
    config = manifest['config']
    require(config['selection'] == ['N@20 descending', 'R@20 descending', 'candidate_id ascending'],
            'Unknown selection convention')
    require(manifest['test_target_arrays_opened'] is False, 'Preparation declaration differs')
    source_checks = {}
    for relative, expected in manifest['sources'].items():
        require(digest(ROOT / relative) == expected, 'Current frozen source changed: ' + relative)
        require(digest(output / 'sources' / relative) == expected, 'Snapshot source changed: ' + relative)
        source_checks[relative] = expected
    datasets = [args.dataset] if args.dataset else config['datasets']
    for dataset in datasets:
        require((output / dataset / 'completed.json').is_file(), 'All requested datasets must finish before audit')
    results = {}
    for dataset in datasets:
        results[dataset] = audit_dataset(output, dataset, manifest)
        entry = results[dataset]
        print(json.dumps({'dataset': dataset, 'status': entry['status'],
                          'ranked_user_lists_checked': entry['ranked_user_lists_checked'],
                          'max_abs_per_user_metric_error': entry['max_abs_per_user_metric_error'],
                          'selection_ids': entry['selection_ids']}), flush=True)
    summary_checked = False
    if not args.dataset and (output / 'summary.json').is_file():
        summary = read(output / 'summary.json')
        require(summary['all_datasets_complete'] is True and summary['manifest_sha256'] == digest(output / 'manifest.json'),
                'Summary manifest differs')
        lookup = {(row['dataset'], row['family']): row for row in summary['rows']}
        require(len(lookup) == len(summary['rows']) == 3 * len(datasets), 'Summary row set differs')
        for dataset, result in results.items():
            for family in FAMILIES:
                row = lookup[(dataset, family)]
                require(row['candidate_id'] == result['selection_ids'][family], 'Summary winner differs')
                require(row['n_valid_users'] == result['test'][family]['valid_users'], 'Summary user count differs')
                for metric in METRICS:
                    require(abs(row[metric] - result['test'][family]['means'][metric]) <= TOL, 'Summary metric differs')
        summary_checked = True
    receipt = {
        'status': 'passed_independent_saved_rankings_split_selection_and_provenance_audit',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'read_only_single_dataset' if args.dataset else 'final_all_datasets',
        'manifest_sha256': digest(output / 'manifest.json'),
        'auditor_sha256': digest(Path(__file__)),
        'frozen_current_and_snapshot_sources_verified': source_checks,
        'ranked_user_lists_checked': sum(row['ranked_user_lists_checked'] for row in results.values()),
        'scalar_metrics_recomputed': sum(row['scalar_metrics_recomputed'] for row in results.values()),
        'max_abs_per_user_metric_error': max(row['max_abs_per_user_metric_error'] for row in results.values()),
        'summary_checked': summary_checked,
        'scope': 'Recomputed metrics from saved item-ID rankings; verified hashes, seeds, partitions, selection and final graph identity. This does not regenerate model scores or independently verify score ordering, nor establish blind experimental design or equal historical search budgets.',
        'datasets': results,
    }
    if not args.dataset:
        with final_path.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({'final_audit': str(final_path),
                          'ranked_user_lists_checked': receipt['ranked_user_lists_checked'],
                          'scalar_metrics_recomputed': receipt['scalar_metrics_recomputed']}), flush=True)
    else:
        print(json.dumps({'read_only': True, 'final_audit_written': False,
                          'ranked_user_lists_checked': receipt['ranked_user_lists_checked']}), flush=True)


if __name__ == '__main__':
    main()
