"""Bounded exploratory redesign: tune, freeze both datasets, confirm once.

Only existing training-derived validation splits are read. This does not produce
new benchmark test results or establish novelty. Raw per-user results are kept.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy import stats
import yaml
from experiments.paper_protocol import load_split, evaluate_model, bootstrap_delta, holm, METRIC_NAMES
from models.structural_correction import StructuralCorrection
from models.chebycf_reference import ChebyCFReference
from models.proposed_model import CMGegenCF

CONFIG = ROOT / 'configs/structural_redesign.json'
SOURCES = ['scripts/run_structural_redesign.py', 'configs/structural_redesign.json',
    'configs/proposed_model.yaml', 'models/structural_correction.py',
    'models/chebycf_reference.py', 'models/proposed_model.py',
    'models/mathematical_modules.py', 'models/fast_kernels.c',
    'trainers/optimizer.py', 'experiments/paper_protocol.py']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def hashes():
    paths = [ROOT / name for name in SOURCES]
    paths += [p for p in (ROOT / 'models').glob('libfast_kernels.*')
              if p.suffix in ('.dll', '.so', '.dylib')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def now():
    return datetime.now(timezone.utc).isoformat()


def split_path(cfg, dataset):
    return ROOT / cfg['split_root'] / f"{dataset}_seed{cfg['split_seed']}"


def partition(n, tune, confirm, seed):
    if min(tune, confirm) < 1 or tune + confirm > n:
        raise ValueError('Insufficient validation users for disjoint partitions')
    rows = np.random.default_rng(seed).permutation(n)
    return np.sort(rows[:tune]), np.sort(rows[tune:tune + confirm])


def prepare(output):
    cfg = read(CONFIG)
    manifest = {'created_utc': now(), 'sources': hashes(), 'config': cfg, 'datasets': {}}
    for i, dataset in enumerate(cfg['datasets']):
        fit, history, truth, source = load_split(split_path(cfg, dataset))
        tune, confirm = partition(history.shape[0], cfg['tuning_users'], cfg['confirmation_users'],
                                  cfg['partition_seed'] + i)
        users = np.asarray(source['row_mapping']['evaluation_source_user_ids'])
        path = output / dataset / 'partition.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            np.savez_compressed(stream, tune_rows=tune, confirm_rows=confirm,
                                tune_user_ids=users[tune], confirm_user_ids=users[confirm])
        manifest['datasets'][dataset] = {
            'partition_sha256': digest(path),
            'split_manifest_sha256': digest(split_path(cfg, dataset) / 'manifest.json'),
            'fit_sha256': source['split_fit_sha256'], 'fit_shape': list(fit.shape),
            'fit_nnz': fit.nnz, 'tune_users': len(tune), 'confirm_users': len(confirm)}
        del fit, history, truth
    manifest['scope'] = ('All split files are loaded for integrity checking, but selection metrics use only tuning rows. '
                         'Confirmation users are disjoint; historical benchmarks informed design. No original test files.')
    write(output / 'manifest.json', manifest)
    print('PREPARED', flush=True)


def verified(output):
    manifest = read(output / 'manifest.json')
    if hashes() != manifest['sources']:
        raise ValueError('Frozen source hashes changed; refusing to mix versions')
    for dataset, entry in manifest['datasets'].items():
        if digest(output / dataset / 'partition.npz') != entry['partition_sha256']:
            raise ValueError('Partition changed')
        if digest(split_path(manifest['config'], dataset) / 'manifest.json') != entry['split_manifest_sha256']:
            raise ValueError('Split manifest changed')
    return manifest


def grid(cfg, dataset):
    rows = []
    for family, mode in cfg['structural_families'].items():
        for i, beta in enumerate(cfg['structural_grid']['beta']):
            for j, alpha in enumerate(cfg['structural_grid']['spectral_weight']):
                rows.append(dict(id=f'{family}_b{i}_a{j}', family=family, kind='structural',
                                 **mode, beta=beta, spectral_weight=alpha))
    cheby = cfg['chebycf']
    for i, multiplier in enumerate(cheby['phi_multipliers']):
        for j, alpha in enumerate(cheby['alpha']):
            rows.append(dict(id=f'chebycf_p{i}_a{j}', family='chebycf', kind='chebycf',
                phi=cheby['phi'][dataset] * multiplier, alpha=alpha))
    return rows


def choose(rows, means):
    """No confirmation arguments: N20, R20, then candidate ID only."""
    winners = {}
    for family in sorted({r['family'] for r in rows}):
        indices = [i for i, row in enumerate(rows) if row['family'] == family]
        best = min(indices, key=lambda i: (-means[i, 3], -means[i, 2], rows[i]['id']))
        winners[family] = dict(rows[best], tuning_means=dict(zip(METRIC_NAMES, means[best].tolist())))
    return winners


def boundary(row, cfg, dataset):
    if row['kind'] == 'structural':
        dimensions = {'beta': cfg['structural_grid']['beta'],
                      'spectral_weight': cfg['structural_grid']['spectral_weight']}
    else:
        dimensions = {'phi': [cfg['chebycf']['phi'][dataset] * x for x in cfg['chebycf']['phi_multipliers']],
                      'alpha': cfg['chebycf']['alpha']}
    return {key: bool(row[key] in (min(values), max(values))) for key, values in dimensions.items()}


class FixedScores:
    def __init__(self, scores):
        self.scores = scores

    def predict_batch(self, history):
        return self.scores


def evaluate_candidates(fit, history, truth, rows, cfg, dataset, stage):
    config = dict(yaml.safe_load((ROOT / 'configs/proposed_model.yaml').read_text())['datasets'][dataset])
    config.pop('batch_size', None)
    begin = time.perf_counter()
    print(dataset, stage, 'fitting structural rank 48', flush=True)
    structural = StructuralCorrection(config).fit(fit)
    structural_fit = time.perf_counter() - begin
    cheby_cfg = cfg['chebycf']
    print(dataset, stage, 'fitting ChebyCF rank', cheby_cfg['eta'], flush=True)
    cheby = ChebyCFReference(K=cheby_cfg['K'], phi=cheby_cfg['phi'][dataset], eta=cheby_cfg['eta'],
        beta=cheby_cfg['beta'][dataset], alpha=.2, seed=cheby_cfg['seed']).fit(fit)
    full = None
    full_fit = 0.
    if any(r['kind'] == 'historical' for r in rows):
        print(dataset, stage, 'fitting historical full reference', flush=True)
        begin = time.perf_counter()
        full = CMGegenCF(**config).fit(fit)
        full_fit = time.perf_counter() - begin
    n = history.shape[0]
    metrics = np.empty((len(rows), n, 4), dtype=np.float64)
    top20 = np.empty((len(rows), n, 20), dtype=np.int32)
    timings = {'structural_fit_seconds': structural_fit, 'chebycf_fit_seconds': cheby.fit_seconds,
               'historical_fit_seconds': full_fit, 'shared_structural_components_seconds': 0.,
               'shared_chebycf_components_seconds': 0., 'historical_prediction_seconds': 0.,
               'combination_and_metrics_seconds': 0., 'scope': 'Shared batch computation; not isolated per-model efficiency'}
    norm_sums = {key: 0. for key in ['base', 'spectral', 'nb', 'nb_perp', 'ordinary', 'ordinary_perp', 'echo', 'echo_perp']}
    phis = sorted({r['phi'] for r in rows if r['kind'] == 'chebycf'})
    batch = cfg['batch_size']
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        h, t = history[start:stop], truth[start:stop]
        begin = time.perf_counter()
        parts = structural.components(h)
        timings['shared_structural_components_seconds'] += time.perf_counter() - begin
        for key in norm_sums:
            norm_sums[key] += float(np.square(parts[key]).sum())
        begin = time.perf_counter()
        cheby_parts = cheby.components(h, phis)
        timings['shared_chebycf_components_seconds'] += time.perf_counter() - begin
        full_scores = None
        if full is not None:
            begin = time.perf_counter()
            full_scores = full.predict_batch(h)
            timings['historical_prediction_seconds'] += time.perf_counter() - begin
        begin = time.perf_counter()
        for i, row in enumerate(rows):
            if row['kind'] == 'structural':
                scores = structural.combine(parts, row['mode'], row['deflate'], row['beta'], row['spectral_weight'])
            elif row['kind'] == 'chebycf':
                scores = cheby_parts['polynomial'][row['phi']] + row['alpha'] * cheby_parts['ideal']
            else:
                scores = full_scores
            result = evaluate_model(FixedScores(scores), h, t, batch_size=stop - start)
            if not result['valid_mask'].all():
                raise ValueError('Prepared users unexpectedly have empty truth')
            metrics[i, start:stop] = result['metrics']
            top20[i, start:stop] = result['top20']
        timings['combination_and_metrics_seconds'] += time.perf_counter() - begin
        if start == 0 or stop % 256 == 0 or stop == n:
            print(dataset, stage, f'{stop}/{n}', flush=True)
        del parts, cheby_parts, scores, full_scores
    norms = {key: float(np.sqrt(value / max(norm_sums['base'], 1e-300))) for key, value in norm_sums.items()}
    metadata = {'timings': timings, 'unweighted_component_norm_over_base': norms,
                'retained_span_energy_fraction': {key: 1 - norm_sums[key + '_perp'] / max(norm_sums[key], 1e-300)
                                                  for key in ['nb', 'ordinary', 'echo']},
                'structural': structural.metadata(), 'chebycf': cheby.metadata()}
    return metrics, top20, metadata


def run(output, dataset, stage):
    manifest = verified(output)
    cfg = manifest['config']
    if dataset not in cfg['datasets']:
        raise ValueError('Dataset is outside the frozen protocol')
    directory = output / dataset / stage
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'result.json').exists():
        old = read(directory / 'result.json')
        if digest(directory / 'per_user.npz') != old['per_user_sha256']:
            raise ValueError('Completed results changed')
        print(dataset, stage, 'already complete; verified', flush=True)
        return
    selection = None
    if stage == 'tune':
        if (output / 'selection.json').exists():
            raise ValueError('Cannot tune after selection is frozen')
        rows = grid(cfg, dataset)
    else:
        selection = read(output / 'selection.json')
        if selection['manifest_sha256'] != digest(output / 'manifest.json'):
            raise ValueError('Selection belongs to another manifest')
        for ds, entry in selection['tuning'].items():
            if digest(output / ds / 'tune/result.json') != entry['result_sha256']:
                raise ValueError('Tuning records changed after freezing')
        rows = selection['confirmation_rows'][dataset]
    write(directory / 'started.json', {'started_utc': now(), 'manifest_sha256': digest(output / 'manifest.json'),
        'selection_sha256': digest(output / 'selection.json') if selection else None})
    fit, history, truth, _ = load_split(split_path(cfg, dataset))
    with np.load(output / dataset / 'partition.npz', allow_pickle=False) as p:
        indices = p[stage + '_rows'].copy()
        users = p[stage + '_user_ids'].copy()
    history, truth = history[indices], truth[indices]
    metrics, top20, metadata = evaluate_candidates(fit, history, truth, rows, cfg, dataset, stage)
    with (directory / 'per_user.npz').open('xb') as stream:
        np.savez_compressed(stream, metrics=metrics, top20=top20, rows=indices, user_ids=users,
                            candidate_ids=np.asarray([r['id'] for r in rows]))
    means = metrics.mean(axis=1)
    result = {'completed_utc': now(), 'dataset': dataset, 'stage': stage, 'n_users': len(users),
              'candidates': rows, 'means': means.tolist(), 'metric_names': list(METRIC_NAMES),
              'per_user_sha256': digest(directory / 'per_user.npz'), **metadata}
    if stage == 'tune':
        result['winners'] = choose(rows, means)
        for winner in result['winners'].values():
            winner['grid_boundary'] = boundary(winner, cfg, dataset)
    pd.DataFrame([{'id': r['id'], 'family': r['family'], **dict(zip(METRIC_NAMES, m))}
                  for r, m in zip(rows, means)]).to_csv(directory / 'means.csv', index=False)
    write(directory / 'result.json', result)
    print(dataset, stage, 'COMPLETE', flush=True)


def freeze(output):
    manifest = verified(output)
    cfg = manifest['config']
    selection = {'frozen_utc': now(), 'manifest_sha256': digest(output / 'manifest.json'),
                 'tuning': {}, 'confirmation_rows': {}}
    for dataset in cfg['datasets']:
        path = output / dataset / 'tune/result.json'
        tuned = read(path)
        if digest(path.parent / 'per_user.npz') != tuned['per_user_sha256']:
            raise ValueError('Tuning arrays changed')
        selection['tuning'][dataset] = {'result_sha256': digest(path), 'winners': tuned['winners']}
        winners = tuned['winners']
        rows = [dict(row, id=family) for family, row in winners.items()]
        primary = winners[cfg['primary_family']]
        for family in cfg['confirmation']['same_weight_controls']:
            mode = 'ordinary' if family.startswith('ordinary') else 'nb'
            rows.append(dict(id=family, family=family, kind='structural', mode=mode,
                deflate=(mode == 'ordinary'), beta=primary['beta'], spectral_weight=primary['spectral_weight']))
        norms = tuned['unweighted_component_norm_over_base']
        scale = norms['nb_perp'] / max(norms['nb'], 1e-300)
        rows.append(dict(id='nb_norm_matched', family='nb_norm_matched', kind='structural',
            mode='nb', deflate=False, beta=primary['beta'] * scale,
            spectral_weight=primary['spectral_weight'], norm_ratio_from_tuning=scale))
        rows.append(dict(id='historical_full', family='historical_full', kind='historical'))
        selection['confirmation_rows'][dataset] = rows
    write(output / 'selection.json', selection)
    print('BOTH DATASET SELECTIONS FROZEN', flush=True)


def summarize(output):
    manifest = verified(output)
    cfg = manifest['config']
    selection = read(output / 'selection.json')
    if selection['manifest_sha256'] != digest(output / 'manifest.json'):
        raise ValueError('Selection manifest changed')
    means, comparisons, exploratory = [], [], []
    for di, dataset in enumerate(cfg['datasets']):
        directory = output / dataset / 'confirm'
        result = read(directory / 'result.json')
        if (read(directory / 'started.json')['selection_sha256'] != digest(output / 'selection.json')
                or digest(output / dataset / 'tune/result.json') != selection['tuning'][dataset]['result_sha256']
                or result['candidates'] != selection['confirmation_rows'][dataset]):
            raise ValueError('Confirmation selection chain changed')
        if digest(directory / 'per_user.npz') != result['per_user_sha256']:
            raise ValueError('Confirmation arrays changed')
        with np.load(directory / 'per_user.npz', allow_pickle=False) as raw:
            metrics = raw['metrics']
            ids = raw['candidate_ids'].tolist()
        means.extend({'dataset': dataset, 'model': name, **dict(zip(METRIC_NAMES, values.mean(axis=0)))}
                     for name, values in zip(ids, metrics))
        primary_pairs = cfg['confirmation']['primary_pairs']
        extra_pairs = [('nb_deflated', x) for x in ['chebycf', 'historical_full',
                        'nb_at_primary_weights', 'ordinary_deflated_at_primary_weights', 'nb_norm_matched']]
        for pi, (a, b) in enumerate(primary_pairs + extra_pairs):
            av, bv = metrics[ids.index(a), :, 3], metrics[ids.index(b), :, 3]
            delta = av - bv
            p = float(stats.ttest_rel(av, bv).pvalue) if np.std(delta) > 0 else (1. if np.all(delta == 0) else 0.)
            row = {'dataset': dataset, 'a': a, 'b': b, 'metric': 'N@20', 'paired_t_p': p,
                'relative_delta_percent': float(100 * delta.mean() / bv.mean()),
                **bootstrap_delta(av, bv, seed=cfg['partition_seed'] + 10 * di + pi,
                                   n_boot=cfg['confirmation']['bootstrap_samples'])}
            (comparisons if pi < len(primary_pairs) else exploratory).append(row)
    if len(comparisons) != cfg['confirmation']['holm_family_size']:
        raise ValueError('Primary hypothesis family changed')
    for row, p in zip(comparisons, holm([r['paired_t_p'] for r in comparisons])):
        row['holm_p'] = float(p)
        row['positive_and_significant'] = bool(row['mean_delta'] > 0 and p < .05)
    for row, p in zip(exploratory, holm([r['paired_t_p'] for r in exploratory])):
        row['exploratory_holm_p'] = float(p)
    pd.DataFrame(means).to_csv(output / 'confirmation_results.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output / 'primary_comparisons.csv', index=False)
    pd.DataFrame(exploratory).to_csv(output / 'exploratory_comparisons.csv', index=False)
    write(output / 'summary.json', {'completed_utc': now(), 'means': means, 'primary': comparisons,
        'exploratory': exploratory, 'interpretation': 'Disjoint training-validation users; not a final benchmark test. '
        'Echo arms are exploratory. Nine candidates per family is bounded tuning, not equal compute or guaranteed sufficient tuning.'})
    print(pd.DataFrame(means).to_string(index=False), flush=True)
    print(pd.DataFrame(comparisons).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'tune', 'freeze', 'confirm', 'summarize'])
    parser.add_argument('--dataset')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/redesign_20261124')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output)
    elif args.stage in ('tune', 'confirm'):
        run(args.output, args.dataset, args.stage)
    elif args.stage == 'freeze':
        freeze(args.output)
    else:
        summarize(args.output)


if __name__ == '__main__':
    main()
