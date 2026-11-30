"""Fixed-configuration mechanism study around the unchanged complete CM score.

Prepare reserves users disjoint from the completed redesign study. This runner
does not tune parameters or access original benchmark tests. All variants and
testing families are declared in configs/original_design_study.json.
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
import scipy
from scipy import stats
import yaml
from experiments.paper_protocol import load_split, evaluate_model, bootstrap_delta, holm, METRIC_NAMES
from experiments.original_mechanism import OriginalMechanism
from experiments.localization_certificate import LocalizationCertificate, score_intervals, certify_topk

CONFIG = ROOT / 'configs/original_design_study.json'
SOURCES = ['scripts/run_original_design_study.py', 'configs/original_design_study.json',
    'experiments/original_mechanism.py', 'experiments/localization_certificate.py',
    'experiments/paper_protocol.py', 'models/proposed_model.py', 'models/mathematical_modules.py',
    'models/fast_kernels.c', 'models/structural_correction.py', 'trainers/optimizer.py', 'configs/proposed_model.yaml', 'data/split.py']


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


def sources():
    paths = [ROOT / name for name in SOURCES]
    paths += [p for p in (ROOT / 'models').glob('libfast_kernels.*') if p.suffix in ('.dll', '.so', '.dylib')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def now():
    return datetime.now(timezone.utc).isoformat()


def split_path(cfg, dataset):
    return ROOT / cfg['split_root'] / f"{dataset}_seed{cfg['split_seed']}"


def reserve_rows(n, excluded, size, seed, certificate_users):
    pool = np.setdiff1d(np.arange(n), np.asarray(excluded))
    if len(pool) < size or not 0 < certificate_users <= size:
        raise ValueError('Insufficient unused users')
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(pool, size, replace=False))
    positions = np.sort(rng.choice(size, certificate_users, replace=False))
    return rows, positions


def prepare(output):
    cfg = read(CONFIG)
    original_manifest = read(ROOT / cfg['exclude_prior_partitions'] / 'manifest.json')
    manifest = {'created_utc': now(), 'config': cfg, 'sources': sources(), 'datasets': {},
                'environment': {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__}}
    for i, dataset in enumerate(cfg['datasets']):
        fit, history, truth, split = load_split(split_path(cfg, dataset))
        old_path = ROOT / cfg['exclude_prior_partitions'] / dataset / 'partition.npz'
        if digest(split_path(cfg, dataset) / 'manifest.json') != original_manifest['datasets'][dataset]['split_manifest_sha256']:
            raise ValueError('Previous user row indices belong to another split')
        if digest(old_path) != original_manifest['datasets'][dataset]['partition_sha256']:
            raise ValueError('Previous user partitions changed')
        with np.load(old_path, allow_pickle=False) as old:
            excluded = np.union1d(old['tune_rows'], old['confirm_rows'])
        rows, cert = reserve_rows(history.shape[0], excluded, cfg['evaluation_users'],
                                  cfg['selection_seed'] + i, cfg['certificate_users'])
        users = np.asarray(split['row_mapping']['evaluation_source_user_ids'])
        path = output / dataset / 'partition.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            np.savez_compressed(stream, rows=rows, user_ids=users[rows], excluded_rows=excluded,
                                certificate_positions=cert)
        manifest['datasets'][dataset] = {'partition_sha256': digest(path),
            'excluded_partition_path': str(old_path), 'excluded_partition_sha256': digest(old_path),
            'split_manifest_sha256': digest(split_path(cfg, dataset) / 'manifest.json'),
            'fit_sha256': split['split_fit_sha256'], 'users': len(rows), 'certificate_users': len(cert)}
        del fit, history, truth
    write(output / 'manifest.json', manifest)
    # Byte copies preserve the exact runnable sources for subsequent research.
    for rel, expected in manifest['sources'].items():
        destination = output / 'sources' / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = (ROOT / rel).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('Source changed during reservation')
        with destination.open('xb') as stream:
            stream.write(payload)
    print('PREPARED UNUSED USERS AND FROZEN SOURCES', flush=True)


def verified(output):
    manifest = read(output / 'manifest.json')
    if sources() != manifest['sources']:
        raise ValueError('Frozen source files changed')
    for dataset, entry in manifest['datasets'].items():
        if digest(output / dataset / 'partition.npz') != entry['partition_sha256']:
            raise ValueError('New population changed')
        if digest(entry['excluded_partition_path']) != entry['excluded_partition_sha256']:
            raise ValueError('Previous population changed')
        if digest(split_path(manifest['config'], dataset) / 'manifest.json') != entry['split_manifest_sha256']:
            raise ValueError('Training-derived split changed')
    return manifest


class FixedScores:
    def __init__(self, scores):
        self.scores = scores

    def predict_batch(self, history):
        return self.scores


def certificate_batch(adapter, parts, scores, take, cfg):
    if not hasattr(adapter, '_certificate'):
        adapter._certificate = LocalizationCertificate(adapter.op_data['R_bar'])
    cert = adapter._certificate
    h = parts['history'][take]
    support = adapter.support_mask(parts).toarray()[take].astype(bool)
    start = time.perf_counter()
    native_cavity = parts['raw_cavity'][take]
    cheap = cert.cheap_bound(np.maximum(native_cavity, 0), support, cavity_source='native_FP32_negative_roundoff_clipped_for_diagnostic_only')
    cheap_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prepared = cert.prepare(parts['Xweighted'][take])
    audit = cert.analyze(prepared, support)
    oracle_seconds = time.perf_counter() - start
    scale = adapter.model.w_out.astype(np.float64) / float(adapter.op_data['s_morozov'])**2
    b2, b3, b4 = (parts[key][take] for key in ('b2','b3','b4'))
    original = scores['original'][take]
    eligible = h.toarray() == 0
    k = cfg['certificate']['topk']
    original_rank = certify_topk(original, original, original, k=k, eligible=eligible)['topk']
    exact_tail = audit['exact_tail'] * scale
    native_error = np.max(np.abs(b3 - audit['local_nb'] * scale), axis=1)
    records = [{'threshold': float(cheap['threshold'][i]),
        'native_cavity_negative_roundoff': float(max(0., -native_cavity[i].min())),
        'support_count': int(support[i].sum()), 'native_local_oracle_max_abs_error': float(native_error[i]),
        'exact_tail_l2': float(np.linalg.norm(exact_tail[i])),
        'cheap_bound_l2': float(np.linalg.norm(cheap['threshold_bound'][i] * scale)),
        'propagated_bound_l2': float(np.linalg.norm(audit['propagated_bound'][i] * scale)),
        'cheap_seconds_batch': cheap_seconds, 'oracle_seconds_batch': oracle_seconds,
        'scope': 'Real-arithmetic sufficient conditions with numerical audit, not a floating-point machine certificate',
        'policies': {}} for i in range(len(take))]
    for policy in ('frozen','recompute'):
        target = scores['full_' + policy][take]
        actual = certify_topk(target, target, target, k=k, eligible=eligible)['topk']
        same_set = np.all(np.sort(original_rank,axis=1) == np.sort(actual,axis=1),axis=1)
        same_order = np.all(original_rank == actual,axis=1)
        for name, raw_bound in [('cheap_native', cheap['threshold_bound']),
                                ('propagated_oracle', audit['propagated_bound'])]:
            intervals = score_intervals(original,b2,b3,b4,parts['alpha'][take],
                np.maximum(raw_bound * scale,0),w_local=adapter.config['w2_loc'],w_spectral=adapter.config['w2_spec'],
                degrees=np.asarray(h.sum(axis=1)).ravel(),mean_rho=float(adapter.op_data['mean_rho_fit']),
                mean_log_degree=float(adapter.op_data['mean_log_du_fit']),
                clip_min=adapter.config['sure_clip_min'],clip_max=adapter.config['sure_clip_max'],damping=policy)
            flags = certify_topk(original,intervals['lower'],intervals['upper'],k=k,eligible=eligible)
            violation = np.maximum(np.maximum(intervals['lower']-target,target-intervals['upper']),0)
            tolerance = cfg['certificate']['audit_atol'] + cfg['certificate']['audit_rtol'] * np.abs(target)
            for i, record in enumerate(records):
                record['policies'][policy + '_' + name] = {
                    'interval_max_violation': float(violation[i].max()),
                    'numerical_containment': bool(np.all(violation[i] <= tolerance[i])),
                    'set_certificate': bool(flags['set_preserved'][i]),
                    'order_certificate': bool(flags['order_preserved'][i]),
                    'actual_same_set': bool(same_set[i]), 'actual_same_order': bool(same_order[i]),
                    'false_set_certificate': bool(flags['set_preserved'][i] and not same_set[i]),
                    'false_order_certificate': bool(flags['order_preserved'][i] and not same_order[i]),
                    'set_margin': float(flags['set_margin'][i]) if np.isfinite(flags['set_margin'][i]) else None}
    return records


def run(output, dataset):
    manifest = verified(output)
    cfg = manifest['config']
    if dataset not in cfg['datasets']:
        raise ValueError('Dataset outside the declared study')
    directory = output / dataset
    if (directory / 'result.json').exists():
        load_completed(output, dataset, manifest)
        print(dataset, 'already complete; verified', flush=True)
        return
    write(directory / 'started.json', {'created_utc': now(), 'manifest_sha256': digest(output / 'manifest.json')})
    fit, history, truth, _ = load_split(split_path(cfg, dataset))
    with np.load(directory / 'partition.npz', allow_pickle=False) as p:
        rows, users, cert_positions = p['rows'], p['user_ids'], p['certificate_positions']
    history, truth = history[rows], truth[rows]
    model_cfg = yaml.safe_load((ROOT / 'configs/proposed_model.yaml').read_text())['datasets'][dataset]
    print(dataset, 'fitting unchanged complete model', flush=True)
    start = time.perf_counter()
    adapter = OriginalMechanism(model_cfg).fit(fit)
    fit_seconds = time.perf_counter() - start
    names = list(cfg['variants'])
    metrics = np.empty((len(names), len(rows), 4), dtype=np.float64)
    top20 = np.empty((len(names), len(rows), 20), dtype=np.int32)
    diagnostics = {name: {} for name in names}
    certificates = []
    timing = {'fit_seconds': fit_seconds, 'shared_prepare_seconds': 0., 'variants_and_metrics_seconds': 0.,
              'certificate_seconds': 0., 'scope': 'Shared fit and cached components; not isolated per-model timing'}
    batch = cfg['batch_size']
    native_max_abs_error = 0.
    for begin in range(0, len(rows), batch):
        end = min(begin + batch, len(rows))
        h, t = history[begin:end], truth[begin:end]
        start = time.perf_counter()
        parts = adapter.prepare_batch(h, user_ids=users[begin:end])
        timing['shared_prepare_seconds'] += time.perf_counter() - start
        retained = {}
        start = time.perf_counter()
        for index, name in enumerate(names):
            kwargs = {'damping': 'frozen', **cfg['variants'][name]}
            kwargs['random_seed'] = cfg['random_support_seed']
            score, info = adapter.score_parts(parts, return_diagnostics=True, **kwargs)
            if name == 'original' and begin == 0:
                oracle = adapter.model.predict_batch(h)
                native_max_abs_error = float(np.max(np.abs(score - oracle)))
                if not np.array_equal(score, oracle):
                    raise ValueError('Default experimental adapter changes the historical complete score')
            result = evaluate_model(FixedScores(score), h, t, batch_size=len(users[begin:end]))
            if not result['valid_mask'].all():
                raise ValueError('Unexpected empty ground truth')
            metrics[index, begin:end], top20[index, begin:end] = result['metrics'], result['top20']
            if name in ('original', 'full_frozen', 'full_recompute'):
                retained[name] = score
            for key in ('alpha', 'support_counts', 'support_edge_work', 'local_norm', 'spectral_norm',
                        'norm_match_failed', 'norm_match_scale'):
                if key in info:
                    diagnostics[name].setdefault(key, []).extend(np.asarray(info[key]).reshape(-1).tolist())
        timing['variants_and_metrics_seconds'] += time.perf_counter() - start
        take = cert_positions[(cert_positions >= begin) & (cert_positions < end)] - begin
        if len(take):
            start = time.perf_counter()
            records = certificate_batch(adapter, parts, retained, take, cfg)
            for row, position in zip(records, take):
                row.update(user_id=int(users[begin + position]), evaluation_position=int(begin + position))
            certificates.extend(records)
            timing['certificate_seconds'] += time.perf_counter() - start
        if begin == 0 or end % 256 == 0 or end == len(rows):
            print(dataset, f'{end}/{len(rows)}', flush=True)
        del parts, retained, score
    with (directory / 'per_user.npz').open('xb') as stream:
        np.savez_compressed(stream, metrics=metrics, top20=top20, rows=rows, user_ids=users,
                            variant_ids=np.asarray(names))
    write(directory / 'diagnostics.json', diagnostics)
    write(directory / 'certificates.json', certificates)
    means = metrics.mean(axis=1)
    pd.DataFrame([{'variant': name, **dict(zip(METRIC_NAMES, mean))} for name, mean in zip(names, means)]).to_csv(directory / 'means.csv', index=False)
    write(directory / 'result.json', {'completed_utc': now(), 'dataset': dataset, 'n_users': len(rows),
        'variants': cfg['variants'], 'variant_ids': names, 'metric_names': list(METRIC_NAMES), 'means': means.tolist(),
        'per_user_sha256': digest(directory / 'per_user.npz'), 'diagnostics_sha256': digest(directory / 'diagnostics.json'),
        'certificates_sha256': digest(directory / 'certificates.json'), 'certificate_users': len(certificates),
        'native_default_max_abs_error': native_max_abs_error, 'timings': timing,
        'model_metadata': adapter.metadata()})
    print(dataset, 'COMPLETE', flush=True)


def comparison(delta, dataset, label, seed, n_boot, denominator=None):
    delta = np.asarray(delta)
    p = float(stats.ttest_1samp(delta, 0).pvalue) if np.std(delta) > 0 else (1. if np.all(delta == 0) else 0.)
    row = {'dataset': dataset, 'contrast': label, 'paired_t_p': p,
           **bootstrap_delta(delta, np.zeros_like(delta), seed=seed, n_boot=n_boot)}
    if denominator is not None:
        row['relative_delta_percent'] = float(100 * delta.mean() / denominator)
    return row


def load_completed(output, dataset, manifest):
    directory = output / dataset
    cfg = manifest['config']
    result = read(directory / 'result.json')
    for name, field in [('per_user.npz','per_user_sha256'), ('diagnostics.json','diagnostics_sha256'), ('certificates.json','certificates_sha256')]:
        if digest(directory / name) != result[field]:
            raise ValueError('Result evidence changed')
    if read(directory / 'started.json')['manifest_sha256'] != digest(output / 'manifest.json'):
        raise ValueError('Run manifest changed')
    with np.load(directory / 'partition.npz', allow_pickle=False) as part:
        rows, users, cert_positions = part['rows'], part['user_ids'], part['certificate_positions']
    with np.load(directory / 'per_user.npz', allow_pickle=False) as raw:
        metrics, names = raw['metrics'], raw['variant_ids'].tolist()
        if not np.array_equal(raw['rows'],rows) or not np.array_equal(raw['user_ids'],users):
            raise ValueError('Result user mapping differs from reserved population')
        if raw['top20'].shape != (len(cfg['variants']),len(rows),20):
            raise ValueError('Unexpected Top20 shape')
    if (result['dataset'] != dataset or result['variants'] != cfg['variants'] or result['n_users'] != len(rows)
            or names != list(cfg['variants']) or metrics.shape != (len(names),len(rows),4)
            or not np.isfinite(metrics).all() or not np.array_equal(metrics.mean(axis=1),result['means'])):
        raise ValueError('Means, sample size or variant identity mismatch')
    cert = read(directory / 'certificates.json')
    if (len(cert) != len(cert_positions) or len(cert) != cfg['certificate_users']
            or [r['evaluation_position'] for r in cert] != cert_positions.tolist()
            or [r['user_id'] for r in cert] != users[cert_positions].tolist()):
        raise ValueError('Certificate population differs from reservation')
    return result, metrics, names, cert


def summarize(output):
    manifest = verified(output)
    cfg = manifest['config']
    means, families, cert_summary = [], {key: [] for key in ('primary', 'secondary', 'exploratory')}, []
    for di, dataset in enumerate(cfg['datasets']):
        directory = output / dataset
        result, metrics, names, cert = load_completed(output,dataset,manifest)
        values = {name: metrics[i,:,3] for i, name in enumerate(names)}
        means.extend({'dataset': dataset, 'variant': name, **dict(zip(METRIC_NAMES, mean))}
                     for name, mean in zip(names, metrics.mean(axis=1)))
        for fi, family in enumerate(('primary', 'exploratory')):
            for pi, (a,b) in enumerate(cfg[family]['pairs']):
                families[family].append(comparison(values[a]-values[b], dataset, f'{a} - {b}',
                    cfg['selection_seed'] + 100*di + 20*fi + pi, cfg['primary']['bootstrap_samples'], values[b].mean()))
        deltas = {'local_increment': values['original']-values['no_local_frozen'],
                  'spectral_increment': values['original']-values['no_spectral_frozen'],
                  'ranking_interaction': values['original']-values['no_local_frozen']-values['no_spectral_frozen']+values['no_corrections_frozen']}
        for pi, (name, delta) in enumerate(deltas.items()):
            families['secondary'].append(comparison(delta,dataset,name,cfg['selection_seed']+100*di+50+pi,cfg['primary']['bootstrap_samples']))
        policies = {}
        for name in cert[0]['policies']:
            records = [row['policies'][name] for row in cert]
            policies[name] = {key: int(sum(r[key] for r in records)) for key in
                ('numerical_containment','set_certificate','order_certificate','actual_same_set','actual_same_order',
                 'false_set_certificate','false_order_certificate')}
            policies[name]['max_interval_violation'] = max(r['interval_max_violation'] for r in records)
        cert_summary.append({'dataset': dataset, 'users': len(cert), 'policies': policies,
            'native_local_max_abs_error': max(row['native_local_oracle_max_abs_error'] for row in cert),
            'records_path': str(directory / 'certificates.json')})
    for name, rows in families.items():
        if len(rows) != cfg[name]['holm_family_size']:
            raise ValueError('Declared hypothesis family size changed')
        for row, p in zip(rows, holm([r['paired_t_p'] for r in rows])):
            row['holm_p'] = float(p)
            row['positive_significant'] = bool(row['mean_delta'] > 0 and p < .05)
        pd.DataFrame(rows).to_csv(output / f'{name}_comparisons.csv', index=False)
    pd.DataFrame(means).to_csv(output / 'mechanism_results.csv', index=False)
    write(output / 'summary.json', {'completed_utc': now(), 'means': means, **families,
        'certificate_summary': cert_summary, 'scope': 'Fixed original configuration, unused training-validation users; no new benchmark tests or independently refitted interventions'})
    print(pd.DataFrame(means).to_string(index=False), flush=True)
    print(pd.DataFrame(families['primary']).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','run','summarize'])
    parser.add_argument('--dataset')
    parser.add_argument('--output', type=Path, default=ROOT/'results/original_design_20261124')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output)
    elif args.stage == 'run':
        run(args.output,args.dataset)
    else:
        summarize(args.output)


if __name__ == '__main__':
    main()
