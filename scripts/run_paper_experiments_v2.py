"""Frozen, training-only diagnostics for the complete CM model.

This runner deliberately has no original-test or automated winner-selection mode.
See configs/paper_experiments_v2.json for the broader paper campaign, including
the separately budgeted main-comparison work that these diagnostics do not replace.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(key, '1')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy
from scipy import stats
import yaml

DATASETS = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book', 'ml20m']
INTERVENTIONS = ['full', 'no_gauge', 'no_cavity', 'no_local', 'no_spectral',
                 'no_resolvent', 'no_adaptive', 'unit_radius', 'raw_spectrum',
                 'ridge_only', 'spectral_only']
METRICS = ['R@10', 'N@10', 'R@20', 'N@20']
SUITES = ['ablation', 'filter_controls', 'sensitivity', 'history_dropout',
          'fit_dropout', 'seed_stability', 'efficiency']
DEFAULT = ROOT / 'results/paper_v2_20261124'
SOURCE_NAMES = ['scripts/run_paper_experiments_v2.py', 'experiments/paper_model.py',
    'experiments/paper_protocol.py', 'models/proposed_model.py',
    'models/mathematical_modules.py', 'models/fast_kernels.c', 'trainers/optimizer.py',
    'configs/proposed_model.yaml', 'configs/paper_experiments_v2.json', 'data/split.py']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dense_indexed(value):
    return value.toarray() if sp.issparse(value) else np.asarray(value)


def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def source_hashes():
    names = SOURCE_NAMES + [str(p.relative_to(ROOT)) for p in
                           sorted((ROOT / 'models').glob('libfast_kernels.*'))
                           if p.suffix in ('.dll', '.so', '.dylib')]
    return {name: digest(ROOT / name) for name in names}


def model_config(dataset, profile):
    config = dict(yaml.safe_load((ROOT / 'configs/proposed_model.yaml').read_text())['datasets'][dataset])
    config.pop('batch_size', None)
    if profile == 'selected_ml':
        if dataset != 'ml20m':
            raise ValueError('selected_ml is a separate ML20M-only profile')
        selected = read_json(ROOT / 'results/ml20m_train_validation_20261124_retry1/selected_candidate.json')
        config.update({k: v for k, v in selected['selected_candidate'].items() if k != 'id'})
    return config


def fitted_state_digest(model):
    """Exclude timing/cache state; verify identical clean model across history corruptions."""
    h=hashlib.sha256()
    h.update(json.dumps({'config':model.config,'intervention':model.intervention,
                         'filter_family':model.filter_family,'matched_gain':model.matched_gain},sort_keys=True).encode())
    graph=model.op_data['R_bar']
    arrays={'win':model.model.w_in,'wout':model.model.w_out,'gains':model.model.lam_norm,
            'graph_data':graph.data,'graph_indices':graph.indices,'graph_indptr':graph.indptr}
    for name in ['vt_svd','s_svd','vt_res','dg_res','d_I2','d_U2']:
        if name in model.op_data:
            arrays[name]=model.op_data[name]
    for name,array in sorted(arrays.items()):
        a=np.ascontiguousarray(array)
        h.update(name.encode()); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    scalars={name:float(model.op_data.get(name,0)) for name in
             ['s_morozov','mean_rho_fit','mean_log_du_fit','gamma_res','r_res']}
    h.update(json.dumps(scalars,sort_keys=True).encode())
    return h.hexdigest()


def split_dir(output, dataset, seed):
    return output / 'splits' / f'{dataset}_seed{seed}'


def prepare(args):
    from experiments.paper_protocol import prepare_split
    for dataset in args.datasets:
        path = split_dir(args.output_dir, dataset, args.split_seed)
        result = prepare_split(dataset, path, seed=args.split_seed,
            validation_users=args.validation_users, holdout=.2, data_dir=ROOT / 'data/npz')
        print(json.dumps({'dataset': dataset, 'split': str(path),
                          'original_test_opened': False, 'manifest': str(path / 'manifest.json')}), flush=True)


def make_jobs(args):
    jobs = []
    protocol = read_json(ROOT / 'configs/paper_experiments_v2.json')
    def add(dataset, suite, config, intervention='full', **changes):
        job = {'dataset': dataset, 'suite': suite, 'config': config, 'profile': args.profile,
               'intervention': intervention, 'backend': args.backend, 'device': args.device,
               'model_seed': 42, 'filter_family': 'gegenbauer', 'matched_gain': False,
               'perturbation_fraction': 0., 'perturbation_seed': args.split_seed,
               'batch_size': args.batch_size, 'split_seed': args.split_seed, 'repeat': 0}
        job.update(changes)
        job['job_id'] = f'{len(jobs):04d}_{dataset}_{suite}_{intervention}'
        jobs.append(job)
    for dataset in args.datasets:
        config = model_config(dataset, args.profile)
        # An unperturbed full-model reference is always present, even for a sweep.
        add(dataset, 'reference', config)
        if 'ablation' in args.suites:
            for intervention in protocol['families']['strict_ablation']:
                add(dataset, 'ablation', config, intervention)
        if 'filter_controls' in args.suites:
            controls = protocol['suites']['filter_controls']
            for matched in controls['matched_gain']:
                for family in controls['families']:
                    add(dataset, 'filter_controls', config, filter_family=family, matched_gain=matched)
            for intervention in ['ridge_only','spectral_only']:
                for matched in controls['matched_gain']:
                    add(dataset, 'global_controls', {**config, **controls['rank_overrides_for_standalone_controls']},
                        intervention, matched_gain=matched)
            add(dataset, 'normalization_stress', config, 'raw_spectrum')
        if 'sensitivity' in args.suites:
            grids = protocol['suites']['sensitivity']['axes']
            for parameter, values in grids.items():
                for value in values:
                    changes = {'eta_in':value[0],'eta_out':value[1]} if parameter=='gauge_pair' else {parameter:value}
                    add(dataset, 'sensitivity', {**config, **changes},
                        varied_parameter=parameter, varied_value=value)
        for suite in ['history_dropout', 'fit_dropout']:
            if suite in args.suites:
                for seed in protocol['suites']['robustness']['corruption_seeds']:
                    for fraction in protocol['suites']['robustness']['fractions']:
                        add(dataset, suite, config, perturbation_fraction=fraction, perturbation_seed=seed)
        if 'seed_stability' in args.suites:
            for seed in protocol['decomposition_seeds']:
                add(dataset, 'seed_stability', config, model_seed=seed)
        if 'efficiency' in args.suites:
            for repeat in range(protocol['suites']['efficiency']['repetitions']):
                add(dataset, 'efficiency', config, repeat=repeat)
    return jobs


def plan(args):
    from experiments.paper_protocol import load_split
    protocol=read_json(ROOT/'configs/paper_experiments_v2.json')
    if args.device == 'cuda' and args.backend != 'torch':
        raise ValueError('CUDA is only meaningful for the torch resolvent backend')
    if 'efficiency' in args.suites and args.device != 'cpu':
        raise ValueError('This efficiency lane measures isolated CPU resources; GPU memory is not instrumented')
    splits = {}
    for dataset in args.datasets:
        path = split_dir(args.output_dir, dataset, args.split_seed)
        fit, history, truth, manifest = load_split(path)
        splits[dataset] = {'directory': str(path.resolve()), 'manifest_sha256': digest(path / 'manifest.json'),
                           'fit_shape': list(fit.shape), 'validation_users': history.shape[0]}
    jobs = make_jobs(args)
    document = {'schema_version': 2, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'training-derived validation diagnostics; not new original-test results or winner selection',
        'pilot': args.pilot, 'source_sha256': source_hashes(), 'splits': splits, 'jobs': jobs,
        'original_test_access_allowed': False, 'tuning_from_original_test_allowed': False,
        'candidate_policy': 'full catalog; original clean observed history masked for every perturbation',
        'threads': {name: os.environ[name] for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        'bootstrap_samples': protocol['evaluation']['bootstrap']['resamples'],
        'bootstrap_seed': protocol['evaluation']['bootstrap']['seed'],
        'environment': {'python':sys.version,'platform':platform.platform(),
                        'numpy':np.__version__,'scipy':scipy.__version__},
        'randomness_scope': 'Model seed varies resolvent decomposition only; base svds/calibration remain fixed at 42',
        'profile_note': 'selected_ml carries selected parameters but records its new backend/device; no historical GPU score is reused',
        'interpretation': 'All outcomes retained, including null, inactive, worse, failed and incomplete jobs'}
    document['profile_provenance_sha256'] = ({name:digest(ROOT/name) for name in
        ['results/ml20m_train_validation_20261124_retry1/selected_candidate.json',
         'results/ml20m_train_validation_20261124_retry1/design_manifest.json']}
        if args.profile=='selected_ml' else {})
    write_json(args.output_dir / 'plan.json', document, exclusive=True)
    print(json.dumps({'planned_jobs': len(jobs), 'datasets': args.datasets, 'pilot': args.pilot,
                      'plan_sha256': digest(args.output_dir / 'plan.json')}, indent=2), flush=True)


def checked_plan(output, analysis_only=False):
    document = read_json(output / 'plan.json')
    current=source_hashes()
    changed={name for name in set(current)|set(document['source_sha256'])
             if current.get(name)!=document['source_sha256'].get(name)}
    if changed:
        archived=output/'executed_runner.py'
        # Postprocessing stored predictions is allowed after a wrapper-only fix
        # when its original executable is preserved and every model/split/kernel
        # still matches. This exception NEVER permits fitting or prediction.
        if not (analysis_only and changed=={'scripts/run_paper_experiments_v2.py'}
                and archived.is_file() and digest(archived)==document['source_sha256']['scripts/run_paper_experiments_v2.py']):
            raise ValueError('Frozen source/protocol/kernel changed; use a new campaign rather than overwrite this one')
    for name,expected in document['profile_provenance_sha256'].items():
        if digest(ROOT/name)!=expected:
            raise ValueError('Selected profile provenance changed')
    for item in document['splits'].values():
        if digest(Path(item['directory']) / 'manifest.json') != item['manifest_sha256']:
            raise ValueError('Frozen split manifest changed')
    if document['original_test_access_allowed']:
        raise ValueError('This diagnostic runner cannot open original test files')
    return document


def worker(args):
    from experiments.paper_protocol import load_split, evaluate_model, drop_history, drop_fit
    from experiments.paper_model import PaperModel
    document = checked_plan(args.output_dir)
    job = next(j for j in document['jobs'] if j['job_id'] == args.job_id)
    for name, value in document['threads'].items():
        if os.environ[name] != value:
            raise ValueError(f'Thread setting differs from frozen plan: {name}')
    output = args.output_dir / 'jobs' / job['job_id']
    write_json(output / 'started.json', {'job': job, 'plan_sha256': digest(args.output_dir / 'plan.json'),
               'started_utc': datetime.now(timezone.utc).isoformat()}, exclusive=True)
    try:
        fit, clean_history, truth, manifest = load_split(document['splits'][job['dataset']]['directory'])
        history = clean_history
        if job['suite'] == 'history_dropout':
            history = drop_history(clean_history, job['perturbation_fraction'], job['perturbation_seed'])
        if job['suite'] == 'fit_dropout':
            fit = drop_fit(fit, job['perturbation_fraction'], job['perturbation_seed'])
        model = PaperModel(job['config'], intervention=job['intervention'], seed=job['model_seed'],
                          backend=job['backend'], device=job['device'],
                          filter_family=job['filter_family'], matched_gain=job['matched_gain'])
        started = time.perf_counter()
        model.fit(fit)
        fit_seconds = time.perf_counter() - started
        state_sha256=fitted_state_digest(model)
        result = evaluate_model(model, history, truth, batch_size=job['batch_size'], mask_history=clean_history)
        metadata = model.metadata()
        original_ids=np.load(Path(document['splits'][job['dataset']]['directory'])/'user_ids.npy',allow_pickle=False)
        np.savez_compressed(output / 'per_user.npz', metrics=result['metrics'], valid_mask=result['valid_mask'],
                            top20=result['top20'],original_user_ids=original_ids)
        row = {k: result[k] for k in ['means', 'n_users', 'n_valid_users', 'score_seconds', 'metric_seconds']}
        write_json(output / 'result.json', {'status': 'complete', 'job': job, 'pilot': document['pilot'],
            'phase': 'training_validation', 'fit_seconds': fit_seconds, 'evaluation': row, 'model_metadata': metadata,
            'per_user_sha256': digest(output / 'per_user.npz'), 'plan_sha256': digest(args.output_dir / 'plan.json'),
            'fitted_edges': int(fit.nnz), 'query_edges': int(history.nnz),
            'n_empty_query_users':int((np.diff(history.indptr)==0).sum()),
            'fitted_state_sha256':state_sha256,
            'masked_history_edges': int(clean_history.nnz), 'original_test_opened': False})
        print(json.dumps({'job': job['job_id'], **result['means']}, ensure_ascii=False), flush=True)
    except Exception as error:
        write_json(output / 'failure.json', {'type': type(error).__name__, 'message': str(error), 'job': job})
        raise


def run(args):
    import psutil
    document = checked_plan(args.output_dir)
    failures = []
    for job in document['jobs']:
        output = args.output_dir / 'jobs' / job['job_id']
        if (output / 'result.json').exists():
            result = read_json(output / 'result.json')
            if result['plan_sha256'] != digest(args.output_dir / 'plan.json'):
                raise ValueError('A completed job belongs to another plan')
            continue
        if (output / 'started.json').exists():
            failures.append(job['job_id'])
            print('Previously started job retained without rerunning: ' + job['job_id'], flush=True)
            continue
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'worker',
                   '--output-dir', str(args.output_dir), '--job-id', job['job_id']]
        environment = {**os.environ, **document['threads']}
        started = time.perf_counter(); peak_rss = 0; samples = 0
        with (output / 'execution.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            process = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    peak_rss = max(peak_rss, process.memory_info().rss); samples += 1
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.02)
        code = child.wait()
        write_json(output / 'resources.json', {'exit_code': code, 'process_wall_seconds': time.perf_counter()-started,
            'sampled_peak_rss_bytes': peak_rss, 'samples': samples, 'sampling_interval_seconds': .02,
            'scope': 'isolated worker process, includes imports and data loading; polling can miss brief peaks',
            'gpu_memory_included': False, 'threads': document['threads']})
        if code:
            failures.append(job['job_id'])
            print('FAILED ' + job['job_id'] + ': see execution.log', flush=True)
        else:
            row = read_json(output / 'result.json')['evaluation']['means']
            print(json.dumps({'completed': job['job_id'], **row}), flush=True)
    write_json(args.output_dir / 'execution_status.json', {'status': 'failed' if failures else 'complete',
        'planned_jobs': len(document['jobs']), 'failed_or_interrupted_jobs': failures,
        'original_test_opened': False, 'pilot': document['pilot']})
    if failures:
        raise SystemExit(1)


def summarize(args):
    from experiments.paper_protocol import load_split, bootstrap_delta, holm
    document = checked_plan(args.output_dir, analysis_only=True)
    rows, paired, groups = [], [], []
    completed, references, filter_references, contexts, fitted_states = {}, {}, {}, {}, {}
    for dataset, info in document['splits'].items():
        fit, history, truth, manifest = load_split(info['directory'])
        contexts[dataset] = (fit, history, truth)
    for job in document['jobs']:
        directory = args.output_dir / 'jobs' / job['job_id']
        result = read_json(directory / 'result.json')  # Missing jobs must never silently disappear.
        if result['status'] != 'complete' or result['plan_sha256'] != digest(args.output_dir / 'plan.json'):
            raise ValueError('Incomplete/unmatched result: '+job['job_id'])
        if digest(directory / 'per_user.npz') != result['per_user_sha256']:
            raise ValueError('Changed per-user result: '+job['job_id'])
        with np.load(directory / 'per_user.npz', allow_pickle=False) as a:
            metrics, valid, top = a['metrics'], a['valid_mask'], a['top20']
            recorded_ids=a['original_user_ids']
        fit, history, truth = contexts[job['dataset']]
        expected_ids=np.load(Path(document['splits'][job['dataset']]['directory'])/'user_ids.npy',allow_pickle=False)
        if not np.array_equal(recorded_ids,expected_ids) or top.shape!=(history.shape[0],20):
            raise ValueError('Explicit user mapping/recommendation shape mismatch')
        if ((top < -1)|(top >= history.shape[1])).any():
            raise ValueError('Invalid recommendation item ID')
        sorted_top=np.sort(top,axis=1)
        if ((sorted_top[:,1:]==sorted_top[:,:-1])&(sorted_top[:,1:]>=0)).any():
            raise ValueError('Duplicate recommendation IDs')
        safe=np.maximum(top,0); user_rows=np.arange(history.shape[0])[:,None]
        if ((dense_indexed(history[user_rows,safe])>0)&(top>=0)).any():
            raise ValueError('Recommended a clean observed item')
        relevance=dense_indexed(truth[user_rows,safe])*(top>=0)
        n_relevant=np.diff(truth.indptr); discount=1/np.log2(np.arange(2,22))
        rebuilt=np.zeros_like(metrics)
        for k,rc,nc in [(10,0,1),(20,2,3)]:
            rebuilt[:,rc]=relevance[:,:k].sum(axis=1)/np.maximum(n_relevant,1)
            ideal=np.r_[0.,discount[:k].cumsum()][np.minimum(n_relevant,k)]
            rebuilt[:,nc]=(relevance[:,:k]*discount[:k]).sum(axis=1)/np.maximum(ideal,1e-12)
        if not np.allclose(rebuilt,metrics,rtol=0,atol=1e-12):
            raise ValueError('Per-user metrics do not match saved recommendations and original row targets')
        if not np.array_equal(valid, np.diff(truth.indptr)>0) or not np.isfinite(metrics).all():
            raise ValueError('Metric validity/user alignment mismatch')
        if not np.allclose(metrics[valid].mean(axis=0), [result['evaluation']['means'][m] for m in METRICS], rtol=0,atol=1e-12):
            raise ValueError('Recorded means differ from per-user results')
        completed[job['job_id']] = metrics[valid]
        fitted_states[job['job_id']]=result['fitted_state_sha256']
        if job['suite'] == 'reference':
            references[job['dataset']] = (job['job_id'], metrics[valid])
        if job['suite'] == 'filter_controls' and job['filter_family']=='gegenbauer':
            filter_references[(job['dataset'],job['matched_gain'])] = (job['job_id'],metrics[valid])
        resource = read_json(directory / 'resources.json')
        row = {'job_id':job['job_id'], 'dataset':job['dataset'], 'suite':job['suite'],
            'intervention':job['intervention'], 'profile':job['profile'], 'filter_family':job['filter_family'],
            'matched_gain':job['matched_gain'],
            'model_seed':job['model_seed'], 'perturbation_fraction':job['perturbation_fraction'],
            'perturbation_seed':job['perturbation_seed'], 'varied_parameter':job.get('varied_parameter',''),
            'varied_value':job.get('varied_value',''), **result['evaluation']['means'],
            'fit_seconds':result['fit_seconds'], 'score_seconds':result['evaluation']['score_seconds'],
            'metric_seconds':result['evaluation']['metric_seconds'],
            'sampled_peak_rss_mb':resource['sampled_peak_rss_bytes']/1024**2,
            'n_valid_users':int(valid.sum()), 'pilot':document['pilot'], 'phase':'training_validation',
            'model_metadata':json.dumps(result['model_metadata'],ensure_ascii=False,sort_keys=True)}
        rows.append(row)
        # Group definitions use the unperturbed fitting graph; labels and groups
        # stay fixed across perturbations. These are descriptive secondary outcomes.
        degree = np.asarray(fit.sum(axis=1)).ravel()
        cuts = np.quantile(degree, [.25,.5,.75])
        query_degree = np.asarray(history.sum(axis=1)).ravel()
        group_ids = np.searchsorted(cuts, query_degree, side='right')
        for group in range(4):
            mask = valid & (group_ids == group)
            groups.append({'job_id':job['job_id'], 'dataset':job['dataset'], 'group':f'activity_q{group+1}',
                'n_users':int(mask.sum()), 'R@20':float(metrics[mask,2].mean()) if mask.any() else None,
                'N@20':float(metrics[mask,3].mean()) if mask.any() else None,
                'cutpoints':json.dumps(cuts.tolist()),'boundary_assignment':'searchsorted side=right',
                'definition':'clean-query degree; cutpoints from clean-fitting user-degree quartiles'})
        item_degree = np.asarray(fit.sum(axis=0)).ravel()
        tail = np.zeros(fit.shape[1],dtype=bool)
        tail[np.lexsort((np.arange(len(item_degree)),item_degree))[:int(.8*len(item_degree))]] = True
        for label,item_mask in [('tail80',tail),('head20',~tail),('cold',item_degree==0)]:
            group_truth = truth.multiply(item_mask).tocsr(); group_truth.eliminate_zeros()
            denom = np.diff(group_truth.indptr); eligible = denom>0
            ids=np.maximum(top,0); hits=dense_indexed(group_truth[np.arange(top.shape[0])[:,None],ids])*(top>=0)
            recall=hits.sum(axis=1)/np.maximum(denom,1)
            discounts=1/np.log2(np.arange(2,22)); ideal=np.r_[0.,discounts.cumsum()][np.minimum(denom,20)]
            ndcg=(hits*discounts).sum(axis=1)/np.maximum(ideal,1e-12)
            recommended=np.unique(top[top>=0])
            groups.append({'job_id':job['job_id'], 'dataset':job['dataset'], 'group':label,
                'n_users':int(eligible.sum()), 'R@20':float(recall[eligible].mean()) if eligible.any() else None,
                'N@20':float(ndcg[eligible].mean()) if eligible.any() else None,
                'definition':'clean-fit item degree; full ranking positions retained; conditional on group truth',
                'relevant_edges':int(group_truth.nnz),'item_count':int(item_mask.sum()),
                'catalog_coverage20':len(recommended)/len(item_degree),
                'group_coverage20':float(item_mask[recommended].sum()/item_mask.sum()) if item_mask.any() else None})
    for job in document['jobs']:
        if job['suite']=='history_dropout' or (job['suite']=='fit_dropout' and job['perturbation_fraction']==0):
            ref=references[job['dataset']][0]
            if fitted_states[job['job_id']]!=fitted_states[ref]:
                raise ValueError('A supposedly fixed clean model changed: '+job['job_id'])
        if job['suite'] not in ['ablation','filter_controls']:
            continue
        reference_id, full = (filter_references[(job['dataset'],job['matched_gain'])] if job['suite']=='filter_controls'
                              else references[job['dataset']])
        if reference_id==job['job_id']:
            continue
        variant = completed[job['job_id']]
        for name, column in [('R@20',2),('N@20',3)]:
            a,b=full[:,column],variant[:,column]
            interval=bootstrap_delta(a,b,seed=document['bootstrap_seed'],n_boot=document['bootstrap_samples'])
            delta=a-b
            p=1. if np.all(delta==0) else float(stats.ttest_rel(a,b).pvalue)
            if not np.isfinite(p):
                p=0. if np.all(delta==delta[0]) and delta[0]!=0 else 1.
            paired.append({'dataset':job['dataset'],'reference_job':reference_id,'variant_job':job['job_id'],
                'metric':name,'n_users':len(a),'mean_difference_reference_minus_variant':float(delta.mean()),
                'p_value_two_sided_paired_t':p, 'bootstrap':json.dumps(interval,sort_keys=True),
                'scope':'conditional on this training-derived split and fixed configurations'})
    if paired:
        for row,p in zip(paired,holm([x['p_value_two_sided_paired_t'] for x in paired])):
            row['p_value_holm']=float(p)
    pd.DataFrame(rows).to_csv(args.output_dir/'diagnostic_results.csv',index=False)
    pd.DataFrame(paired).to_csv(args.output_dir/'paired_diagnostics.csv',index=False)
    pd.DataFrame(groups).to_csv(args.output_dir/'subgroup_diagnostics.csv',index=False)
    write_json(args.output_dir/'summary.json',{'status':'complete','pilot':document['pilot'],
        'phase':'training_validation','jobs':len(rows),'paired_tests':len(paired),
        'multiple_testing':'Holm across all reported ablation/filter-control paired t tests in this plan',
        'plan_sha256':digest(args.output_dir/'plan.json'),'original_test_opened':False,
        'analysis_source_sha256':source_hashes(),
        'postprocessing_revision':'Original executed wrapper preserved; predictions were not rerun' if
            document['source_sha256']!=source_hashes() else None,
        'not_publication_main_results':True,'counts_by_suite':pd.DataFrame(rows).suite.value_counts().to_dict()})
    print(pd.DataFrame(rows)[['dataset','suite','intervention','R@20','N@20']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','plan','run','worker','summarize'])
    parser.add_argument('--output-dir',type=Path,default=DEFAULT)
    parser.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    parser.add_argument('--suites',nargs='+',choices=SUITES,default=['ablation','filter_controls'])
    parser.add_argument('--split-seed',type=int,default=20261125)
    parser.add_argument('--validation-users',type=int,default=10000)
    parser.add_argument('--profile',choices=['original','selected_ml'],default='original')
    parser.add_argument('--backend',choices=['numpy','torch'],default='numpy')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--job-id')
    args=parser.parse_args()
    args.output_dir=args.output_dir.resolve(); args.output_dir.relative_to(ROOT.resolve())
    if args.validation_users<1 or args.batch_size<1:
        parser.error('Validation users and batch size must be positive')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'plan':plan,'run':run,'worker':worker,'summarize':summarize}[args.stage](args)


if __name__=='__main__':
    main()
