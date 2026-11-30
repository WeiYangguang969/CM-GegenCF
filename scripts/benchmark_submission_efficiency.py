"""Isolated production-CM fit-to-ranking benchmarks; never uses shared bases.

Prepare locks input/source hashes and a deterministic schedule before scoring.
Each worker is a new CPU-only process. Timings and OS process peaks are reported
separately from data validation, metrics, and artifact serialization.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return result


def thread_environment(threads):
    return {name: str(threads) for name in (
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')}


def rank_catalog(model, history, batch_size):
    """Time full scores + seen mask + exact tie-stable Top20, without metrics."""
    import numpy as np
    if batch_size < 1 or history.shape[1] < 1:
        raise ValueError('Invalid batch size or item catalog')
    if not history.has_sorted_indices:
        raise ValueError('Ranking requires canonical prevalidated histories')
    ranked = np.full((history.shape[0], 20), -1, dtype=np.int32)
    score_seconds = 0.0
    begin = time.perf_counter()
    for start in range(0, history.shape[0], batch_size):
        stop = min(start + batch_size, history.shape[0])
        query = history[start:stop]
        score_start = time.perf_counter()
        scores = model.predict_batch(query)
        score_seconds += time.perf_counter() - score_start
        scores = np.asarray(scores)
        if scores.shape != (stop - start, history.shape[1]) or not np.isfinite(scores).all():
            raise ValueError('Model must return finite full-catalog scores')
        for local, row_id in enumerate(range(start, stop)):
            row = scores[local].astype(np.float64, copy=True)
            seen = history.indices[history.indptr[row_id]:history.indptr[row_id + 1]]
            row[seen] = -np.inf
            k = min(20, len(row) - len(seen))
            if k == 0:
                continue
            partial = np.argpartition(row, len(row) - k)[-k:]
            threshold = row[partial].min()
            better = np.flatnonzero(row > threshold)
            tied = np.flatnonzero(row == threshold)[:k - len(better)]
            chosen = np.concatenate((better, tied))
            chosen = chosen[np.lexsort((chosen, -row[chosen]))]
            ranked[row_id, :len(chosen)] = chosen
    total = time.perf_counter() - begin
    return ranked, {'full_catalog_score_seconds': score_seconds,
                    'score_mask_top20_seconds': total,
                    'mask_top20_and_batch_overhead_seconds': total - score_seconds}


def metrics_from_rankings(top20, truth):
    import numpy as np
    values = np.zeros((truth.shape[0], 4), dtype=np.float64)
    discounts = 1 / np.log2(np.arange(2, 22, dtype=np.float64))
    valid = np.diff(truth.indptr) > 0
    if not valid.any() or top20.shape != (truth.shape[0], 20):
        raise ValueError('Expected Top20 and nonempty target population')
    for row in np.flatnonzero(valid):
        target = truth.indices[truth.indptr[row]:truth.indptr[row + 1]]
        hits = np.isin(top20[row], target)
        for k, rc, nc in ((10, 0, 1), (20, 2, 3)):
            values[row, rc] = hits[:k].sum() / len(target)
            values[row, nc] = (hits[:k] * discounts[:k]).sum() / discounts[:min(k, len(target))].sum()
    return values, valid


def peak_memory():
    """OS lifetime process peak, not a model-tensor allocation estimate."""
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, 'peak_wset'):
        peak = int(info.peak_wset)
        convention = 'Windows PeakWorkingSetSize: OS process lifetime peak resident working set'
    else:
        import resource
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak *= 1 if sys.platform == 'darwin' else 1024
        convention = 'OS getrusage ru_maxrss: process lifetime peak resident set'
    return {'rss_bytes_now': int(info.rss), 'process_peak_rss_bytes': peak,
            'peak_rss_convention': convention,
            'peak_cuda_bytes': None, 'gpu_used': False}


def cpu_name():
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return platform.processor()


def load_inputs(protocol):
    split = Path(protocol['split_directory'])
    if protocol['dataset_label'] == 'ml1m':
        from experiments.submission_split import load_fresh_ml1m_split
        fit, history, truth, manifest = load_fresh_ml1m_split(split)
    else:
        from experiments.paper_protocol import load_split
        fit, history, truth, manifest = load_split(split)
    import numpy as np
    users = np.load(split / manifest['files']['user_ids']['name'], allow_pickle=False)
    if len(users) != history.shape[0] or np.any(np.diff(users) <= 0):
        raise ValueError('Expected sorted unique original source user IDs')
    count = min(protocol['evaluation_limit'], len(users))
    return fit, history[:count].copy(), truth[:count].copy(), users[:count].copy(), manifest


def check_frozen(output):
    protocol = read(output / 'protocol.json')
    for rel, expected in protocol['sources'].items():
        if digest(ROOT / rel) != expected:
            raise ValueError('Frozen source changed: ' + rel)
        if digest(output / 'sources' / rel) != expected:
            raise ValueError('Source snapshot differs: ' + rel)
    for absolute, expected in protocol['split_files'].items():
        if digest(absolute) != expected:
            raise ValueError('Frozen split changed: ' + absolute)
    return protocol


def prepare(args):
    import shutil
    import yaml
    import numpy as np
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    budgets = list(args.budgets)
    if len(set(budgets)) != len(budgets):
        raise ValueError('Budgets must be unique')
    cfg = yaml.safe_load((ROOT / 'configs/proposed_model.yaml').read_text())['datasets'][args.dataset]
    cfg.pop('batch_size', None)
    split = args.split.resolve()
    sm = read(split / 'manifest.json')
    sources = ['scripts/benchmark_submission_efficiency.py', 'models/proposed_model.py',
        'models/mathematical_modules.py', 'models/libfast_kernels.dll' if os.name == 'nt' else 'models/libfast_kernels.so',
        'trainers/optimizer.py', 'data/split.py', 'configs/proposed_model.yaml',
        'experiments/paper_protocol.py', 'tests/test_submission_efficiency.py']
    if args.dataset_label == 'ml1m':
        sources.append('experiments/submission_split.py')
    frozen_split = {str(split / 'manifest.json'):digest(split / 'manifest.json')}
    for role in ('fit', 'history', 'truth', 'user_ids'):
        record = sm['files'][role]
        f = split / record['name']
        if digest(f) != record['sha256']:
            raise ValueError('Split artifact mismatch: ' + role)
        frozen_split[str(f)] = record['sha256']
    all_users=np.load(split/sm['files']['user_ids']['name'],allow_pickle=False)
    if all_users.ndim!=1 or all_users.dtype.kind not in 'iu' or np.any(np.diff(all_users)<=0):
        raise ValueError('Source user IDs must be sorted unique integers')
    selected_users=np.ascontiguousarray(all_users[:args.eval_limit],dtype='<i8')
    jobs = []
    if args.mode == 'refit_each_repeat':
        for rep in range(args.repeats):
            order = budgets[rep % len(budgets):] + budgets[:rep % len(budgets)]
            jobs.extend({'id':f'm{m}_r{rep+1}', 'm_keep':m, 'repeat':rep+1, 'rank_repeats':1} for m in order)
    else:
        jobs = [{'id':f'm{m}_fit_once', 'm_keep':m, 'repeat':1, 'rank_repeats':args.repeats} for m in budgets]
    protocol = {
        'created_utc':datetime.now(timezone.utc).isoformat(), 'schema_version':1,
        'dataset_label':args.dataset_label or args.dataset, 'parameter_dataset_key':args.dataset,
        'split_directory':str(split), 'split_dataset':sm.get('dataset'),
        'evaluation_limit':args.eval_limit, 'evaluation_selection':'First min(limit,n) rows in ascending source user-ID order; no accuracy-based selection',
        'selected_user_count':len(selected_users),
        'selected_user_ids_le_i64_sha256':hashlib.sha256(selected_users.tobytes()).hexdigest(),
        'budgets':budgets, 'repeats':args.repeats, 'mode':args.mode,
        'threads':args.threads, 'batch_size':args.batch_size, 'model_parameters':cfg,
        'sources':{rel:digest(ROOT / rel) for rel in sources}, 'split_files':frozen_split,
        'schedule':jobs, 'device':'cpu', 'gpu_used':False,
        'fitting':'Every worker constructs the unmodified production CMGegenCF and fits its own operators, residual factors and M-specific anchors; no shared scoring bases',
        'timing_scope':'Fit-to-first-ranking includes model construction, complete fit, full-catalog scoring, seen mask and tie-stable Top20; excludes imports, data loading/hash validation, accuracy calculation and output serialization',
        'ranking_scope':'Score-to-rank time includes query batch slicing, finite/shape checks, full scores, seen masking and deterministic item-ID tie handling; no metric computation',
        'memory_scope':'OS lifetime process peak RSS through scoring and metric calculation, including Python/runtime, data loading and validation; not a model-only or phase-reset peak',
        'warmup':'No explicit warmup. Native fitting anchor computation is part of fit. No model/factor reuse across worker processes; OS file cache is not cleared',
        'randomness':'Unmodified production fit uses fixed seed42; repeats measure runtime variation, not independent data/model-seed stability',
        'limitations':['Descriptive M/time/memory/accuracy tradeoff, not an optimized runtime comparison to other methods',
                      'Changing M refits anchors; this is a complete-model budget comparison, not frozen-alpha Figure2',
                      'M limits middle-item count, not number of graph paths or full-catalog score dimension'],
    }
    output.mkdir(parents=True,exist_ok=True)
    for rel in sources:
        destination=output / 'sources' / rel
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT / rel,destination)
    write_new(output / 'protocol.json',protocol)
    print(json.dumps({'prepared':str(output),'jobs':len(jobs),'protocol_sha256':digest(output/'protocol.json')}))


def worker(args):
    start_process = time.perf_counter()
    output = args.output.resolve()
    protocol = check_frozen(output)
    if os.environ.get('CM_GEGENCF_KERNEL_LIBRARY'):
        raise ValueError('Benchmark disallows replacement of the frozen production kernel')
    for key,val in thread_environment(protocol['threads']).items():
        if os.environ.get(key) != val:
            raise ValueError('Worker thread setting differs from protocol: ' + key)
    job = next(j for j in protocol['schedule'] if j['id'] == args.job)
    folder = output / 'runs' / job['id']
    if folder.exists():
        raise FileExistsError('Worker outputs already exist; refusing rerun')
    folder.mkdir(parents=True)
    write_new(folder / 'started.json', {'utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),
        'job':job,'protocol_sha256':digest(output / 'protocol.json')})
    import numpy as np
    import scipy
    import psutil
    from threadpoolctl import threadpool_info, threadpool_limits
    from models.proposed_model import CMGegenCF
    with threadpool_limits(limits=protocol['threads']):
        load_start=time.perf_counter()
        fit,history,truth,users,sm=load_inputs(protocol)
        if hashlib.sha256(np.ascontiguousarray(users,dtype='<i8').tobytes()).hexdigest()!=protocol['selected_user_ids_le_i64_sha256']:
            raise ValueError('Selected query user identities differ from the frozen prefix')
        load_seconds=time.perf_counter()-load_start
        after_load=peak_memory()
        parameters={**protocol['model_parameters'],'m_keep':job['m_keep']}
        start_fit=time.perf_counter()
        model=CMGegenCF(**parameters).fit(fit)
        fit_seconds=time.perf_counter()-start_fit
        after_fit=peak_memory()
        ranks=[]
        stored=[]
        metric_total=0.0
        first_e2e=None
        for rank_repeat in range(job['rank_repeats']):
            top20,timing=rank_catalog(model,history,protocol['batch_size'])
            if first_e2e is None:
                first_e2e=time.perf_counter()-start_fit
            metric_start=time.perf_counter()
            metrics,valid=metrics_from_rankings(top20,truth)
            metric_seconds=time.perf_counter()-metric_start
            metric_total+=metric_seconds
            ranks.append({**timing,'rank_repeat':rank_repeat+1,'metrics_seconds':metric_seconds,
                'means':dict(zip(('R@10','N@10','R@20','N@20'),metrics[valid].mean(axis=0).tolist()))})
            stored.append((top20,metrics))
        final_memory=peak_memory()
        pools=threadpool_info()
        if any(p['num_threads']!=protocol['threads'] for p in pools):
            raise ValueError('Runtime library thread counts differ from protocol')
    record={
        'status':'completed_production_cpu_benchmark','completed_utc':datetime.now(timezone.utc).isoformat(),
        'job':job,'protocol_sha256':digest(output/'protocol.json'),
        'worker_pid':os.getpid(),'dataset_label':protocol['dataset_label'],'split_manifest_sha256':digest(Path(protocol['split_directory'])/'manifest.json'),
        'model_parameters':parameters,'n_users':len(users),'n_items':history.shape[1],
        'fit_shape':list(fit.shape),'fit_nnz':int(fit.nnz),'fitted_from_scratch':True,
        'fit_seconds':fit_seconds,'full_fit_to_first_rank_seconds':first_e2e,
        'load_and_validation_seconds':load_seconds,'worker_to_metrics_seconds':time.perf_counter()-start_process,
        'ranks':ranks,'metric_seconds_total':metric_total,'memory_after_load':after_load,
        'memory_after_fit':after_fit,'memory_through_metrics':final_memory,
        'fit_anchors':{'mean_rho_fit':float(model.op_data['mean_rho_fit']),'mean_log_du_fit':float(model.op_data['mean_log_du_fit'])},
        'hardware':{'cpu':cpu_name(),'logical_cpus':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,
                    'os':platform.platform(),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
                    'threadpools':pools,'environment':thread_environment(protocol['threads'])},
    }
    arrays=folder/'rankings.npz'
    with arrays.open('xb') as f:
        np.savez_compressed(f,user_ids=users,top20=np.stack([x[0] for x in stored]),metrics=np.stack([x[1] for x in stored]))
    record['rankings_sha256']=digest(arrays)
    write_new(folder/'completed.json',record)
    print(json.dumps({'job':job['id'],'fit_seconds':fit_seconds,'first_e2e_seconds':first_e2e,
                      'peak_rss_mib':final_memory['process_peak_rss_bytes']/2**20}))


def run(args):
    output=args.output.resolve()
    protocol=check_frozen(output)
    lock=ROOT/'results'/'submission_efficiency_running.lock'
    with lock.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps({'pid':os.getpid(),'output':str(output)}))
    try:
        if (output/'execution.json').exists() or (output/'runs').exists():
            raise FileExistsError('Prior run attempt exists; use a new prepared output')
        execution={'controller_pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
                   'serial_workers':True,'jobs':[]}
        env={**os.environ,**thread_environment(protocol['threads'])}
        env.pop('CM_GEGENCF_KERNEL_LIBRARY',None)
        for job in protocol['schedule']:
            print('Running '+job['id'],flush=True)
            started_utc=datetime.now(timezone.utc).isoformat()
            started_ns=time.perf_counter_ns()
            begin=time.perf_counter()
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'worker','--output',str(output),
                                   '--job',job['id']],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
            elapsed=time.perf_counter()-begin
            ended_ns=time.perf_counter_ns()
            ended_utc=datetime.now(timezone.utc).isoformat()
            folder=output/'runs'/job['id']
            folder.mkdir(parents=True,exist_ok=True)
            (folder/'worker.log').write_text(result.stdout+result.stderr,encoding='utf-8')
            execution['jobs'].append({'id':job['id'],'returncode':result.returncode,'process_elapsed_seconds':elapsed,
                'started_utc':started_utc,'ended_utc':ended_utc,
                'controller_monotonic_started_ns':started_ns,'controller_monotonic_ended_ns':ended_ns})
            (output/'execution.json').write_text(json.dumps(execution,indent=2)+'\n',encoding='utf-8')
            if result.returncode:
                raise RuntimeError('Worker failed; see '+str(folder/'worker.log'))
            print(result.stdout.strip(),flush=True)
        execution['completed_utc']=datetime.now(timezone.utc).isoformat()
        (output/'execution.json').write_text(json.dumps(execution,indent=2)+'\n',encoding='utf-8')
    finally:
        lock.unlink()
    summarize(args)


def summarize(args):
    output=args.output.resolve()
    protocol=check_frozen(output)
    execution=read(output/'execution.json')
    if len(execution['jobs'])!=len(protocol['schedule']) or any(j['returncode'] for j in execution['jobs']):
        raise ValueError('Incomplete worker schedule')
    records=[]
    for job in protocol['schedule']:
        folder=output/'runs'/job['id']
        r=read(folder/'completed.json')
        if r['protocol_sha256']!=digest(output/'protocol.json') or r['rankings_sha256']!=digest(folder/'rankings.npz'):
            raise ValueError('Worker record/hash mismatch')
        records.append(r)
    summaries=[]
    for m in protocol['budgets']:
        same=[r for r in records if r['job']['m_keep']==m]
        rank_rows=[v for r in same for v in r['ranks']]
        summary={'m_keep':m,'fit_samples':len(same),'rank_samples':len(rank_rows),
                 'n_users':same[0]['n_users'],'n_items':same[0]['n_items'],
                 'peak_process_rss_mib_max':max(r['memory_through_metrics']['process_peak_rss_bytes'] for r in same)/2**20,
                 'N@20_median':statistics.median(r['means']['N@20'] for r in rank_rows),
                 'R@20_median':statistics.median(r['means']['R@20'] for r in rank_rows),
                 'gpu_used':False,'peak_cuda_mib':None}
        for key, values in [('fit_seconds',[r['fit_seconds'] for r in same]),
                            ('full_fit_to_first_rank_seconds',[r['full_fit_to_first_rank_seconds'] for r in same]),
                            ('score_mask_top20_seconds',[r['score_mask_top20_seconds'] for r in rank_rows]),
                            ('full_catalog_score_seconds',[r['full_catalog_score_seconds'] for r in rank_rows])]:
            summary[key+'_median']=statistics.median(values)
            summary[key+'_min']=min(values)
            summary[key+'_max']=max(values)
        summary['N@20_repeat_range']=max(r['means']['N@20'] for r in rank_rows)-min(r['means']['N@20'] for r in rank_rows)
        summaries.append(summary)
    result={'status':'completed_isolated_serial_cpu_budget_benchmark','protocol_sha256':digest(output/'protocol.json'),
            'dataset_label':protocol['dataset_label'],'hardware':records[0]['hardware'],
            'rows':summaries,'scope':protocol['timing_scope'],'memory_scope':protocol['memory_scope'],
            'source_records':{str((output/'runs'/j['id']/'completed.json').relative_to(output)):digest(output/'runs'/j['id']/'completed.json') for j in protocol['schedule']}}
    write_new(output/'summary.json',result)
    import csv
    with (output/'summary.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]))
        writer.writeheader();writer.writerows(summaries)
    print(json.dumps({'summary':str(output/'summary.json'),'rows':summaries}))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='command',required=True)
    prep=subs.add_parser('prepare')
    prep.add_argument('--split',type=Path,required=True)
    prep.add_argument('--dataset',required=True,choices=['lastfm','gowalla','yelp2018','amazon-book','ml20m'])
    prep.add_argument('--dataset-label')
    prep.add_argument('--budgets',type=positive_int,nargs='+',required=True)
    prep.add_argument('--repeats',type=positive_int,default=3)
    prep.add_argument('--eval-limit',type=positive_int,default=1024)
    prep.add_argument('--batch-size',type=positive_int,default=16)
    prep.add_argument('--threads',type=positive_int,default=1)
    prep.add_argument('--mode',choices=['refit_each_repeat','fit_once_rank_repeats'],default='refit_each_repeat')
    for sub in [prep]+[subs.add_parser(cmd) for cmd in ('run','summarize','worker')]:
        sub.add_argument('--output',type=Path,required=True)
        if sub.prog.endswith('worker'):
            sub.add_argument('--job',required=True)
    return p


if __name__=='__main__':
    args=parser().parse_args()
    {'prepare':prepare,'run':run,'summarize':summarize,'worker':worker}[args.command](args)
