"""Predeclared original-test extension: P3alpha, RP3beta and ChebyCF.

Selection only reads fitting interactions. Benchmark target arrays are opened
after the dataset selection JSON has been committed and hashed. All writes are
new files; completed runs and earlier evidence cannot be overwritten.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
import scipy.sparse as sp
import torch
from experiments.paper_protocol import evaluate_model
from models.chebycf_reference import ChebyCFReference, AUTHOR_COMMIT
from experiments.chebycf_device import ChebyCFDeviceReference
from models.random_walk_reference import RandomWalkReference

CONFIG = ROOT/'configs/cscwd_baseline_extension.json'
OUTPUT = ROOT/'results/cscwd_baseline_extension_20261124'
DATA = ROOT/'data/npz'
SOURCES = ['scripts/run_cscwd_baseline_extension.py','configs/cscwd_baseline_extension.json',
           'models/random_walk_reference.py','models/chebycf_reference.py',
           'experiments/chebycf_device.py','experiments/paper_protocol.py',
           'tests/test_random_walk_reference.py','tests/test_chebycf_device.py',
           'tests/test_baseline_extension_protocol.py']
METRICS = ('R@10','N@10','R@20','N@20')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def csr(matrix):
    out=sp.csr_matrix(matrix,dtype=np.float32).copy()
    out.sum_duplicates(); out.eliminate_zeros(); out.sort_indices()
    if not np.isfinite(out.data).all() or (out.data!=1).any():
        raise ValueError('Expected binary graph')
    return out


def filenames(ds):
    return (['ml20m_fit_train.npz','ml20m_eval_in.npz','ml20m_eval_gt.npz']
            if ds=='ml20m' else [f'{ds}_train.npz',f'{ds}_train.npz',f'{ds}_test.npz'])


def make_validation(fit, ds, cfg):
    """Return fitting graph, compact query/target rows and original user IDs."""
    degree=np.diff(fit.indptr)
    eligible=np.flatnonzero(degree>=2)
    if len(eligible)<cfg['validation_users']:
        raise ValueError('Insufficient validation users; no silent sample reduction')
    seed=cfg['split_seed']+cfg['datasets'].index(ds)
    rng=np.random.default_rng(seed)
    users=np.sort(rng.choice(eligible,cfg['validation_users'],replace=False))
    history=fit[users].copy()
    target=history.copy(); target.data[:]=0
    graph=fit.copy()
    for local,u in enumerate(users):
        lo,hi=history.indptr[local:local+2]
        count=max(1,int(np.floor(cfg['holdout_fraction']*(hi-lo))))
        count=min(count,hi-lo-1)
        offsets=rng.choice(hi-lo,count,replace=False)
        history.data[lo+offsets]=0
        target.data[lo+offsets]=1
        a,b=fit.indptr[u:u+2]
        if ds=='ml20m':
            graph.data[a:b]=0
        else:
            graph.data[a+offsets]=0
    for m in (graph,history,target):
        m.eliminate_zeros(); m.sort_indices()
    assert not history.multiply(target).nnz
    assert np.array_equal(np.diff(history.indptr)+np.diff(target.indptr),degree[users])
    assert (np.diff(history.indptr)>0).all() and (np.diff(target.indptr)>0).all()
    assert not graph[users].multiply(target).nnz
    if ds=='ml20m':
        assert graph[users].nnz==0
    else:
        assert (graph[users]!=history).nnz==0
    return graph,history,target,users,seed


def candidates(ds,cfg):
    rows=[]
    for i,a in enumerate(cfg['p3alpha']['alpha']):
        rows.append({'id':f'p3alpha_{i:02}','family':'p3alpha','alpha':a,'beta':0.})
    for i,b in enumerate(cfg['rp3beta']['beta']):
        rows.append({'id':f'rp3beta_{i:02}','family':'rp3beta','alpha':1.,'beta':b})
    c=cfg['chebycf'][ds]
    for i,phi in enumerate(c['phi']):
        for j,alpha in enumerate(c['alpha']):
            rows.append({'id':f'chebycf_{i:02}_{j:02}','family':'chebycf',
                         'phi':phi,'alpha':alpha,'beta':c['beta'],'eta':c['eta'],
                         'K':cfg['chebycf']['K'],'seed':cfg['chebycf']['seed']})
    assert all(sum(x['family']==family for x in rows)==9 for family in ('p3alpha','rp3beta','chebycf'))
    return rows


def save_evaluation(folder,name,result):
    path=folder/(name+'.npz')
    if path.exists(): raise FileExistsError(path)
    np.savez_compressed(path,metrics=result['metrics'],valid_mask=result['valid_mask'],top20=result['top20'])
    return {'means':result['means'],'n_users':result['n_users'],'n_valid_users':result['n_valid_users'],
            'score_seconds':result['score_seconds'],'metric_seconds':result['metric_seconds'],
            'arrays_file':path.name,'arrays_sha256':digest(path)}


class ProgressModel:
    def __init__(self,model,label,total):
        self.model,self.label,self.total=model,label,total
        self.count=0; self.last=time.monotonic()
    def predict_batch(self,history):
        answer=self.model.predict_batch(history)
        self.count+=history.shape[0]
        if time.monotonic()-self.last>25 or self.count>=self.total:
            print(f'{self.label}: {self.count}/{self.total}',flush=True)
            self.last=time.monotonic()
        return answer


def cheby_fit(graph,ds,cfg):
    c=cfg['chebycf'][ds]
    print(f'{ds}: fitting ChebyCF ARPACK rank {c["eta"]}',flush=True)
    base=ChebyCFReference(K=cfg['chebycf']['K'],phi=c['phi'][0],eta=c['eta'],
                         alpha=max(c['alpha']),beta=c['beta'],seed=cfg['chebycf']['seed']).fit(graph)
    print(f'{ds}: ChebyCF fit completed in {base.fit_seconds:.2f}s',flush=True)
    return base,ChebyCFDeviceReference(base,device=cfg['cheby_device'])


def check_device(base,device,history,phis):
    query=history[:min(8,history.shape[0])]
    expected=base.predict_components(query,phis)
    actual=device.predict_components(query,phis)
    checks=[]
    for key in phis:
        a,b=actual['polynomial'][float(key)],expected['polynomial'][float(key)]
        scale=max(1.,float(np.max(np.abs(b))))
        err=float(np.max(np.abs(a-b)))
        if err>2e-5*scale: raise AssertionError(('ChebyCF device polynomial mismatch',err,scale))
        checks.append({'part':'polynomial','phi':key,'max_abs_error':err,'scale':scale})
    err=float(np.max(np.abs(actual['ideal']-expected['ideal'])))
    scale=max(1.,float(np.max(np.abs(expected['ideal']))))
    if err>2e-5*scale: raise AssertionError(('ChebyCF ideal mismatch',err,scale))
    checks.append({'part':'ideal','max_abs_error':err,'scale':scale})
    return checks


def prepare(output):
    cfg=read(CONFIG)
    if output.exists(): raise FileExistsError('Use a new output directory; protocol is immutable')
    source_hashes={rel:digest(ROOT/rel) for rel in SOURCES}
    data_hashes={name:digest(DATA/name) for name in sorted({n for ds in cfg['datasets'] for n in filenames(ds)})}
    output.mkdir(parents=True)
    for rel in SOURCES:
        dest=output/'sources'/rel; dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,dest)
    write(output/'manifest.json',{'created_utc':now(),'config':cfg,'sources':source_hashes,
          'data_sha256':data_hashes,'cheby_author_commit':AUTHOR_COMMIT,
          'candidates':{ds:candidates(ds,cfg) for ds in cfg['datasets']},
          'environment':{'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,
                         'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
          'metric_convention':'Full catalog; mask observed history; nonempty targets define means; ascending item ID score ties',
          'test_target_arrays_opened':False})
    print(json.dumps({'prepared':str(output),'source_files':len(source_hashes),'candidates_per_dataset':27}),flush=True)


def run_one(output,ds):
    manifest=read(output/'manifest.json'); cfg=manifest['config']
    if ds not in cfg['datasets']: raise ValueError(ds)
    for rel,sha in manifest['sources'].items():
        if digest(ROOT/rel)!=sha: raise ValueError('Source changed after protocol freeze: '+rel)
    for name in set(filenames(ds)):
        if digest(DATA/name)!=manifest['data_sha256'][name]: raise ValueError('Data changed: '+name)
    folder=output/ds
    if folder.exists(): raise FileExistsError('Run directory already exists; do not rerun or overwrite')
    folder.mkdir()
    write(folder/'started.json',{'utc':now(),'manifest_sha256':digest(output/'manifest.json')})
    torch.set_num_threads(1)
    fit=csr(sp.load_npz(DATA/filenames(ds)[0]))
    graph,history,truth,users,seed=make_validation(fit,ds,cfg)
    for name,matrix in [('validation_fit',graph),('validation_history',history),('validation_truth',truth)]:
        sp.save_npz(folder/(name+'.npz'),matrix)
    np.save(folder/'validation_user_ids.npy',users,allow_pickle=False)
    write(folder/'validation_split.json',{'seed':seed,'users':len(users),'fitting_shape':list(graph.shape),
          'fitting_edges':graph.nnz,'history_edges':history.nnz,'target_edges':truth.nnz,
          'mode':'disjoint-user fold-in' if ds=='ml20m' else 'shared-user edge holdout',
          'files_sha256':{p.name:digest(p) for p in folder.glob('validation*') if p.is_file()}})
    rows=[]
    for c in manifest['candidates'][ds]:
        if c['family']=='chebycf': continue
        begin=time.perf_counter()
        model=RandomWalkReference(alpha=c['alpha'],beta=c['beta']).fit(graph)
        result=evaluate_model(model,history,truth,batch_size=cfg['batch_size'])
        row={**c,**save_evaluation(folder,'validation_'+c['id'],result),'elapsed_seconds':time.perf_counter()-begin}
        rows.append(row)
        print(f'{ds} validation {c["id"]}: N@20={row["means"]["N@20"]:.6f}',flush=True)
        del model,result; gc.collect()
    base,device=cheby_fit(graph,ds,cfg)
    oracle=check_device(base,device,history,cfg['chebycf'][ds]['phi'])
    for c in manifest['candidates'][ds]:
        if c['family']!='chebycf': continue
        device.set_parameters(phi=c['phi'],alpha=c['alpha'])
        result=evaluate_model(device,history,truth,batch_size=cfg['batch_size'])
        row={**c,**save_evaluation(folder,'validation_'+c['id'],result)}
        rows.append(row)
        print(f'{ds} validation {c["id"]}: N@20={row["means"]["N@20"]:.6f}',flush=True)
        del result
    write(folder/'validation.json',{'rows':rows,'cheby_fit_metadata':base.metadata(),
          'cheby_fit_seconds':base.fit_seconds,'device_checks':oracle})
    winners={family:min([r for r in rows if r['family']==family],
                        key=lambda r:(-r['means']['N@20'],-r['means']['R@20'],r['id']))
             for family in ('p3alpha','rp3beta','chebycf')}
    write(folder/'selection.json',{'frozen_utc':now(),'winners':winners,
          'selection_uses_only_validation':True,'benchmark_target_arrays_opened':False,
          'validation_sha256':digest(folder/'validation.json')})
    selection_sha=digest(folder/'selection.json')
    del base,device,graph,history,truth; gc.collect(); torch.cuda.empty_cache()
    print(f'{ds}: selections frozen; opening original benchmark target arrays',flush=True)
    history=fit if ds!='ml20m' else csr(sp.load_npz(DATA/filenames(ds)[1]))
    truth=csr(sp.load_npz(DATA/filenames(ds)[2]))
    assert history.shape==truth.shape and fit.shape[1]==history.shape[1]
    assert not history.multiply(truth).nnz
    test_rows=[]
    for family in ('p3alpha','rp3beta','chebycf'):
        c=winners[family]
        if family=='chebycf':
            base,model=cheby_fit(fit,ds,cfg)
            oracle=check_device(base,model,history,[c['phi']])
            model.set_parameters(phi=c['phi'],alpha=c['alpha'])
            info={'fitted_cpu_representation':base.metadata(),'scoring_device':model.metadata(),
                  'device_checks':oracle,'fit_seconds':base.fit_seconds,
                  'parameter_note':'CPU fit metadata describes shared representation construction; selected phi/alpha are applied by scoring_device and selected_candidate.'}
        else:
            model=RandomWalkReference(alpha=c['alpha'],beta=c['beta']).fit(fit)
            info=model.metadata()
        progress=ProgressModel(model,f'{ds} test {family}',history.shape[0])
        result=evaluate_model(progress,history,truth,batch_size=cfg['batch_size'])
        row={'dataset':ds,'family':family,'selected_candidate':c,'metadata':info,
             **save_evaluation(folder,'test_'+family,result)}
        write(folder/('test_'+family+'.json'),row); test_rows.append(row)
        print(f'{ds} TEST {family}: {row["means"]}',flush=True)
        del model,progress,result; gc.collect()
        if family=='chebycf': del base
        torch.cuda.empty_cache()
    assert digest(folder/'selection.json')==selection_sha
    write(folder/'completed.json',{'completed_utc':now(),'selection_sha256':selection_sha,
          'test_rows':test_rows,'fit_shape':list(fit.shape),'benchmark_users':history.shape[0],
          'benchmark_valid_users':int((np.diff(truth.indptr)>0).sum()),
          'data_sha256':{f:manifest['data_sha256'][f] for f in set(filenames(ds))}})


def summarize(output):
    m=read(output/'manifest.json'); rows=[]
    for ds in m['config']['datasets']:
        done=read(output/ds/'completed.json')
        assert digest(output/ds/'selection.json')==done['selection_sha256']
        for row in done['test_rows']:
            rows.append({'dataset':ds,'family':row['family'],'candidate_id':row['selected_candidate']['id'],
                         **row['means'],'n_valid_users':row['n_valid_users']})
    write(output/'summary.json',{'rows':rows,'all_datasets_complete':True,'manifest_sha256':digest(output/'manifest.json'),
          'note':'New bounded validation selections, same original test splits and full populations. No equal-budget comparison with historical methods is claimed.'})
    import csv
    with (output/'comparison.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','run','summarize'])
    p.add_argument('--dataset',choices=['lastfm','gowalla','yelp2018','amazon-book','ml20m'])
    p.add_argument('--output',type=Path,default=OUTPUT)
    a=p.parse_args()
    if a.command=='prepare': prepare(a.output)
    elif a.command=='run':
        if not a.dataset: p.error('--dataset required')
        run_one(a.output,a.dataset)
    else: summarize(a.output)


if __name__=='__main__': main()
