"""Frozen CSCWD coefficient calibration, using fresh fit-only user partitions.

No benchmark test files are read. Per-dataset parameter choices are written and
hashed before confirmation; all families have nine fixed tuning candidates.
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
from experiments.cscwd_split import prepare_cscwd_split
from experiments.calibrated_correction import CalibrationAdapter
from experiments.cscwd_baselines import MemGFGrid
from models.chebycf_reference import ChebyCFReference, AUTHOR_CONFIGS

CONFIG = ROOT/'configs/cscwd_calibration.json'
OUTPUT = ROOT/'results/cscwd_calibration_20261124'
SOURCES = ['scripts/run_cscwd_calibration.py','configs/cscwd_calibration.json',
 'experiments/calibrated_correction.py','experiments/cscwd_split.py','experiments/cscwd_baselines.py',
 'experiments/original_mechanism.py','experiments/paper_protocol.py','data/split.py',
 'models/proposed_model.py','models/mathematical_modules.py','models/structural_correction.py',
 'models/chebycf_reference.py','models/fast_kernels.c','trainers/optimizer.py',
 'configs/proposed_model.yaml','scripts/verify_memgf_reference.py',
 'results/verification_20261123/sources/official_utils.py',
 'results/verification_20261123/sources/official_models.py',
 'results/verification_20261123/sources/memgf_commit.json']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def source_hashes():
    paths=[ROOT/p for p in SOURCES]
    paths += [p for p in (ROOT/'models').glob('libfast_kernels.*') if p.suffix in ('.dll','.so','.dylib')]
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted(paths)}


def original_config(dataset):
    cfg=dict(yaml.safe_load((ROOT/'configs/proposed_model.yaml').read_text(encoding='utf-8'))['datasets'][dataset])
    cfg.pop('batch_size',None)
    return cfg


def excluded_users(dataset):
    if dataset!='lastfm':
        path=ROOT/f'results/paper_v2_20261124/splits/{dataset}_seed20261125/user_ids.npy'
        return np.load(path,allow_pickle=False), {'path':str(path.relative_to(ROOT)),'sha256':digest(path),'scope':'entire previous validation pool'}
    # The pilot contains the actually evaluated 256-user pool, not the full
    # separately prepared and unexecuted LastFM campaign.
    path=ROOT/'results/paper_v2_pilot_20261124/splits/lastfm_seed20261125/user_ids.npy'
    return np.load(path,allow_pickle=False), {'path':str(path.relative_to(ROOT)),'sha256':digest(path),'scope':'executed 256-user pilot pool'}


def candidates(cfg,dataset):
    base=original_config(dataset)
    rows=[]
    for family,spec in cfg['families'].items():
        betas=cfg['normalized_beta'] if spec['mode']=='norm' else [v*base['w2_loc'] for v in cfg['raw_beta_multipliers']]
        for i,beta in enumerate(betas):
            for j,mult in enumerate(cfg['spectral_weight_multipliers']):
                rows.append({'id':f'{family}_b{i}g{j}','family':family,'kind':'calibrated',**spec,
                             'beta':beta,'gamma':mult*base['w2_spec'],'damping':'unit'})
    cc=AUTHOR_CONFIGS[dataset]
    alphas=cfg['chebycf']['lastfm_alpha'] if dataset=='lastfm' else cfg['chebycf']['alpha']
    for i,mult in enumerate(cfg['chebycf']['phi_multipliers']):
        for j,alpha in enumerate(alphas):
            rows.append({'id':f'chebycf_p{i}a{j}','family':'chebycf','kind':'chebycf','phi':cc['phi']*mult,'alpha':alpha})
    for i,power in enumerate(cfg['memgf']['powers']):
        for j,order in enumerate(cfg['memgf']['orders']):
            rows.append({'id':f'memgf_p{i}o{j}','family':'memgf','kind':'memgf','power':power,'order':order})
    return rows


def choose(rows,means):
    if means.shape!=(len(rows),4) or not np.isfinite(means).all():
        raise ValueError('Invalid tuning means')
    winners={}
    for family in sorted({r['family'] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r['family']==family]
        best=min(ix,key=lambda i:(-means[i,3],-means[i,2],rows[i]['id']))
        winners[family]={**rows[best],'tuning_means':dict(zip(METRIC_NAMES,means[best].tolist()))}
    return winners


def prepare(output):
    cfg=read(CONFIG)
    if cfg['holdout']!=.2 or cfg['damping']!='unit' or cfg['threads']!=1:
        raise ValueError('Manifest disagrees with fixed execution policy')
    if any(cfg['chebycf']['K']!=AUTHOR_CONFIGS[d]['K'] for d in cfg['datasets']):
        raise ValueError('ChebyCF order disagrees with its execution configuration')
    manifest={'created_utc':now(),'config':cfg,'sources':source_hashes(),'datasets':{},
              'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__}}
    for i,dataset in enumerate(cfg['datasets']):
        excluded,provenance=excluded_users(dataset)
        spec=cfg['populations'][dataset]
        directory=output/dataset/'split'
        split=prepare_cscwd_split(dataset,directory,seed=cfg['split_seed']+i,
              tuning_users=spec['tuning_users'],confirmation_users=spec['confirmation_users'],
              excluded_user_ids=excluded)
        rows=candidates(cfg,dataset)
        counts={family:sum(r['family']==family for r in rows) for family in {r['family'] for r in rows}}
        if set(counts.values())!={cfg['selection']['candidates_per_family']}:
            raise ValueError('Unequal candidate counts')
        manifest['datasets'][dataset]={'split_manifest_sha256':digest(directory/'manifest.json'),
             'partition_sha256':digest(directory/'partition.npz'),'exclusion':provenance,
             'original_config':original_config(dataset),'candidates':rows,'family_counts':counts,
             'fit_sha256':split['split_fit_sha256'],'fit_shape':split['files']['fit']['shape'],
             'fit_nnz':split['files']['fit']['nnz']}
        print(dataset,'PREPARED',flush=True)
    write(output/'manifest.json',manifest)
    for rel,expected in manifest['sources'].items():
        p=output/'sources'/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        content=(ROOT/rel).read_bytes()
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError('Source changed while freezing')
        with p.open('xb') as f:f.write(content)
    print('FROZEN',flush=True)


def verified(output):
    m=read(output/'manifest.json')
    if source_hashes()!=m['sources']:
        raise ValueError('Frozen experiment source changed')
    for rel,expected in m['sources'].items():
        if digest(output/'sources'/rel)!=expected:
            raise ValueError('Archived execution source changed')
    for dataset,entry in m['datasets'].items():
        split=output/dataset/'split'
        if digest(split/'manifest.json')!=entry['split_manifest_sha256'] or digest(split/'partition.npz')!=entry['partition_sha256']:
            raise ValueError('Split or population changed')
        if digest(ROOT/entry['exclusion']['path'])!=entry['exclusion']['sha256']:
            raise ValueError('Exclusion source changed')
        sm=read(split/'manifest.json')
        for role in ('partition','excluded_user_ids'):
            e=sm['files'][role]
            if digest(split/e['name'])!=e['sha256']:
                raise ValueError('Split auxiliary file changed')
        with np.load(split/'partition.npz',allow_pickle=False) as p:
            users=np.load(split/'user_ids.npy',allow_pickle=False)
            excluded=np.load(split/sm['files']['excluded_user_ids']['name'],allow_pickle=False)
            if not np.array_equal(excluded,np.unique(np.load(ROOT/entry['exclusion']['path'],allow_pickle=False))):
                raise ValueError('Excluded population does not match its source')
            if np.intersect1d(users,excluded).size:
                raise ValueError('Previously used users entered this study')
            allrows=np.concatenate([p['tune_rows'],p['confirm_rows']])
            if not np.array_equal(np.sort(allrows),np.arange(len(users))):
                raise ValueError('Tune/confirmation rows do not partition the pool')
            for stage,key in [('tune','tuning_users'),('confirm','confirmation_users')]:
                if len(p[stage+'_rows'])!=m['config']['populations'][dataset][key] or not np.array_equal(p[stage+'_user_ids'],users[p[stage+'_rows']]):
                    raise ValueError('Partition identity or size mismatch')
    return m


class FixedScores:
    def __init__(self,s):self.s=s
    def predict_batch(self,h):return self.s


def evaluate_stage(adapter,cheby,memgf,history,truth,user_ids,rows,cfg,dataset,stage):
    n=history.shape[0]
    metrics=np.empty((len(rows),n,4),dtype=np.float64)
    top20=np.empty((len(rows),n,20),dtype=np.int32)
    diagnostics={}
    timing={'shared_prepare':0.,'shared_cheby':0.,'shared_memgf':0.,'combination_and_evaluation':0.}
    phis=sorted({r['phi'] for r in rows if r['kind']=='chebycf'})
    native_error=None
    for start in range(0,n,cfg['batch_size']):
        end=min(start+cfg['batch_size'],n)
        h,t=history[start:end],truth[start:end]
        begin=time.perf_counter()
        parts=adapter.prepare_batch(h,user_ids=user_ids[start:end])
        timing['shared_prepare']+=time.perf_counter()-begin
        begin=time.perf_counter()
        cheby_parts=cheby.components(h,phis) if phis else None
        timing['shared_cheby']+=time.perf_counter()-begin
        begin=time.perf_counter()
        memparts=memgf.score_batch(h) if any(r['kind']=='memgf' for r in rows) else None
        onehop=memgf.onehop_batch(h) if any(r['kind']=='onehop' for r in rows) else None
        timing['shared_memgf']+=time.perf_counter()-begin
        begin=time.perf_counter()
        if start==0:
            own=adapter.original_score(parts)
            native=adapter.model.predict_batch(h)
            native_error=float(np.max(np.abs(own-native)))
            if not np.array_equal(own,native):raise ValueError('Original score parity failed')
        for i,row in enumerate(rows):
            if row['kind']=='calibrated':
                prepared=adapter.prepare_policy(parts,row['policy'],row['mode'],
                      m_keep=adapter.config['m_keep'],random_seed=cfg['random_support_seed'])
                score=adapter.score_policy(prepared,row['beta'],row['gamma'],damping=row['damping'])
                if stage=='confirm':
                    for key in ('raw_local_norm','local_norm','b2_norm','normalization_scale','zero_local','support_counts','support_edge_work'):
                        diagnostics.setdefault(row['id'],{}).setdefault(key,[]).extend(np.asarray(prepared['diagnostics'][key]).tolist())
            elif row['kind']=='chebycf':
                score=cheby_parts['polynomial'][row['phi']]+row['alpha']*cheby_parts['ideal']
            elif row['kind']=='memgf':score=memparts[row['power'],row['order']]
            elif row['kind']=='onehop':score=onehop
            elif row['kind']=='original':score=adapter.original_score(parts)
            else:raise ValueError('Unknown candidate kind')
            result=evaluate_model(FixedScores(score),h,t,batch_size=len(user_ids[start:end]))
            if not result['valid_mask'].all():raise ValueError('Empty truth')
            metrics[i,start:end]=result['metrics']
            top20[i,start:end]=result['top20']
        timing['combination_and_evaluation']+=time.perf_counter()-begin
        if start==0 or end%256==0 or end==n:print(dataset,stage,f'{end}/{n}',flush=True)
    return metrics,top20,diagnostics,timing,native_error


def save_stage(directory,rows,metrics,top20,indices,users,diagnostics,timing,error):
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'per_user.npz').open('xb') as f:
        np.savez_compressed(f,metrics=metrics,top20=top20,rows=indices,user_ids=users,
                            candidate_ids=np.asarray([r['id'] for r in rows]))
    write(directory/'diagnostics.json',diagnostics)
    means=metrics.mean(axis=1)
    pd.DataFrame([{'id':r['id'],'family':r['family'],**dict(zip(METRIC_NAMES,mean))} for r,mean in zip(rows,means)]).to_csv(directory/'means.csv',index=False)
    write(directory/'result.json',{'completed_utc':now(),'candidates':rows,'n_users':len(users),
          'means':means.tolist(),'per_user_sha256':digest(directory/'per_user.npz'),
          'diagnostics_sha256':digest(directory/'diagnostics.json'),'timing':timing,
          'timing_scope':'Shared intermediates; not independent deployment speed',
          'native_default_max_abs_error':error})


def confirmation_rows(selection):
    rows=[{**row,'id':family} for family,row in selection.items()]
    rows += [{'id':'original','family':'original','kind':'original'},
             {'id':'first_order','family':'first_order','kind':'onehop'}]
    candidate=selection['normalized_topm']
    rows += [{**candidate,'id':'no_local_selected','family':'no_local_selected','beta':0.},
             {**candidate,'id':'no_spectral_selected','family':'no_spectral_selected','gamma':0.},
             {**candidate,'id':'original_damping_selected','family':'original_damping_selected','damping':'original'}]
    return rows


def run(output,dataset):
    manifest=verified(output)
    if dataset not in manifest['datasets']:raise ValueError('Undeclared dataset')
    directory=output/dataset
    if (directory/'completed.json').exists():
        load_completed(output,dataset,manifest)
        print(dataset,'ALREADY COMPLETE AND VERIFIED',flush=True)
        return
    write(directory/'started.json',{'started_utc':now(),'manifest_sha256':digest(output/'manifest.json')})
    cfg=manifest['config']
    fit,h,t,split=load_split(directory/'split')
    with np.load(directory/'split/partition.npz',allow_pickle=False) as p:
        tune,confirm=p['tune_rows'],p['confirm_rows']
        tune_users,confirm_users=p['tune_user_ids'],p['confirm_user_ids']
    begin=time.perf_counter()
    print(dataset,'fitting original complete model',flush=True)
    adapter=CalibrationAdapter(manifest['datasets'][dataset]['original_config']).fit(fit)
    fit_cm=time.perf_counter()-begin
    print(dataset,'fitting ChebyCF',flush=True)
    cc={**AUTHOR_CONFIGS[dataset],'seed':cfg['chebycf']['seed']}
    cheby=ChebyCFReference(**cc).fit(fit)
    print(dataset,'fitting MemGF operators',flush=True)
    memgf=MemGFGrid(alpha=.5,powers=tuple(cfg['memgf']['powers']),orders=tuple(cfg['memgf']['orders'])).fit(fit)
    write(directory/'fit_metadata.json',{'complete_model_fit_seconds':fit_cm,'cm':adapter.metadata(),
          'chebycf':cheby.metadata(),'chebycf_fit_seconds':cheby.fit_seconds,'memgf':memgf.metadata(),
          'fit_shape':list(fit.shape),'fit_nnz':int(fit.nnz)})
    rows=manifest['datasets'][dataset]['candidates']
    metrics,top20,diagnostics,timing,error=evaluate_stage(adapter,cheby,memgf,h[tune],t[tune],tune_users,rows,cfg,dataset,'tune')
    save_stage(directory/'tune',rows,metrics,top20,tune,tune_users,diagnostics,timing,error)
    selection=choose(rows,metrics.mean(axis=1))
    selected={'frozen_utc':now(),'manifest_sha256':digest(output/'manifest.json'),
              'tuning_result_sha256':digest(directory/'tune/result.json'),'selection':selection,
              'boundary':{family:{key:row[key] in (min(r[key] for r in rows if r['family']==family),max(r[key] for r in rows if r['family']==family))
                for key in ('beta','gamma','phi','alpha','power','order') if key in row} for family,row in selection.items()}}
    write(directory/'selection.json',selected)
    del metrics,top20,diagnostics
    confirmation=confirmation_rows(selection)
    write(directory/'confirmation_started.json',{'started_utc':now(),'selection_sha256':digest(directory/'selection.json')})
    metrics,top20,diagnostics,timing,error=evaluate_stage(adapter,cheby,memgf,h[confirm],t[confirm],confirm_users,confirmation,cfg,dataset,'confirm')
    save_stage(directory/'confirm',confirmation,metrics,top20,confirm,confirm_users,diagnostics,timing,error)
    write(directory/'completed.json',{'completed_utc':now(),'manifest_sha256':digest(output/'manifest.json'),
         'selection_sha256':digest(directory/'selection.json'),'tune_sha256':digest(directory/'tune/result.json'),
         'confirm_sha256':digest(directory/'confirm/result.json'),'fit_metadata_sha256':digest(directory/'fit_metadata.json')})
    print(dataset,'COMPLETE',flush=True)


def load_completed(output,dataset,manifest):
    d=output/dataset
    done=read(d/'completed.json')
    if done['manifest_sha256']!=digest(output/'manifest.json') or read(d/'started.json')['manifest_sha256']!=done['manifest_sha256']:
        raise ValueError('Run manifest mismatch')
    for field,rel in [('selection_sha256','selection.json'),('tune_sha256','tune/result.json'),('confirm_sha256','confirm/result.json'),('fit_metadata_sha256','fit_metadata.json')]:
        if digest(d/rel)!=done[field]:raise ValueError('Completion hash mismatch')
    sel=read(d/'selection.json')
    if sel['tuning_result_sha256']!=done['tune_sha256'] or sel['manifest_sha256']!=done['manifest_sha256']:
        raise ValueError('Selection receipt mismatch')
    if read(d/'confirmation_started.json')['selection_sha256']!=done['selection_sha256']:
        raise ValueError('Confirmation selection mismatch')
    with np.load(d/'split/partition.npz',allow_pickle=False) as p:
        partitions={k:p[k] for k in p.files}
    payload={}
    for stage in ('tune','confirm'):
        result=read(d/stage/'result.json')
        if digest(d/stage/'per_user.npz')!=result['per_user_sha256'] or digest(d/stage/'diagnostics.json')!=result['diagnostics_sha256']:
            raise ValueError('Per-user evidence changed')
        with np.load(d/stage/'per_user.npz',allow_pickle=False) as raw:
            metrics,ids=raw['metrics'],raw['candidate_ids'].tolist()
            if not np.array_equal(raw['rows'],partitions[stage+'_rows']) or not np.array_equal(raw['user_ids'],partitions[stage+'_user_ids']):
                raise ValueError('Stage user mapping changed')
            if raw['top20'].shape!=(len(ids),len(raw['rows']),20):raise ValueError('Top20 shape')
        expected=manifest['datasets'][dataset]['candidates'] if stage=='tune' else confirmation_rows(sel['selection'])
        if (result['candidates']!=expected or ids!=[r['id'] for r in expected]
                or result['n_users']!=len(partitions[stage+'_rows'])
                or metrics.shape!=(len(ids),result['n_users'],4) or not np.isfinite(metrics).all()
                or not np.array_equal(metrics.mean(axis=1),result['means'])):
            raise ValueError('Stage candidate identity or means mismatch')
        payload[stage]=(result,metrics,ids)
    if choose(payload['tune'][0]['candidates'],payload['tune'][1].mean(axis=1))!=sel['selection']:
        raise ValueError('Selection does not follow frozen tuning rule')
    return payload['confirm'],sel


def summarize(output):
    manifest=verified(output)
    cfg=manifest['config']
    tables,families,selections=[],{'primary':[],'secondary':[]},{}
    for di,dataset in enumerate(cfg['datasets']):
        (result,metrics,ids),sel=load_completed(output,dataset,manifest)
        selections[dataset]=sel
        vals={name:metrics[i,:,3] for i,name in enumerate(ids)}
        tables.extend({'dataset':dataset,'model':name,**dict(zip(METRIC_NAMES,mean))} for name,mean in zip(ids,metrics.mean(axis=1)))
        for fi,family in enumerate(families):
            for pi,(a,b) in enumerate(cfg[family+'_pairs']):
                delta=vals[a]-vals[b]
                p=float(stats.ttest_1samp(delta,0).pvalue) if np.std(delta)>0 else (1. if np.all(delta==0) else 0.)
                families[family].append({'dataset':dataset,'contrast':a+' - '+b,'paired_t_p':p,
                 'relative_delta_percent':float(100*delta.mean()/vals[b].mean()),
                 **bootstrap_delta(vals[a],vals[b],seed=cfg['split_seed']+100*di+20*fi+pi,n_boot=cfg['bootstrap_samples'])})
    for family,rows in families.items():
        if len(rows)!=cfg[family+'_holm_size']:raise ValueError('Declared family size changed')
        for row,p in zip(rows,holm([r['paired_t_p'] for r in rows])):
            row['holm_p']=float(p)
            row['positive_significant']=bool(row['mean_delta']>0 and p<.05)
        pd.DataFrame(rows).to_csv(output/(family+'_comparisons.csv'),index=False)
    pd.DataFrame(tables).to_csv(output/'confirmation_results.csv',index=False)
    write(output/'summary.json',{'completed_utc':now(),'means':tables,**families,'selections':selections,
      'scope':'Fresh fit-only calibration/confirmation; one split per dataset; bounded nine-candidate search; no original benchmark tests or real deployment'})
    print(pd.DataFrame(tables).to_string(index=False),flush=True)
    print(pd.DataFrame(families['primary']).to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','run','summarize'])
    p.add_argument('--dataset')
    p.add_argument('--output',type=Path,default=OUTPUT)
    args=p.parse_args()
    if args.stage=='prepare':prepare(args.output)
    elif args.stage=='run':run(args.output,args.dataset)
    else:summarize(args.output)


if __name__=='__main__':main()
