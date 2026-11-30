"""Independently recompute saved-ranking metrics and serial execution evidence.

This audit does not regenerate the production model's scores or establish that
no unrelated OS process used CPU. It checks the recorded controller schedule,
frozen files, complete-model records, rank validity and repeated rankings.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def run(output):
    output=Path(output).resolve()
    protocol=read(output/'protocol.json')
    execution=read(output/'execution.json')
    summary=read(output/'summary.json')
    summary_sources={key.replace('\\','/'):value for key,value in summary['source_records'].items()}
    protocol_sha=sha(output/'protocol.json')
    assert summary['protocol_sha256']==protocol_sha
    for rel,expected in protocol['sources'].items():
        assert sha(ROOT/rel)==sha(output/'sources'/rel)==expected,rel
    for absolute,expected in protocol['split_files'].items():
        assert sha(absolute)==expected,absolute
    split=Path(protocol['split_directory'])
    manifest=read(split/'manifest.json')
    selected=np.load(split/manifest['files']['user_ids']['name'],allow_pickle=False)[:protocol['evaluation_limit']]
    assert hashlib.sha256(np.ascontiguousarray(selected,dtype='<i8').tobytes()).hexdigest()==protocol['selected_user_ids_le_i64_sha256']
    history=sp.load_npz(split/manifest['files']['history']['name']).tocsr()[:len(selected)]
    truth=sp.load_npz(split/manifest['files']['truth']['name']).tocsr()[:len(selected)]
    assert history.shape==truth.shape and history.multiply(truth).nnz==0
    jobs=execution['jobs']
    assert [j['id'] for j in jobs]==[j['id'] for j in protocol['schedule']]
    assert all(j['returncode']==0 for j in jobs)
    for j in jobs:
        assert j['controller_monotonic_ended_ns']>j['controller_monotonic_started_ns']
        assert datetime.fromisoformat(j['ended_utc'])>datetime.fromisoformat(j['started_utc'])
    for previous,current in zip(jobs,jobs[1:]):
        assert current['controller_monotonic_started_ns']>=previous['controller_monotonic_ended_ns']
        assert datetime.fromisoformat(current['started_utc'])>=datetime.fromisoformat(previous['ended_utc'])
    first_rankings={}
    first_metrics={}
    pids=[]
    records=[]
    checked_rank_lists=checked_metrics=0
    max_error=0.0
    discount=[1/np.log2(k+2) for k in range(20)]
    for job,execution_job in zip(protocol['schedule'],jobs):
        folder=output/'runs'/job['id']
        record=read(folder/'completed.json')
        started=read(folder/'started.json')
        assert record['protocol_sha256']==started['protocol_sha256']==protocol_sha
        assert record['job']==started['job']==job
        assert record['worker_pid']==started['pid']
        assert sha(folder/'rankings.npz')==record['rankings_sha256']
        assert sha(folder/'completed.json')==summary_sources[f"runs/{job['id']}/completed.json"]
        assert record['fitted_from_scratch'] and record['model_parameters']['m_keep']==job['m_keep']
        assert record['model_parameters']=={**protocol['model_parameters'],'m_keep':job['m_keep']}
        assert record['memory_through_metrics']['peak_cuda_bytes'] is None
        assert not record['memory_through_metrics']['gpu_used']
        assert all(p['num_threads']==protocol['threads'] for p in record['hardware']['threadpools'])
        assert record['full_fit_to_first_rank_seconds']>=record['fit_seconds']+record['ranks'][0]['score_mask_top20_seconds']
        pids.append(record['worker_pid'])
        with np.load(folder/'rankings.npz',allow_pickle=False) as arrays:
            assert np.array_equal(arrays['user_ids'],selected)
            ranks=arrays['top20'];metrics=arrays['metrics']
            assert ranks.shape==(job['rank_repeats'],len(selected),20)
            assert metrics.shape==(job['rank_repeats'],len(selected),4)
            recomputed=np.zeros_like(metrics)
            for rep in range(len(ranks)):
                for user, ranking in enumerate(ranks[rep]):
                    seen=set(history.indices[history.indptr[user]:history.indptr[user+1]].tolist())
                    relevant=set(truth.indices[truth.indptr[user]:truth.indptr[user+1]].tolist())
                    assert relevant
                    valid=ranking[ranking>=0].tolist()
                    assert len(valid)==min(20,history.shape[1]-len(seen))
                    assert len(set(valid))==len(valid) and all(i<history.shape[1] for i in valid)
                    assert not (set(valid)&seen)
                    assert np.all(ranking[len(valid):]==-1)
                    for k,rcol,ncol in [(10,0,1),(20,2,3)]:
                        hits=[i in relevant for i in valid[:k]]
                        recomputed[rep,user,rcol]=sum(hits)/len(relevant)
                        recomputed[rep,user,ncol]=sum(d for d,hit in zip(discount,hits) if hit)/sum(discount[:min(k,len(relevant))])
                means=recomputed[rep].mean(axis=0)
                declared=record['ranks'][rep]['means']
                np.testing.assert_allclose(means,[declared[k] for k in ('R@10','N@10','R@20','N@20')],atol=1e-14,rtol=0)
            error=float(np.max(np.abs(recomputed-metrics)))
            assert error<=1e-14
            max_error=max(max_error,error)
            checked_rank_lists+=ranks.shape[0]*len(selected)
            checked_metrics+=metrics.size
            key=job['m_keep']
            if key not in first_rankings:
                first_rankings[key]=ranks[0].copy()
                first_metrics[key]=metrics[0].copy()
            for rep in range(len(ranks)):
                assert np.array_equal(first_rankings[key],ranks[rep])
                assert np.array_equal(first_metrics[key],metrics[rep])
        records.append(record)
    assert len(set(pids))==len(pids)
    for row in summary['rows']:
        same=[r for r in records if r['job']['m_keep']==row['m_keep']]
        ranks=[r for s in same for r in s['ranks']]
        assert row['fit_samples']==len(same) and row['rank_samples']==len(ranks)
        for key in ('fit_seconds','full_fit_to_first_rank_seconds'):
            assert row[key+'_median']==statistics.median(s[key] for s in same)
        for key in ('score_mask_top20_seconds','full_catalog_score_seconds'):
            assert row[key+'_median']==statistics.median(s[key] for s in ranks)
        assert row['N@20_median']==statistics.median(s['means']['N@20'] for s in ranks)
        assert row['R@20_median']==statistics.median(s['means']['R@20'] for s in ranks)
        assert row['peak_process_rss_mib_max']==max(s['memory_through_metrics']['process_peak_rss_bytes'] for s in same)/2**20
    audit={
        'status':'passed_saved_rankings_and_serial_production_benchmark_audit',
        'protocol_sha256':protocol_sha,'execution_sha256':sha(output/'execution.json'),
        'summary_sha256':sha(output/'summary.json'),'summary_csv_sha256':sha(output/'summary.csv'),
        'auditor_sha256':sha(Path(__file__)),'worker_count':len(jobs),'distinct_worker_processes':len(set(pids)),
        'nonoverlap_verified_by_controller_monotonic_intervals':True,
        'nonoverlap_verified_by_controller_utc_intervals':True,
        'saved_rank_lists_checked':checked_rank_lists,'scalar_metrics_recomputed':checked_metrics,
        'max_abs_metric_error':max_error,'all_repeats_bitwise_identical_rankings_and_metrics':True,
        'unchanged_frozen_sources':len(protocol['sources']),
        'gpu_memory_reported_as_not_applicable':True,
        'scope':'Recomputed metrics from saved full-catalog Top20; verified frozen source/input hashes, thread settings, own-worker timing nonoverlap, summary medians, RSS and within-M repeat determinism. Did not independently regenerate model scores or prove absence of unrelated OS workloads.'}
    with (output/'independent_audit.json').open('x',encoding='utf-8') as stream:
        json.dump(audit,stream,indent=2);stream.write('\n')
    print(json.dumps(audit))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
