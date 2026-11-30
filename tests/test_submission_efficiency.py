"""Meaningful ranking correctness checks for the isolated timing adapter."""
import unittest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import scipy.sparse as sp
from experiments.paper_protocol import evaluate_model, prepare_split
from scripts.benchmark_submission_efficiency import rank_catalog, metrics_from_rankings, check_frozen

ROOT=Path(__file__).resolve().parents[1]


class Scores:
    def __init__(self, matrix):
        self.matrix=matrix
        self.next=0
    def predict_batch(self, history):
        start=self.next;self.next+=history.shape[0]
        return self.matrix[start:self.next].copy()


class EfficiencyRankingTest(unittest.TestCase):
    def test_ties_seen_masks_and_metrics_match_existing_evaluator(self):
        scores=np.random.default_rng(4).integers(0,4,(7,31)).astype(np.float32)
        history=sp.csr_matrix((np.ones(7*3),
            (np.repeat(np.arange(7),3),np.tile([0,7,30],7))),shape=scores.shape,dtype=np.float32)
        truth=sp.csr_matrix((np.ones(7*2),
            (np.repeat(np.arange(7),2),np.tile([2,29],7))),shape=scores.shape,dtype=np.float32)
        expected=evaluate_model(Scores(scores),history,truth,batch_size=3)
        actual,times=rank_catalog(Scores(scores),history,3)
        metrics,valid=metrics_from_rankings(actual,truth)
        np.testing.assert_array_equal(actual,expected['top20'])
        np.testing.assert_allclose(metrics,expected['metrics'],atol=1e-15,rtol=0)
        np.testing.assert_array_equal(valid,expected['valid_mask'])
        self.assertGreaterEqual(times['score_mask_top20_seconds'],times['full_catalog_score_seconds'])

    def test_fewer_than_twenty_and_zero_candidates_padding(self):
        scores=np.ones((2,5),dtype=np.float32)
        history=sp.csr_matrix(np.array([[1,0,1,0,0],[1,1,1,1,1]],dtype=np.float32))
        ranked,_=rank_catalog(Scores(scores),history,1)
        self.assertEqual(ranked[0,:3].tolist(),[1,3,4])
        self.assertTrue(np.all(ranked[0,3:]==-1))
        self.assertTrue(np.all(ranked[1]==-1))

    def test_nonfinite_score_is_rejected_before_ranking(self):
        with self.assertRaises(ValueError):
            rank_catalog(Scores(np.array([[0,np.nan]],dtype=np.float32)),sp.csr_matrix((1,2)),1)

    def test_serial_production_workers_and_input_tampering_guard(self):
        temporary=ROOT/'tmp'
        temporary.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='efficiency_unit_',dir=temporary) as name:
            work=Path(name).resolve()
            self.assertTrue(work.is_relative_to(temporary.resolve()))
            data=work/'data';data.mkdir()
            graph=(np.random.default_rng(92).random((10,31))<.3).astype(np.float32)
            graph[:,:3]=1
            sp.save_npz(data/'lastfm_train.npz',sp.csr_matrix(graph))
            split=work/'split'
            prepare_split('lastfm',split,seed=83,validation_users=3,data_dir=data)
            output=work/'output'
            script=ROOT/'scripts/benchmark_submission_efficiency.py'
            prepare=subprocess.run([sys.executable,str(script),'prepare','--split',str(split),
                '--dataset','lastfm','--budgets','2','3','--repeats','2','--eval-limit','3',
                '--batch-size','2','--output',str(output)],capture_output=True,text=True)
            self.assertEqual(prepare.returncode,0,prepare.stdout+prepare.stderr)
            run=subprocess.run([sys.executable,str(script),'run','--output',str(output)],
                capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            protocol=json.loads((output/'protocol.json').read_text())
            self.assertEqual([j['m_keep'] for j in protocol['schedule']],[2,3,3,2])
            records=[json.loads((output/'runs'/j['id']/'completed.json').read_text()) for j in protocol['schedule']]
            self.assertEqual(len({r['worker_pid'] for r in records}),4)
            self.assertTrue(all(r['fitted_from_scratch'] for r in records))
            self.assertTrue(all(r['memory_through_metrics']['peak_cuda_bytes'] is None for r in records))
            summary=json.loads((output/'summary.json').read_text())
            self.assertTrue(all(r['fit_samples']==r['rank_samples']==2 for r in summary['rows']))
            for entry in summary['rows']:
                self.assertEqual(entry['N@20_repeat_range'],0)
            with (split/'history.npz').open('ab') as stream:
                stream.write(b'tampered')
            with self.assertRaisesRegex(ValueError,'Frozen split changed'):
                check_frozen(output)


if __name__=='__main__':
    unittest.main()
