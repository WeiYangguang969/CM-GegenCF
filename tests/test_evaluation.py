import unittest
import numpy as np
import scipy.sparse as sp
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import evaluate_single_model_full_ranking
from evaluation.significance import compute_significance_tests, holm_bonferroni_correction

class TestEvaluationMetrics(unittest.TestCase):
    def test_exact_top20_metrics_and_significance(self):
        R_tr = sp.csr_matrix((10, 30), dtype=np.float32)
        rows = np.arange(10, dtype=np.int32)
        cols = np.arange(10, dtype=np.int32)
        vals = np.ones(10, dtype=np.float32)
        R_ts = sp.csr_matrix((vals, (rows, cols)), shape=(10, 30), dtype=np.float32)
        R_tr.sort_indices()
        R_ts.sort_indices()

        S = np.zeros((10, 30), dtype=np.float32)
        for u in range(10):
            S[u, u] = 10.0

        r10, n10, r20, n20 = evaluate_single_model_full_ranking(S, R_tr, R_ts)
        self.assertAlmostEqual(float(np.mean(r10)), 1.0, places=5)
        self.assertAlmostEqual(float(np.mean(n10)), 1.0, places=5)
        self.assertAlmostEqual(float(np.mean(r20)), 1.0, places=5)
        self.assertAlmostEqual(float(np.mean(n20)), 1.0, places=5)

        rng = np.random.default_rng(42)
        a = np.ones(50, dtype=np.float64) * 0.25 + rng.normal(0, 0.01, size=50)
        b = np.ones(50, dtype=np.float64) * 0.20 + rng.normal(0, 0.01, size=50)
        sig = compute_significance_tests(a, b, n_bootstrap=200, seed=42)
        self.assertLess(sig["p_value_ttest"], 1e-5)
        adj = holm_bonferroni_correction([sig["p_value_ttest"], 0.04])
        self.assertEqual(len(adj), 2)

if __name__ == "__main__":
    unittest.main()
