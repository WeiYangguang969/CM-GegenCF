"""Scientific protocol tests: leakage, exact ranking, paired inference and dropout."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.paper_protocol import (bootstrap_delta, csr32, drop_fit, drop_history,
                                        evaluate_model, holm, load_split, prepare_split)


def dense_oracle(scores, mask, truth):
    """Independent complete eligible-item sort, with no argpartition logic."""
    result = np.zeros((truth.shape[0], 4))
    discount = 1 / np.log2(np.arange(2, 22))
    for user in range(truth.shape[0]):
        relevant = np.flatnonzero(truth[user])
        if not len(relevant):
            continue
        candidates = np.flatnonzero(mask[user] == 0)
        order = sorted(candidates, key=lambda item: (-float(scores[user, item]), int(item)))[:20]
        hit = np.array([item in relevant for item in order])
        for k, rcol, ncol in ((10, 0, 1), (20, 2, 3)):
            result[user, rcol] = sum(hit[:k]) / len(relevant)
            result[user, ncol] = sum(float(v) * discount[i] for i, v in enumerate(hit[:k])) / sum(discount[:min(k, len(relevant))])
    return result


class FixedScores:
    def __init__(self, scores):
        self.scores = scores
        self.offset = 0
        self.batch_shapes = []

    def predict_batch(self, history):
        if history.dtype != np.float32 or not history.has_sorted_indices:
            raise AssertionError("Predictor must receive sorted float32 CSR")
        self.batch_shapes.append(history.shape)
        end = self.offset + history.shape[0]
        output = self.scores[self.offset:end]
        self.offset = end
        return output


class TestInputStructure(unittest.TestCase):
    def test_reject_invalid_sparse_indices_before_native_calls(self):
        for index in (-1, 3):
            with self.subTest(index=index):
                matrix = sp.csr_matrix(np.eye(3, dtype=np.float32))
                matrix.indices[0] = index
                with self.assertRaises(ValueError):
                    csr32(matrix)

    def test_data_checker_rejects_malformed_npz(self):
        from scripts.check_data import matrix as check_matrix
        with tempfile.TemporaryDirectory() as folder:
            matrix = sp.csr_matrix(np.eye(3, dtype=np.float32))
            matrix.indices[-1] = 3
            path = Path(folder) / "invalid.npz"
            sp.save_npz(path, matrix)
            with self.assertRaises(ValueError):
                check_matrix(path)


class TestPaperSplit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "source"
        self.data.mkdir()
        dense = np.zeros((9, 13), dtype=np.float32)
        for user in range(2, 9):
            dense[user, (np.arange(user) + user) % 12] = 1
        dense[1, 1] = 1
        self.source = sp.csr_matrix(dense)
        for name in ("lastfm_train.npz", "gowalla_train.npz", "yelp2018_train.npz", "amazon-book_train.npz", "ml20m_fit_train.npz"):
            sp.save_npz(self.data / name, self.source)

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_shared_splits_read_only_fit_and_reconstruct_edges(self):
        original_load = sp.load_npz
        for dataset in ("lastfm", "gowalla", "yelp2018", "amazon-book"):
            reads = []
            def guarded(path):
                reads.append(Path(path))
                self.assertNotIn("test", Path(path).name)
                return original_load(path)
            out = self.root / dataset
            with patch("experiments.paper_protocol.sp.load_npz", side_effect=guarded):
                manifest = prepare_split(dataset, out, seed=17, validation_users=10000, holdout=.2, data_dir=self.data)
            self.assertEqual(reads, [self.data / f"{dataset}_train.npz"])
            fit, history, truth, loaded = load_split(out)
            users = np.load(out / "user_ids.npy")
            np.testing.assert_array_equal(users, np.arange(2, 9))
            self.assertEqual(fit.shape, self.source.shape)
            self.assertEqual(history.shape, (7, 13))
            self.assertEqual((history + truth != self.source[users]).nnz, 0)
            self.assertEqual((history != fit[users]).nnz, 0)
            self.assertEqual(history.multiply(truth).nnz, 0)
            self.assertEqual(fit.nnz + truth.nnz, self.source.nnz)
            self.assertEqual(manifest, loaded)
            self.assertEqual(manifest["split_fit_sha256"], manifest["files"]["fit"]["sha256"])

    def test_ml_user_disjointness_mapping_and_determinism(self):
        first, second = self.root / "ml_a", self.root / "ml_b"
        for output in (first, second):
            prepare_split("ml20m", output, seed=31, validation_users=3, data_dir=self.data)
        fit, history, truth, manifest = load_split(first)
        other = load_split(second)
        users = np.load(first / "user_ids.npy")
        fit_ids = np.array(manifest["row_mapping"]["fit_source_user_ids"])
        self.assertEqual(np.intersect1d(users, fit_ids).size, 0)
        np.testing.assert_array_equal(np.sort(np.concatenate((users, fit_ids))), np.arange(9))
        self.assertEqual((fit != self.source[fit_ids]).nnz, 0)
        self.assertEqual((history + truth != self.source[users]).nnz, 0)
        self.assertEqual(fit.shape[1], 13)  # Retain the globally cold last item.
        for a, b in zip((fit, history, truth), other[:3]):
            self.assertEqual((a != b).nnz, 0)

    def test_no_overwrite_and_hash_tampering(self):
        out = self.root / "sealed"
        prepare_split("lastfm", out, validation_users=3, data_dir=self.data)
        before = (out / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_split("lastfm", out, seed=99, data_dir=self.data)
        self.assertEqual(before, (out / "manifest.json").read_bytes())
        with (out / "history.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            load_split(out)

    def test_reject_changed_source_and_forged_row_mapping(self):
        out = self.root / "mapped"
        prepare_split("ml20m", out, validation_users=3, data_dir=self.data)
        path = out / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["row_mapping"]["fit_source_user_ids"][0] = manifest["row_mapping"]["evaluation_source_user_ids"][0]
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            load_split(out)
        out = self.root / "source_changed"
        prepare_split("lastfm", out, validation_users=3, data_dir=self.data)
        with (self.data / "lastfm_train.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "source"):
            load_split(out)

    def test_invalid_split_parameters_and_no_eligible_users(self):
        for params in ({"holdout": 0}, {"holdout": 1}, {"validation_users": 0}, {"seed": -1}):
            with self.assertRaises(ValueError):
                prepare_split("lastfm", self.root / "bad", data_dir=self.data, **params)
        sp.save_npz(self.data / "lastfm_train.npz", sp.eye(4, format="csr"))
        with self.assertRaisesRegex(ValueError, "at least two"):
            prepare_split("lastfm", self.root / "ineligible", data_dir=self.data)


class TestPaperEvaluation(unittest.TestCase):
    def test_full_catalog_metrics_batching_ties_and_empty_users(self):
        rng = np.random.default_rng(41)
        scores = rng.integers(-3, 4, (8, 37)).astype(np.float64)
        mask = (rng.random((8, 37)) < .3).astype(np.float32)
        mask[0] = 0  # Empty history with truth must be included.
        mask[1, :34] = 1  # Fewer than ten eligible candidates.
        mask[2] = 1  # All seen, empty truth.
        truth = ((rng.random((8, 37)) < .2) & (mask == 0)).astype(np.float32)
        truth[0, 0] = 1
        truth[3] = 0
        scores[mask != 0] = 99999  # Masking must suppress the highest scores.
        reference = dense_oracle(scores, mask, truth)
        for batch in (1, 3, 20):
            model = FixedScores(scores)
            result = evaluate_model(model, sp.csr_matrix(mask), sp.csr_matrix(truth), batch_size=batch)
            np.testing.assert_allclose(result["metrics"], reference, rtol=0, atol=1e-14)
            valid = truth.sum(axis=1) > 0
            np.testing.assert_array_equal(result["valid_mask"], valid)
            np.testing.assert_allclose(list(result["means"].values()), reference[valid].mean(axis=0))
            self.assertEqual(result["n_users"], 8)
            self.assertEqual(result["n_valid_users"], int(valid.sum()))
            self.assertEqual(result["top20"].dtype, np.int32)
            self.assertEqual(result["top20"].shape, (8, 20))
            for user in range(8):
                candidates = np.flatnonzero(mask[user] == 0)
                ranked = sorted(candidates, key=lambda item: (-scores[user, item], item))[:20]
                expected_top = np.full(20, -1, dtype=np.int32)
                expected_top[:len(ranked)] = ranked
                np.testing.assert_array_equal(result["top20"][user], expected_top)
            self.assertTrue(all(shape[0] <= batch for shape in model.batch_shapes))
            self.assertGreaterEqual(result["score_seconds"], 0)
            self.assertGreaterEqual(result["metric_seconds"], 0)

    def test_clean_mask_preserves_dropout_candidates(self):
        clean = np.zeros((1, 30), dtype=np.float32)
        clean[0, :20] = 1
        dropped = sp.csr_matrix(clean * 0)
        truth = np.zeros_like(clean)
        truth[0, 29] = 1
        scores = np.zeros_like(clean)
        scores[0, :20] = 100
        scores[0, 29] = 50
        masked = evaluate_model(FixedScores(scores), dropped, sp.csr_matrix(truth), mask_history=sp.csr_matrix(clean))
        unmasked = evaluate_model(FixedScores(scores), dropped, sp.csr_matrix(truth))
        self.assertEqual(masked["means"]["R@20"], 1)
        self.assertEqual(unmasked["means"]["R@20"], 0)
        self.assertFalse(np.isin(masked["top20"], np.arange(20)).any())

    def test_invalid_scores_shapes_masks_and_all_empty_truth_are_rejected(self):
        history = sp.csr_matrix((2, 5), dtype=np.float32)
        truth = sp.csr_matrix(([1., 1.], ([0, 1], [3, 4])), shape=(2, 5))
        for scores in (np.zeros((1, 5)), np.zeros((2, 4)), np.full((2, 5), np.nan), np.full((2, 5), np.inf)):
            with self.assertRaises(ValueError):
                evaluate_model(FixedScores(scores), history, truth)
        with self.assertRaises(ValueError):
            evaluate_model(FixedScores(np.zeros((2, 5))), history, truth, mask_history=sp.csr_matrix((1, 5)))
        with self.assertRaises(ValueError):
            evaluate_model(FixedScores(np.zeros((2, 5))), truth, truth)
        with self.assertRaises(ValueError):
            evaluate_model(FixedScores(np.zeros((2, 5))), history, history)

    def test_extreme_finite_scores_and_score_fallback(self):
        values = np.array([[-1e250, -2e250, -3e250, -4e250, -5e250]])
        class ScoreOnly:
            def score(self, history):
                return values
        history = sp.csr_matrix((1, 5))
        truth = sp.csr_matrix(([1.], ([0], [0])), shape=(1, 5))
        result = evaluate_model(ScoreOnly(), history, truth)
        self.assertEqual(result["means"]["N@10"], 1)


class TestPaperStatisticsAndDropout(unittest.TestCase):
    def test_paired_bootstrap_is_reproducible_and_uses_shared_user_indices(self):
        b = np.array([.1, .2, .3, .4, .5])
        a = b + .125
        result = bootstrap_delta(a, b, seed=3, n_boot=100)
        self.assertAlmostEqual(result["mean_delta"], .125)
        np.testing.assert_allclose(result["ci95"], [.125, .125])
        self.assertEqual(result, bootstrap_delta(a, b, seed=3, n_boot=100))
        variable = bootstrap_delta(np.array([0., 1., 4.]), np.zeros(3), seed=4, n_boot=101)
        rng = np.random.default_rng(4)
        oracle = np.array([np.mean(np.array([0., 1., 4.])[rng.integers(0, 3, 3)]) for _ in range(101)])
        np.testing.assert_allclose(variable["ci95"], np.quantile(oracle, [.025, .975]))
        for a, b in (([], []), ([1], [1, 2]), ([np.nan], [0]), ([[1]], [[0]])):
            with self.assertRaises(ValueError):
                bootstrap_delta(a, b)
        with self.assertRaises(ValueError):
            bootstrap_delta([1e308, 1e308], [0, 0], n_boot=2)

    def test_holm_monotonicity_original_order_and_validation(self):
        np.testing.assert_allclose(holm([.03, .01, .04, .001]), [.06, .03, .06, .004])
        np.testing.assert_allclose(holm([.5, .5, 1]), [1, 1, 1])
        self.assertEqual(holm([]).size, 0)
        for bad in ([np.nan], [-.1], [1.1], [[.1]]):
            with self.assertRaises(ValueError):
                holm(bad)

    def test_dropout_roles_preserve_mapping_and_never_mutate_source(self):
        original = sp.csr_matrix(np.ones((4, 6), dtype=np.float32))
        for fn in (drop_history, drop_fit):
            a, b = fn(original, .5, 7), fn(original, .5, 7)
            self.assertEqual(a.shape, original.shape)
            self.assertEqual(a.nnz, 12)
            self.assertEqual((a != b).nnz, 0)
            self.assertEqual(fn(original, 1, 7).nnz, 0)
            self.assertEqual(fn(original, 0, 7).nnz, 24)
            self.assertEqual(original.nnz, 24)
            with self.assertRaises(ValueError):
                fn(original, 1.1, 7)
        # Training-graph dropout does not modify a separately retained clean query.
        query = original.copy()
        drop_fit(original, 1, 9)
        self.assertEqual(query.nnz, 24)

    def test_csr32_native_indices_and_nonfinite_rejection(self):
        result = csr32(sp.coo_matrix(([1., 0., 2.], ([1, 0, 0], [0, 1, 0])), shape=(3, 4)))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.indices.dtype, np.int32)
        self.assertEqual(result.indptr.dtype, np.int32)
        self.assertTrue(result.has_canonical_format)
        self.assertEqual(result.shape, (3, 4))
        self.assertEqual(result.nnz, 2)
        self.assertEqual(csr32(result.tolil()).nnz, 2)
        for value in (np.nan, np.inf, 1e100):
            with self.assertRaises(ValueError):
                csr32(sp.csr_matrix([[value]]))

    def test_dropout_sets_are_nested_across_fractions_for_each_seed(self):
        source = sp.csr_matrix(np.ones((10, 10), dtype=np.float32))
        for fn in (drop_history, drop_fit):
            retained_low = fn(source, .1, 17)
            retained_high = fn(source, .3, 17)
            dropped_low, dropped_high = source - retained_low, source - retained_high
            self.assertEqual(dropped_low.nnz, 10)
            self.assertEqual(dropped_high.nnz, 30)
            self.assertEqual(dropped_low.multiply(dropped_high).nnz, dropped_low.nnz)
            self.assertEqual(retained_low.multiply(retained_high).nnz, retained_high.nnz)
            self.assertEqual((retained_high != fn(source, .3, 17)).nnz, 0)
            self.assertGreater((retained_high != fn(source, .3, 18)).nnz, 0)
            self.assertEqual(source.nnz, 100)


if __name__ == "__main__":
    unittest.main()
