"""Isolation and reproducibility checks for new CSCWD fit-only partitions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from experiments.cscwd_split import prepare_cscwd_split
from experiments.paper_protocol import load_split


class CscwdSplitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        rows, cols = [], []
        for user in range(12):
            items = sorted({user % 9, (user + 1) % 9, (user + 3) % 9, (user + 5) % 9})
            rows.extend([user] * len(items))
            cols.extend(items)
        self.source = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(12, 9))
        sp.save_npz(self.data / "lastfm_train.npz", self.source)
        # A poisonous test file makes accidental benchmark-test reading visible.
        (self.data / "lastfm_test.npz").write_bytes(b"not an npz; must never be read")

    def prepare(self, name="split", **kwargs):
        arguments = dict(dataset="lastfm", output_dir=self.root / name, seed=20261128,
                         tuning_users=3, confirmation_users=4,
                         excluded_user_ids=np.array([1, 9], dtype=np.int64), data_dir=self.data)
        arguments.update(kwargs)
        return prepare_cscwd_split(**arguments)

    def test_joint_holdout_partition_and_standard_loader(self):
        manifest = self.prepare()
        fit, history, truth, loaded = load_split(self.root / "split")
        self.assertEqual(loaded, manifest)
        self.assertFalse(manifest["original_test_read"])
        self.assertEqual(manifest["source_fit"]["path"], str((self.data / "lastfm_train.npz").resolve()))
        users = np.load(self.root / "split" / "user_ids.npy", allow_pickle=False)
        with np.load(self.root / "split" / "partition.npz", allow_pickle=False) as partition:
            tune, confirm = partition["tune_rows"], partition["confirm_rows"]
            self.assertEqual((len(tune), len(confirm)), (3, 4))
            np.testing.assert_array_equal(np.sort(np.r_[tune, confirm]), np.arange(7))
            self.assertEqual(np.intersect1d(tune, confirm).size, 0)
            self.assertEqual(np.intersect1d(users, [1, 9]).size, 0)
            for role, indices in (("tune", tune), ("confirm", confirm)):
                np.testing.assert_array_equal(users[indices], partition[role + "_user_ids"])
                self.assertTrue(np.all(np.diff(users[indices]) > 0))
                self.assertEqual(fit[users[indices]].multiply(truth[indices]).nnz, 0)
                self.assertEqual((fit[users[indices]] != history[indices]).nnz, 0)
        self.assertEqual(history.multiply(truth).nnz, 0)
        self.assertEqual((history + truth != self.source[users]).nnz, 0)
        remaining = np.setdiff1d(np.arange(12), users)
        self.assertEqual((fit[remaining] != self.source[remaining]).nnz, 0)
        self.assertTrue(np.all(np.diff(history.indptr) > 0))
        self.assertTrue(np.all(np.diff(truth.indptr) > 0))
        for role in ("partition", "excluded_user_ids"):
            entry = manifest["files"][role]
            digest = hashlib.sha256((self.root / "split" / entry["name"]).read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"])

    def test_deterministic_despite_exclusion_order_and_duplicates(self):
        self.prepare("a", excluded_user_ids=[9, 1, 9])
        self.prepare("b", excluded_user_ids=[1, 9])
        for role in ("fit", "history", "truth"):
            self.assertEqual((sp.load_npz(self.root / "a" / (role + ".npz")) !=
                              sp.load_npz(self.root / "b" / (role + ".npz"))).nnz, 0)
        for name in ("user_ids.npy", "excluded_user_ids.npy"):
            np.testing.assert_array_equal(np.load(self.root / "a" / name), np.load(self.root / "b" / name))
        with np.load(self.root / "a" / "partition.npz") as a, np.load(self.root / "b" / "partition.npz") as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])

    def test_only_original_train_is_opened_for_split_creation(self):
        original = sp.load_npz
        reads = []

        def tracked(path):
            reads.append(Path(path).resolve())
            return original(path)

        with patch("experiments.cscwd_split.sp.load_npz", side_effect=tracked):
            self.prepare()
        self.assertEqual(reads, [(self.data / "lastfm_train.npz").resolve()])

    def test_insufficient_users_and_invalid_ids_fail_before_writing(self):
        for index, excluded in enumerate(([1.0], [True], [-1], [12], [[1]])):
            with self.subTest(excluded=excluded), self.assertRaises(ValueError):
                self.prepare(str(index), excluded_user_ids=excluded)
            self.assertFalse((self.root / str(index)).exists())
        with self.assertRaises(ValueError):
            self.prepare("too_many", tuning_users=6, confirmation_users=5)
        self.assertFalse((self.root / "too_many").exists())

    def test_empty_exclusion_and_exact_requested_counts(self):
        manifest = self.prepare(excluded_user_ids=[], tuning_users=2, confirmation_users=2)
        self.assertEqual(manifest["validation_users"], 4)
        self.assertEqual(manifest["available_nonexcluded_users"], 12)
        self.assertEqual(manifest["cscwd_partition"]["excluded_users"], 0)
        load_split(self.root / "split")

    def test_existing_artifacts_are_never_overwritten(self):
        self.prepare()
        manifest_path = self.root / "split" / "manifest.json"
        before = manifest_path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare(seed=123)
        self.assertEqual(manifest_path.read_bytes(), before)

    def test_standard_loader_rejects_source_mutation_and_wrong_source_name(self):
        self.prepare("mutated")
        changed = self.source.copy().tolil()
        changed[0, 8] = 1
        sp.save_npz(self.data / "lastfm_train.npz", changed.tocsr())
        with self.assertRaisesRegex(ValueError, "source name/hash"):
            load_split(self.root / "mutated")
        sp.save_npz(self.data / "lastfm_train.npz", self.source)
        self.prepare("renamed")
        wrong = self.data / "other_train.npz"
        wrong.write_bytes((self.data / "lastfm_train.npz").read_bytes())
        path = self.root / "renamed" / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["source_fit"]["path"] = str(wrong.resolve())
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source name/hash"):
            load_split(self.root / "renamed")

    def test_ml20m_preserves_strong_user_holdout(self):
        sp.save_npz(self.data / "ml20m_fit_train.npz", self.source)
        manifest = self.prepare(dataset="ml20m")
        fit, history, truth, _ = load_split(self.root / "split")
        selected = np.array(manifest["row_mapping"]["evaluation_source_user_ids"])
        fit_ids = np.array(manifest["row_mapping"]["fit_source_user_ids"])
        self.assertEqual(np.intersect1d(selected, fit_ids).size, 0)
        self.assertEqual(len(fit_ids) + len(selected), 12)
        self.assertEqual((fit != self.source[fit_ids]).nnz, 0)
        self.assertEqual((history + truth != self.source[selected]).nnz, 0)


if __name__ == "__main__":
    unittest.main()
