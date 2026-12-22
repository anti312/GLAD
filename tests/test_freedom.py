import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glad.datasets.ml1m import Interactions, sample_negatives
from glad.evaluation.ranking import evaluate
from glad.training.freedom import load_checkpoint, save_checkpoint


class TeacherTests(unittest.TestCase):
    def test_ranking_masks_history_and_averages_only_active_users(self):
        users = torch.ones(3, 1)
        items = torch.tensor([[4.], [3.], [2.], [1.]])
        seen = sparse.csr_matrix([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
        targets = sparse.csr_matrix([[0, 0, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0]])
        for size in (1, 2):
            config = dict(top_k=[1, 2], metrics=["Recall", "NDCG"], batch_size=size)
            result = evaluate((users, items), targets, seen, config)
            self.assertEqual(result["Recall@1"], 0.5)
            self.assertEqual(result["Recall@2"], 0.75)
            self.assertEqual(result["NDCG@1"], 0.5)
            discount = 1 / np.log2(3)
            self.assertAlmostEqual(result["NDCG@2"], (discount / (1 + discount) + 1) / 2)

    def test_negatives_use_only_unobserved_items(self):
        train = sparse.csr_matrix([[1, 0, 1], [0, 1, 1]])
        users = np.tile([0, 1], 100)
        sampled = sample_negatives(train, users, np.random.default_rng(42))
        np.testing.assert_array_equal(sampled, 1 - users)

    def test_rejects_leakage(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("items.csv", "users.csv"):
                (root / name).write_text("id,original\n0,10\n1,20\n")
            train = root / "train.tsv"
            train.write_text("u i r t\n0 0 5 1\n1 1 4 2\n")
            for row in ("0 0 4 3", "0 1 4 2"):
                data = Interactions(root)
                seen = data.read(train)
                val = root / "val.tsv"
                val.write_text("u i r t\n" + row)
                with self.assertRaises(ValueError):
                    data.read(val, seen)

    def test_checkpoint_roundtrip_and_input_guard(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            model = torch.nn.Linear(2, 1)
            saved = model.weight.detach().clone()
            save_checkpoint(path, dict(model=model.state_dict(), fingerprint="original"))
            model.reset_parameters()
            load_checkpoint(path, model, "original")
            torch.testing.assert_close(saved, model.weight)
            with self.assertRaises(ValueError):
                load_checkpoint(path, model, "different")


if __name__ == "__main__":
    unittest.main()
