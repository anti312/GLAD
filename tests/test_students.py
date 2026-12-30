import csv
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glad.baselines.svd import truncated_factors
from glad.distillation.losses import bpr_loss, embedding_kd_loss, local_kd_loss, student_loss
from glad.distillation.neighborhoods import build_neighborhood, prepare_neighborhood
from glad.evaluation.study_report import aggregate
from glad.training.student import VARIANTS, epoch_triples, geometric_targets, initialize, load_tables
from glad.training.study import read_config, run


class StudentTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(ROOT / "configs/student.yaml")
        self.config["experiment"]["device"] = "cpu"
        self.settings = self.config["distillation"]
        self.items = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])

    def test_loss_values_and_gradients(self):
        u, pos, neg = self.items
        self.assertAlmostEqual(bpr_loss(u, pos, neg).item(), math.log1p(math.exp(-1)))
        teacher = (self.items * 4).requires_grad_()
        student = self.items.clone().requires_grad_()
        loss = embedding_kd_loss(student, teacher, nn.Identity())
        self.assertEqual(loss.item(), 0)
        self.assertAlmostEqual(embedding_kd_loss(-student, teacher, nn.Identity()).item(), 4)
        local = local_kd_loss(student, student, torch.tensor([[1], [0], [1]]),
                              torch.ones(3, 1))
        self.assertEqual(local.item(), 1)
        (loss + local).backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.abs().sum(), 0)

    def test_ui_gradients_and_frozen_targets(self):
        users = torch.tensor([[1., 0.]], requires_grad=True)
        items = self.items.clone().requires_grad_()
        targets = torch.tensor([[1., -1.]], requires_grad=True)
        loss = local_kd_loss(users, items, torch.tensor([[0, 1]]), targets)
        self.assertAlmostEqual(loss.item(), 0.5)
        loss.backward()
        for table in (users, items):
            self.assertGreater(table.grad.abs().sum(), 0)
        self.assertIsNone(targets.grad)

    def test_neighbors(self):
        ii = build_neighborhood(self.items, 2)
        np.testing.assert_array_equal(ii["neighbors"], [[1, 2], [0, 2], [1, 0]])
        self.assertEqual(set(ii), {"neighbors", "similarities"})
        ui = build_neighborhood(self.items, 3, self.items[:2])
        np.testing.assert_array_equal(ui["neighbors"], [[0, 1, 2], [1, 0, 2]])
        np.testing.assert_allclose(ui["similarities"], [[1, 0, -1], [1, 0, 0]])

    def test_uniform_loss_is_invariant_to_neighbor_order(self):
        indices = torch.tensor([[1, 2], [0, 2], [1, 0]])
        targets = torch.tensor([[0.5, 0.0], [1.0, 0.0], [0.0, -0.5]])
        loss = local_kd_loss(self.items, self.items, indices, targets)
        self.assertAlmostEqual(loss.item(), (0.25 + 1 + 1 + 0.25) / 6)
        reverse = local_kd_loss(self.items, self.items, indices.flip(1), targets.flip(1))
        torch.testing.assert_close(loss, reverse)

    def test_cache_depends_on_embeddings_and_mappings(self):
        with TemporaryDirectory() as tmp, patch("glad.distillation.neighborhoods.ROOT", Path(tmp)):
            self.config["teacher"].update(artifacts_dir=tmp, run_id="teacher")
            self.settings.update(k=2)
            folder = Path(tmp) / "teacher"
            (folder / "embeddings").mkdir(parents=True)
            (folder / "mappings").mkdir()
            teacher = (self.items[:2], self.items)
            for name, table in zip(("user", "item"), teacher):
                (folder / f"mappings/{name}s.csv").write_text("ids")
                np.save(folder / f"embeddings/{name}_embeddings.npy", table.numpy())
            prepare_neighborhood(self.config, teacher, "ii")
            prepare_neighborhood(self.config, teacher, "ui")
            with patch("glad.distillation.neighborhoods.build_neighborhood", wraps=build_neighborhood) as build:
                changed = (-teacher[0], self.items)
                np.save(folder / "embeddings/user_embeddings.npy", changed[0].numpy())
                prepare_neighborhood(self.config, changed, "ii")
                build.assert_not_called()
                ui = prepare_neighborhood(self.config, changed, "ui")
                self.assertEqual(ui["neighbors"][0, 0].item(), 2)
                (folder / "mappings/items.csv").write_text("new ids")
                prepare_neighborhood(self.config, changed, "ii")
                self.assertEqual(build.call_count, 2)

    def test_controlled_ablation(self):
        data = SimpleNamespace(train=sparse.eye(3, format="csr"), pairs=np.array([[0, 0], [1, 1], [2, 2]]))
        teacher = tuple(torch.randn(3, 64, requires_grad=True) for _ in range(2))
        neighborhoods = {}
        for kind in ("ii", "ui"):
            arrays = build_neighborhood(teacher[1], 2, teacher[0] if kind == "ui" else None)
            neighborhoods[kind] = {key: torch.tensor(val) for key, val in arrays.items()}
        for index, variant in enumerate(VARIANTS):
            model, projections, rng = initialize(self.config, (3, 3), variant)
            batch = epoch_triples(data, rng, "cpu")
            if index == 0:
                initial = model.embeddings()
                expected = batch
            torch.testing.assert_close(model.embeddings(), initial)
            torch.testing.assert_close(batch, expected)
            targets = geometric_targets(variant, neighborhoods, self.settings)
            losses = student_loss(model, batch, self.settings, teacher, projections, targets)
            self.assertEqual(losses["emb"].item() > 0, index >= 1)
            self.assertEqual(losses["ii"].item() > 0, index in (2, 4))
            self.assertEqual(losses["ui"].item() > 0, index in (3, 4))
            total = losses["bpr"] + 0.1 * (losses["emb"] + losses["ii"] + losses["ui"])
            torch.testing.assert_close(losses["loss"], total)
            losses["loss"].backward()
            self.assertTrue(all(t.grad is None for t in teacher))
            if projections:
                self.assertTrue(all(p.grad.abs().sum() > 0 for p in projections.parameters()))

    def test_qr_svd_matches_dense(self):
        torch.manual_seed(42)
        u, i = torch.randn(7, 4), torch.randn(8, 4)
        left, right = truncated_factors(u, i, 2)
        a, s, b = torch.linalg.svd(u @ i.T)
        torch.testing.assert_close(left @ right.T, (a[:, :2] * s[:2]) @ b[:2])

    def test_interrupted_study_never_opens_test(self):
        self.config["experiment"]["seeds"] = [42, 43]
        with patch("glad.training.study.Interactions") as data, \
                patch("glad.training.study.load_teacher"), \
                patch("glad.training.study.prepare_neighborhood"), \
                patch.object(Path, "write_text"), \
                patch("glad.training.study.fit_student") as fit:
            fit.side_effect = [{}] * (2 * len(VARIANTS) - 1) + [RuntimeError("interrupted")]
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run(self.config)
            calls = [(call.args[0]["experiment"]["seed"], call.args[1]) for call in fit.call_args_list]
            self.assertEqual(calls, [(seed, name) for seed in (42, 43) for name in VARIANTS])
            reads = data.return_value.read.call_args_list
            self.assertEqual([call.args[0].name for call in reads], ["train.tsv", "val.tsv"])

    def test_seed_summary_uses_sample_std_and_fixed_references(self):
        students = [{"seed": seed, "model": "glad_ui", "Recall@20": score}
                    for seed, score in [(42, 0.1), (43, 0.3)]]
        references = [{"model": "freedom", "Recall@20": 0.4}]
        with TemporaryDirectory() as tmp, patch("glad.evaluation.study_report.plot"):
            aggregate(students, references, Path(tmp))
            with (Path(tmp) / "all_results.csv").open() as stream:
                self.assertEqual([row["seed"] for row in csv.DictReader(stream)], ["42", "43", ""])
            with (Path(tmp) / "aggregated_results.csv").open() as stream:
                student, reference = csv.DictReader(stream)
            self.assertAlmostEqual(float(student["Recall@20_mean"]), 0.2)
            self.assertAlmostEqual(float(student["Recall@20_std"]), math.sqrt(0.02))
            self.assertEqual(reference["n_runs"], "1")
            self.assertEqual(reference["Recall@20_std"], "")

    def test_single_run_restores_best_without_test_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("users", "items"):
                (root / f"{name}.csv").write_text("id,original\n" + "".join(f"{i},{i+1}\n" for i in range(21)))
            (root / "train.tsv").write_text("u i r t\n" + "".join(f"{i} {i} 3 1\n" for i in range(21)))
            (root / "val.tsv").write_text("u i r t\n0 1 4 2\n")
            self.config["dataset"]["path"] = tmp
            self.config["output"] = dict(artifacts_dir=str(root / "art"), experiments_dir=str(root / "logs"))
            self.config["training"]["epochs"] = 2
            with patch("glad.training.student.evaluate",
                       side_effect=[{"NDCG@20": v} for v in (1., 0., 1.)]):
                run(self.config, "bpr_mf")
            folder = next((root / "art").iterdir()) / "bpr_mf"
            best = torch.load(folder / "checkpoints/best.pt", weights_only=True)
            self.assertEqual(best["epoch"], 1)
            users, items = load_tables(folder, "cpu")
            torch.testing.assert_close(users, best["model"]["users.weight"])
            torch.testing.assert_close(items, best["model"]["items.weight"])
