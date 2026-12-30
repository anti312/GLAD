import json
from datetime import datetime, timezone

import torch
import yaml

from glad.baselines.svd import truncated_factors
from glad.datasets.ml1m import Interactions
from glad.distillation.neighborhoods import (
    ROOT, checksum, load_teacher, neighborhood_size, prepare_neighborhood, teacher_path,
)
from glad.evaluation.efficiency import benchmark
from glad.evaluation.ranking import evaluate
from glad.evaluation.study_report import aggregate, report
from glad.training.student import GEOMETRIES, VARIANTS, fit_student, load_tables


def read_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    seeds = experiment.get("seeds", [experiment.get("seed")])
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("experiment.seeds must be a nonempty list of distinct unsigned 64-bit integers")
    # Single-variant training and latency benchmarks use the first seed.
    experiment["seed"] = seeds[0]
    fixed = {
        "student": {"initialization": "xavier_uniform"},
        "training": {"optimizer": "adam", "negative_samples": 1},
        "early_stopping": {"eval_every": 1, "metric": "NDCG@20"},
        "evaluation": {"metrics": ["Recall", "NDCG"], "top_k": [10, 20], "full_ranking": True},
        "ablation": {"variants": list(VARIANTS)},
    }
    for section, values in fixed.items():
        for key, expected in values.items():
            if config[section][key] != expected:
                raise ValueError(f"{section}.{key} must be {expected}")
    settings = config["distillation"]
    if settings["eps"] <= 0:
        raise ValueError("eps must be positive")
    for key in ("lambda_ii", "lambda_ui", "lambda_emb"):
        if not settings[key] >= 0:
            raise ValueError(f"{key} must be nonnegative")
    for kind in ("ii", "ui"):
        k = neighborhood_size(settings, kind)
        if not isinstance(k, int) or k < 1:
            raise ValueError("K must be a positive integer")
    if min(config["training"]["epochs"], config["training"]["batch_size"],
           config["early_stopping"]["patience"], config["evaluation"]["batch_size"]) < 1:
        raise ValueError("Epochs, batch sizes and patience must be positive")
    torch.set_num_threads(4)
    return config


def prepare(config):
    root = ROOT / config["dataset"]["path"]
    teacher = load_teacher(config, Interactions(root).shape)
    return {kind: prepare_neighborhood(config, teacher, kind) for kind in ("ii", "ui")}


def run(config, variant=None):
    experiment = config["experiment"].copy()
    seeds = experiment.pop("seeds", [experiment["seed"]])
    if variant:
        seeds = seeds[:1]
    study = experiment["name"] + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    artifacts = ROOT / config["output"]["artifacts_dir"] / study
    logs = ROOT / config["output"]["experiments_dir"] / study
    print(f"Study {study}", flush=True)
    dataset = config["dataset"]
    root = ROOT / dataset["path"]
    data = Interactions(root)
    train = data.read(root / dataset["train"])
    validation = data.read(root / dataset["validation"], train)
    variants = [variant] if variant else config["ablation"]["variants"]
    teacher = None if variant == "bpr_mf" else load_teacher(config, data.shape)
    kinds = GEOMETRIES[variant] if variant else ("ii", "ui")
    neighborhoods = {kind: prepare_neighborhood(config, teacher, kind) for kind in kinds}
    runs = []
    for seed in seeds:
        print(f"Seed {seed}", flush=True)
        folder = f"seed_{seed}" if len(seeds) > 1 else ""
        models, output = artifacts / folder, logs / folder
        current = dict(config, experiment=dict(experiment, seed=seed))
        selected = {}
        for name in variants:
            selected[name] = fit_student(current, name, data, validation, teacher, neighborhoods,
                                         models / name, output / name)
        if variant:
            return
        selection = dict(seed=seed, main=selected)
        (output / "selection.json").write_text(json.dumps(selection, indent=2, allow_nan=False))
        runs.append((seed, models, output, selected))

    # Open test only after selecting every checkpoint across all seeds.
    teacher_meta = json.loads((teacher_path(config) / "metadata.json").read_text())
    path = root / dataset["test"]
    if checksum(path) != teacher_meta["inputs_sha256"][path.name]:
        raise ValueError("Test split differs from FREEDOM")
    seen = train + validation
    test = data.read(path, seen)

    rank = config["student"]["embedding_size"]
    svd = truncated_factors(*teacher, rank)
    references = [measure(config, "freedom", teacher, test, seen),
                  measure(config, f"svd_{rank}", svd, test, seen)]
    students = []
    for seed, models, output, selected in runs:
        results = []
        for name in variants:
            tables = load_tables(models / name, experiment["device"])
            row = measure(config, name, tables, test, seen)
            row["best_epoch"] = selected[name]["best_epoch"]
            (output / name / "test_metrics.json").write_text(json.dumps(row, indent=2))
            results.append(row)
            students.append(dict(seed=seed, **row))
        report(results + references, output)
    if len(seeds) > 1:
        aggregate(students, references, logs)


def measure(config, name, tables, test, seen):
    scores = evaluate(tables, test, seen, config["evaluation"])
    efficiency = benchmark(tables, config["experiment"]["seed"])
    return dict(model=name, **scores, **efficiency, best_epoch=None)
