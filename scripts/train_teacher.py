"""Train and export the MovieLens FREEDOM teacher using the pinned MMRec checkout."""

import argparse
import gc
import hashlib
import json
import logging
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glad.datasets.ml1m import Interactions
from glad.evaluation.ranking import evaluate
from glad.models.freedom import MMREC, REVISION, Teacher, export_teacher
from glad.training.freedom import fit


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_history(history, path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4), layout="constrained")
    loss, ranking = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    loss.plot(epochs, [row["loss"] for row in history])
    loss.set(xlabel="Epoch", ylabel="Training loss")
    for metric in history[0]:
        if "@" in metric:
            ranking.plot(epochs, [row[metric] for row in history], label=metric)
    ranking.set(xlabel="Epoch", ylabel="Validation")
    ranking.legend()
    figure.savefig(path)


def validate(config):
    fixed = {
        "dataset": {"implicit_feedback": True},
        "model": {"name": "FREEDOM"},
        "training": {"optimizer": "adam", "precision": "float32", "negative_samples": 1},
        "early_stopping": {"mode": "max", "eval_every": 1},
        "evaluation": {"full_ranking": True},
        "output": {"save_best": True},
    }
    for section, values in fixed.items():
        for key, value in values.items():
            if config[section][key] != value:
                raise ValueError(f"{section}.{key} must be {value}")
    evaluation = config["evaluation"]
    metrics = evaluation["metrics"]
    keys = {f"{m}@{k}" for m in metrics for k in evaluation["top_k"]}
    if set(metrics) - {"NDCG", "Recall"} or config["early_stopping"]["metric"] not in keys:
        raise ValueError("Invalid evaluation or selection metric")
    if config["model"]["feat_embed_dim"] != config["model"]["embedding_size"]:
        raise ValueError("FREEDOM requires matching projection and ID dimensions")


def run(config, smoke, resume):
    experiment = config["experiment"]
    seed = experiment["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if experiment["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this environment")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = resume or f"{experiment['name']}-{'smoke-' if smoke else ''}{timestamp}"
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Expected a run ID")
    artifacts = ROOT / config["output"]["artifacts_dir"] / run_id
    logs = ROOT / config["output"]["experiments_dir"] / run_id
    if resume and (not (artifacts / "checkpoints/last.pt").is_file()
                   or (logs / "test_metrics.json").exists()):
        raise ValueError("Resume requires an unfinished run with last.pt")
    artifacts.mkdir(parents=True, exist_ok=bool(resume))
    logs.mkdir(parents=True, exist_ok=bool(resume))
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logs / "training.log"), logging.StreamHandler()])
    logging.info("Run %s, batch size %d", run_id, config["training"]["batch_size"])
    dataset = config["dataset"]
    root = (ROOT / dataset["path"]).resolve()
    inputs = [dataset[k] for k in ("train", "validation", "visual_features", "textual_features")]
    hashes = {name: checksum(root / name) for name in inputs + ["users.csv", "items.csv"]}
    fingerprint = hashlib.sha256(json.dumps([config, hashes, REVISION, smoke], sort_keys=True).encode()).hexdigest()
    if not resume:
        (artifacts / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (artifacts / "mappings").mkdir()
        for name in ("users.csv", "items.csv"):
            shutil.copyfile(root / name, artifacts / "mappings" / name)
    checkpoints = artifacts / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    # Dataset setup + training

    data = Interactions(root)
    train = data.read(root / dataset["train"])
    val = data.read(root / dataset["validation"], train)
    model = Teacher(config, data, root)
    history, best = fit(model, data, val, config, checkpoints, logs, fingerprint, resume) #Training loop
    embeddings = export_teacher(model, artifacts)
    evaluation = config["evaluation"]
    scores = evaluate(embeddings, val, train, evaluation)
    for metric, value in scores.items():
        np.testing.assert_allclose(value, history[best - 1][metric], atol=1e-6)
    write_json(logs / "best_validation.json", {"epoch": best, **scores})
    plot_history(history, logs / "learning_curves.png")
    metadata = dict(run_id=run_id, smoke=smoke, mmrec=REVISION, seed=seed, best_epoch=best,
                    checkpoint="checkpoints/best.pt", fingerprint=fingerprint,
                    checkpoint_sha256=checksum(checkpoints / "best.pt"), inputs_sha256=hashes,
                    users=list(embeddings[0].shape), items=list(embeddings[1].shape),
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if model.device.type == "cuda" else None,
                    numpy=np.__version__, scipy=scipy.__version__, pyyaml=yaml.__version__)
    if not smoke:
        test = data.read(root / dataset["test"], train + val)
        hashes[dataset["test"]] = checksum(root / dataset["test"])
        results = evaluate(embeddings, test, train + val, evaluation)
        write_json(logs / "test_metrics.json", results)
        logging.info("Test %s", results)
    write_json(artifacts / "metadata.json", metadata)
    logging.info("Export verified at epoch %d in %s", best, artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--smoke", action="store_true", help="Two epochs without test access")
    parser.add_argument("--resume", metavar="RUN_ID", help="Use last.pt with the same configuration")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", MMREC, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected MMRec revision {REVISION}")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate(config)
    if args.smoke:
        config["training"]["epochs"] = 2
    while True:
        try:
            run(config, args.smoke, args.resume)
            break
        except torch.cuda.OutOfMemoryError:
            if config["training"]["batch_size"] <= 1:
                raise
            config["training"]["batch_size"] //= 2
            logging.warning("CUDA OOM. Restarting from seed with batch %d", config["training"]["batch_size"])
            args.resume = None
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
