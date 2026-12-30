import hashlib
import json
import time

import numpy as np
import torch
import yaml

from glad.datasets.ml1m import sample_negatives
from glad.distillation.losses import student_loss
from glad.distillation.neighborhoods import ROOT, checksum, teacher_path
from glad.distillation.projections import Projections
from glad.evaluation.ranking import evaluate
from glad.models.bpr_mf import BPRMF
from glad.training.checkpoints import load_checkpoint, save_checkpoint, write_history


GEOMETRIES = {
    "bpr_mf": (),
    "emb_kd": (),
    "glad_ii": ("ii",),
    "glad_ui": ("ui",),
    "glad_hybrid": ("ii", "ui"),
}
VARIANTS = tuple(GEOMETRIES)


def geometric_targets(variant, neighborhoods, settings):
    return {
        kind: neighborhoods[kind]
        for kind in GEOMETRIES[variant]
        if settings[f"lambda_{kind}"] > 0
    }


def initialize(config, shape, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    seed = config["experiment"]["seed"]
    device = config["experiment"]["device"]
    torch.manual_seed(seed)
    dimension = config["student"]["embedding_size"]
    model = BPRMF(*shape, dimension).to(device)
    projections = None
    if variant != "bpr_mf":
        projections = Projections(dimension, config["teacher"]["embedding_size"]).to(device)
    return model, projections, np.random.default_rng(seed)


def epoch_triples(data, rng, device):
    pairs = data.pairs[rng.permutation(len(data.pairs))]
    negatives = sample_negatives(data.train, pairs[:, 0], rng)
    return torch.as_tensor(np.column_stack((pairs, negatives)), device=device)


def train_epoch(model, optimizer, data, rng, config, targets):
    model.train()
    device = model.users.weight.device
    triples = epoch_triples(data, rng, device)
    totals = torch.zeros(5, device=device)
    for batch in triples.split(config["training"]["batch_size"]):
        optimizer.zero_grad(set_to_none=True)
        losses = student_loss(model, batch, config["distillation"], **targets)
        losses["loss"].backward()
        optimizer.step()
        totals += torch.stack(list(losses.values())).detach() * len(batch)
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Nonfinite student loss")
    return dict(zip(losses, (totals / len(triples)).tolist()))


def fit_student(config, variant, data, validation, teacher, neighborhoods, artifacts, logs):
    settings = config["training"]
    stop = config["early_stopping"]
    model, projections, rng = initialize(config, data.shape, variant)
    parameters = list(model.parameters())
    targets = {}
    if projections is not None:
        parameters.extend(projections.parameters())
        targets.update(teacher=teacher, projections=projections)
    targets["geometry"] = geometric_targets(variant, neighborhoods, config["distillation"])
    optimizer = torch.optim.Adam(parameters, lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    checkpoints = artifacts / "checkpoints"
    checkpoints.mkdir(parents=True)
    logs.mkdir(parents=True)
    effective = dict(config, variant=variant)
    (artifacts / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False))
    dataset = config["dataset"]
    root = ROOT / dataset["path"]
    inputs = {name: checksum(root / name) for name in
              ("users.csv", "items.csv", dataset["train"], dataset["validation"])}
    if projections is not None:
        for name in ("user", "item"):
            path = teacher_path(config) / "embeddings" / f"{name}_embeddings.npy"
            inputs[path.name] = checksum(path)
    fingerprint = hashlib.sha256(json.dumps([effective, inputs], sort_keys=True).encode()).hexdigest()
    best_score = -float("inf")
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        start = time.perf_counter()
        losses = train_epoch(model, optimizer, data, rng, config, targets)
        model.eval()
        metrics = evaluate(model.embeddings(), validation, data.train, config["evaluation"])
        score = metrics[stop["metric"]]
        if score > best_score + stop["min_delta"]:
            best_score, best_epoch = score, epoch
        row = dict(epoch=epoch, **losses, **metrics, seconds=time.perf_counter() - start)
        history.append(row)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     projections=projections.state_dict() if projections else None,
                     epoch=epoch, best_epoch=best_epoch, best_score=best_score,
                     fingerprint=fingerprint, history=history, torch_rng=torch.get_rng_state(),
                     numpy_rng=rng.bit_generator.state,
                     cuda_rng=torch.cuda.get_rng_state() if model.users.weight.is_cuda else None)
        save_checkpoint(checkpoints / "last.pt", state)
        if best_epoch == epoch:
            save_checkpoint(checkpoints / "best.pt", state)
        write_history(logs / "history.csv", history)
        if epoch == 1 or epoch % 5 == 0:
            print(f"{variant} epoch {epoch} loss {losses['loss']:.5f} "
                  f"{stop['metric']} {score:.6f} best {best_epoch} ({row['seconds']:.2f}s)", flush=True)
        if epoch - best_epoch >= stop["patience"]:
            break

    selected = load_checkpoint(checkpoints / "best.pt", model, fingerprint)
    if projections is not None:
        projections.load_state_dict(selected["projections"])
    model.requires_grad_(False)
    folder = artifacts / "embeddings"
    folder.mkdir()
    for name, tensor in zip(("user", "item"), model.embeddings()):
        np.save(folder / f"{name}_embeddings.npy", tensor.cpu().numpy())
    tables = load_tables(artifacts, config["experiment"]["device"])
    users = torch.arange(min(128, data.shape[0]), device=tables[0].device)
    torch.testing.assert_close(tables[0][users] @ tables[1].T, model.full_sort_predict(users))
    scores = evaluate(tables, validation, data.train, config["evaluation"])
    for key, value in scores.items():
        np.testing.assert_allclose(value, history[best_epoch - 1][key], atol=1e-7)
    meta = dict(variant=variant, fingerprint=fingerprint, inputs=inputs, epochs=epoch,
                best_epoch=best_epoch, validation=scores, torch=torch.__version__)
    (artifacts / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"{variant} selected epoch {best_epoch}/{epoch}: {scores}", flush=True)
    return meta


def load_tables(artifacts, device):
    return tuple(torch.as_tensor(np.load(artifacts / "embeddings" / f"{name}_embeddings.npy"),
                                 device=device) for name in ("user", "item"))
