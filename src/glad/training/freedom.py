import csv
import logging
import random
import time

import numpy as np
import torch

from glad.datasets.ml1m import sample_negatives
from glad.evaluation.ranking import evaluate


def train_epoch(model, optimizer, data, rng, batch_size):
    model.train()
    model.pre_epoch_processing()
    pairs = data.pairs[rng.permutation(len(data.pairs))]
    negatives = sample_negatives(data.train, pairs[:, 0], rng)
    triples = torch.as_tensor(np.column_stack((pairs, negatives)), device=model.device)
    total = torch.zeros((), device=model.device)
    for batch in triples.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = model.calculate_loss(batch.T)
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(batch)
    mean = total.item() / len(pairs)
    if not np.isfinite(mean):
        raise FloatingPointError("Nonfinite training loss")
    return mean


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_checkpoint(path, model, fingerprint):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["fingerprint"] != fingerprint:
        raise ValueError("Training inputs or configuration changed since checkpoint")
    model.load_state_dict(state["model"])
    return state


def write_history(path, history):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)


def fit(model, data, validation, config, checkpoints, logs, fingerprint, resume):
    settings = config["training"]
    stop = config["early_stopping"]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    rng = np.random.default_rng(config["experiment"]["seed"])
    best = -float("inf")
    stale = 0
    history = []
    if resume:
        state = load_checkpoint(checkpoints / "last.pt", model, fingerprint)
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if model.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        best, stale, history = state["best"], state["stale"], state["history"]
        if state["epoch"] == state["best_epoch"]:
            save_checkpoint(checkpoints / "best.pt", state)
        del state
    best_epoch = len(history) - stale
    for epoch in range(len(history) + 1, settings["epochs"] + 1):
        if stale >= stop["patience"]:
            break
        start = time.perf_counter()
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loss = train_epoch(model, optimizer, data, rng, settings["batch_size"])
        model.eval()
        with torch.no_grad():
            metrics = evaluate(model(model.norm_adj), validation, data.train, config["evaluation"])
        score = metrics[stop["metric"]]
        improved = score > best + stop["min_delta"]
        if improved:
            best, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        peak = torch.cuda.max_memory_allocated() if model.device.type == "cuda" else 0
        history.append(dict(epoch=epoch, loss=loss, **metrics,
                            seconds=time.perf_counter() - start, peak_mib=peak / 2**20))
        state = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     best=best, best_epoch=best_epoch, stale=stale, history=history,
                     fingerprint=fingerprint, numpy_rng=rng.bit_generator.state,
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if model.device.type == "cuda" else None)
        if config["output"]["save_last"]:
            save_checkpoint(checkpoints / "last.pt", state)
        if improved:
            save_checkpoint(checkpoints / "best.pt", state)
        write_history(logs / "history.csv", history)
        logging.info("Epoch %d loss %.6f %s %.6f best %d (%.1fs, %.0f MiB)",
                     epoch, loss, stop["metric"], score, best_epoch, history[-1]["seconds"], peak / 2**20)
    selected = load_checkpoint(checkpoints / "best.pt", model, fingerprint)
    if selected["epoch"] != best_epoch:
        raise ValueError("Best checkpoint does not match training history")
    return history, best_epoch
