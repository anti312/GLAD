import csv

import torch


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
