import numpy as np
import torch


@torch.no_grad()
def evaluate(embeddings, targets, seen, config):
    """Macro-average over users with at least one held-out interaction."""
    users, items = embeddings
    active = np.flatnonzero(np.diff(targets.indptr))
    cutoffs = config["top_k"]
    discounts = 1 / np.log2(np.arange(max(cutoffs)) + 2)
    totals = {f"{metric}@{k}": 0.0 for metric in config["metrics"] for k in cutoffs}
    for start in range(0, len(active), config["batch_size"]):
        batch = active[start:start + config["batch_size"]]
        scores = users[batch] @ items.T
        scores[seen[batch].nonzero()] = -torch.inf
        values, indices = scores.topk(max(cutoffs), dim=1)
        rows = np.repeat(batch, indices.size(1))
        cols = indices.cpu().numpy().ravel()
        hits = np.asarray(targets[rows, cols], dtype=np.float64).reshape(indices.shape)
        hits *= torch.isfinite(values).cpu().numpy()
        counts = np.diff(targets.indptr)[batch]
        for k in cutoffs:
            relevant = hits[:, :k]
            if "Recall" in config["metrics"]:
                totals[f"Recall@{k}"] += (relevant.sum(1) / counts).sum()
            if "NDCG" in config["metrics"]:
                ideal = discounts.cumsum()[np.minimum(counts, k) - 1]
                totals[f"NDCG@{k}"] += ((relevant @ discounts[:k]) / ideal).sum()
    return {name: float(value / len(active)) for name, value in totals.items()}
