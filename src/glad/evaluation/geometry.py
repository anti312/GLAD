import torch
import torch.nn.functional as F


@torch.no_grad()
def top_neighbors(items, k, *, users=None, block_size=256):
    if not 0 < k <= len(items) - int(users is None):
        raise ValueError("K exceeds the available neighbors or is not positive")
    vectors = F.normalize(items, dim=1)
    anchors = vectors if users is None else F.normalize(users, dim=1)
    indices, values = [], []
    for start in range(0, len(anchors), block_size):
        scores = anchors[start:start + block_size] @ vectors.T
        if users is None:
            row = torch.arange(len(scores), device=items.device)
            scores[row, row + start] = -torch.inf
        # Stable sorting breaks ties by ascending column (movie ID).
        nearest = scores.argsort(dim=1, descending=True, stable=True)[:, :k].contiguous()
        indices.append(nearest)
        values.append(scores.gather(1, nearest))
    return torch.cat(indices), torch.cat(values)
