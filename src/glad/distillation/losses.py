"""Training objectives with frozen teacher targets."""

import torch.nn.functional as F


def bpr_loss(user_emb, positive_emb, negative_emb):
    margin = (user_emb * (positive_emb - negative_emb)).sum(dim=-1)
    return -F.logsigmoid(margin).mean()


def embedding_kd_loss(student_emb, teacher_emb, projection, eps=1e-8):
    predicted = F.normalize(projection(student_emb), dim=-1, eps=eps)
    target = F.normalize(teacher_emb.detach(), dim=-1, eps=eps)
    return (predicted - target).square().sum(-1).mean()


def local_kd_loss(anchor_embeddings, neighbor_embeddings, neighbor_indices,
                  teacher_similarities, *, eps=1e-8):
    """Average squared cosine errors uniformly over all anchors and K neighbors."""
    items = F.normalize(neighbor_embeddings, dim=-1, eps=eps)
    anchors = items if anchor_embeddings is neighbor_embeddings else F.normalize(
        anchor_embeddings, dim=-1, eps=eps)
    similarities = (anchors[:, None, :] * items[neighbor_indices]).sum(-1)
    return F.mse_loss(similarities, teacher_similarities.detach())


def student_loss(model, batch, settings, teacher=None, projections=None, geometry=None):
    users, positives, negatives = batch.T
    bpr = bpr_loss(model.users(users), model.items(positives), model.items(negatives))
    losses = dict(bpr=bpr, emb=bpr.new_zeros(()), ii=bpr.new_zeros(()), ui=bpr.new_zeros(()))
    eps = settings["eps"]
    if projections is not None:
        losses["emb"] = 0.5 * (
            embedding_kd_loss(model.users.weight, teacher[0], projections.users, eps)
            + embedding_kd_loss(model.items.weight, teacher[1], projections.items, eps)
        )
    for kind, target in (geometry or {}).items():
        anchors = model.items.weight if kind == "ii" else model.users.weight
        losses[kind] = local_kd_loss(anchors, model.items.weight, target["neighbors"],
                                     target["similarities"], eps=eps)
    total = bpr + sum(settings[f"lambda_{key}"] * losses[key] for key in ("emb", "ii", "ui"))
    return {"loss": total, **losses}
