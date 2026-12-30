import torch


@torch.no_grad()
def truncated_factors(users, items, rank):
    """Truncate the teacher score matrix through its small QR core."""
    if not 1 <= rank <= min(*users.shape, *items.shape):
        raise ValueError("Invalid SVD rank")
    left, r_users = torch.linalg.qr(users.double())
    right, r_items = torch.linalg.qr(items.double())
    u, s, vh = torch.linalg.svd(r_users @ r_items.T, full_matrices=False)
    scale = s[:rank].sqrt()
    return ((left @ u[:, :rank] * scale).to(users.dtype),
            (right @ vh[:rank].T * scale).to(items.dtype))
