from time import perf_counter

import numpy as np
import torch


@torch.inference_mode()
def benchmark(tables, seed):
    users, items = tables
    results = {"memory_mib": sum(t.numel() * t.element_size() for t in tables) / 2**20}
    rng = np.random.default_rng(seed)
    for size in (1, 256):
        indices = torch.as_tensor(rng.integers(len(users), size=(250, size)), device=users.device)
        times = []
        for step, batch in enumerate(indices.unbind()):
            if users.is_cuda:
                torch.cuda.synchronize(users.device)
            start = perf_counter()
            (users[batch] @ items.T).topk(20, dim=1)
            if users.is_cuda:
                torch.cuda.synchronize(users.device)
            if step >= 50:
                times.append(1000 * (perf_counter() - start))
        results[f"latency_ms_b{size}_p50"], results[f"latency_ms_b{size}_p95"] = np.percentile(times, [50, 95])
    return results
