from __future__ import annotations

import torch


def damped_item_means(R: torch.Tensor, damping: float) -> tuple[torch.Tensor, float]:
    """Item means shrunk toward the global mean: (sum + damping * global) / (count + damping).

    Without damping, a movie with a single 5-star rating would look like the best movie in the catalogue.
    """
    mask = (R > 0).to(R.dtype)
    total = mask.sum().clamp(min=1)
    global_mean = float(R.sum() / total)
    counts = mask.sum(dim=0)
    sums = R.sum(dim=0)
    denom = counts + damping
    means = torch.where(denom > 0, (sums + damping * global_mean) / denom.clamp(min=1e-8), torch.full_like(counts, global_mean))
    return means, global_mean
