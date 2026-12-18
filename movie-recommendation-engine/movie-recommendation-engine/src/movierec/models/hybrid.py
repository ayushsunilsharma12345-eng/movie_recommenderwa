from __future__ import annotations

import torch

from .base import Model


def popularity_prior(counts: torch.Tensor) -> torch.Tensor:
    """z-scored log popularity, shape [n_items]."""
    lp = torch.log1p(counts)
    return (lp - lp.mean()) / (lp.std(correction=0) + 1e-9)


def blend(scores: torch.Tensor, pop_z: torch.Tensor, alpha: float) -> torch.Tensor:
    """Per-user z-scored predicted rating + alpha * popularity prior. alpha = 0 keeps the pure collaborative ranking."""
    z = (scores - scores.mean(dim=1, keepdim=True)) / (scores.std(dim=1, keepdim=True, correction=0) + 1e-9)
    return z + alpha * pop_z.unsqueeze(0)


class HybridRanker(Model):
    """Ranks with a blend of the wrapped model's predictions and a popularity prior; rating predictions are unchanged.

    Ranking purely by predicted rating tends to surface obscure movies that a few similar users loved, which hurts
    top-N precision on observed feedback; a small popularity prior is the standard remedy.
    """

    def __init__(self, base: Model, counts: torch.Tensor, alpha: float):
        self.base = base
        self.alpha = float(alpha)
        self.pop_z = popularity_prior(counts)
        self.name = f"{base.name}+popularity"

    def scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        return self.base.scores_for_users(R, users)

    def rank_scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        return blend(self.base.scores_for_users(R, users), self.pop_z, self.alpha)
