from __future__ import annotations

import torch

from .base import Model
from .common import damped_item_means


class ItemMean(Model):
    """Predicts each movie's (damped) average rating for everyone. The standard non-personalised RMSE baseline."""

    name = "item_mean"

    def __init__(self, damping: float = 5.0):
        self.damping = damping
        self.item_mean: torch.Tensor | None = None
        self.global_mean = 0.0

    def fit(self, R: torch.Tensor) -> "ItemMean":
        self.item_mean, self.global_mean = damped_item_means(R, self.damping)
        return self

    def scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        return self.item_mean.unsqueeze(0).expand(len(users), -1).clone()


class Popularity(ItemMean):
    """Ranks by number of ratings (the standard non-personalised ranking baseline); rating predictions = item means."""

    name = "popularity"

    def fit(self, R: torch.Tensor) -> "Popularity":
        super().fit(R)
        self.counts = (R > 0).sum(dim=0).to(torch.float32)
        return self

    def rank_scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        return self.counts.unsqueeze(0).expand(len(users), -1).clone()
