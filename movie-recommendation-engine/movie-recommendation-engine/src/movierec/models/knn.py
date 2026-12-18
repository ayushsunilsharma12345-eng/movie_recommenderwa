from __future__ import annotations

import torch

from ..config import RATING_MAX, RATING_MIN, KNNConfig
from .base import Model
from .common import damped_item_means


class ItemKNN(Model):
    """Item-based collaborative filtering with cosine similarity.

    1. Centre every rating on its movie's (damped) mean, so "liked more than usual" is what is compared.
    2. Cosine similarity between movie columns, discounted by ``n_common / (n_common + shrinkage)`` so that
       similarities backed by few shared raters count less.
    3. Keep each movie's ``k`` most similar movies (positive similarities only).
    4. Predict ``item_mean[i] + sum_j sim[i,j] * centred[u,j] / sum_j sim[i,j]`` over the movies j the user rated.
    """

    name = "item_knn_cosine"

    def __init__(self, cfg: KNNConfig = KNNConfig()):
        self.cfg = cfg
        self.nbr_idx: torch.Tensor | None = None  # [n_items, k] neighbour indices
        self.nbr_sim: torch.Tensor | None = None  # [n_items, k] similarities (descending)
        self.item_mean: torch.Tensor | None = None
        self.global_mean = 0.0

    @torch.no_grad()
    def fit(self, R: torch.Tensor) -> "ItemKNN":
        n_users, n_items = R.shape
        mask = (R > 0).to(R.dtype)
        self.item_mean, self.global_mean = damped_item_means(R, self.cfg.mean_damping)

        centered = (R - self.item_mean.unsqueeze(0)) * mask
        norms = centered.norm(dim=0).clamp(min=1e-8)
        unit = centered / norms.unsqueeze(0)

        k = min(self.cfg.k_neighbors, n_items - 1)
        nbr_idx = torch.zeros(n_items, k, dtype=torch.long)
        nbr_sim = torch.zeros(n_items, k, dtype=R.dtype)
        block = self.cfg.block_size
        for start in range(0, n_items, block):
            end = min(start + block, n_items)
            sim = unit[:, start:end].T @ unit                      # [B, n_items] cosine
            common = mask[:, start:end].T @ mask                   # [B, n_items] co-rating counts
            sim = sim * common / (common + self.cfg.shrinkage).clamp(min=1e-12)
            rows = torch.arange(end - start)
            sim[rows, rows + start] = 0.0                          # an item is not its own neighbour
            sim = sim.clamp(min=0.0)                               # positive neighbours only
            values, indices = sim.topk(k, dim=1)
            nbr_sim[start:end] = values
            nbr_idx[start:end] = indices
        self.nbr_idx, self.nbr_sim = nbr_idx, nbr_sim
        return self

    @torch.no_grad()
    def predict_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Predict all items for each row of a (possibly brand-new user's) rating matrix [B, n_items]."""
        mask = (rows > 0).to(rows.dtype)
        centered = (rows - self.item_mean.unsqueeze(0)) * mask
        weights = self.nbr_sim.unsqueeze(0)                        # [1, n_items, k]
        num = (centered[:, self.nbr_idx] * weights).sum(dim=2)     # [B, n_items]
        den = (mask[:, self.nbr_idx] * weights).sum(dim=2)
        adjust = torch.where(den > 1e-8, num / den.clamp(min=1e-8), torch.zeros_like(num))
        return (self.item_mean.unsqueeze(0) + adjust).clamp(RATING_MIN, RATING_MAX)

    def scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        return self.predict_rows(R[users])

    def predict_all(self, R: torch.Tensor, batch: int | None = None) -> torch.Tensor:
        return super().predict_all(R, batch or self.cfg.user_batch)

    def rank_all(self, R: torch.Tensor, batch: int | None = None) -> torch.Tensor:
        return super().rank_all(R, batch or self.cfg.user_batch)
