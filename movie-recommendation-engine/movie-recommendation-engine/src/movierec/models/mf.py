from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import RATING_MAX, RATING_MIN, MFConfig
from .base import Model


class BiasedMF(nn.Module, Model):
    """Biased matrix factorization: r_hat = mu + b_u + b_i + p_u . q_i, trained with Adam on MSE + L2."""

    name = "biased_mf"

    def __init__(self, n_users: int, n_items: int, dim: int = 32, global_mean: float = 3.5):
        super().__init__()
        self.user_f = nn.Embedding(n_users, dim)
        self.item_f = nn.Embedding(n_items, dim)
        self.user_b = nn.Embedding(n_users, 1)
        self.item_b = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_f.weight, std=0.05)
        nn.init.normal_(self.item_f.weight, std=0.05)
        nn.init.zeros_(self.user_b.weight)
        nn.init.zeros_(self.item_b.weight)
        self.register_buffer("mu", torch.tensor(float(global_mean)))

    def components(self, users: torch.Tensor, items: torch.Tensor):
        pu, qi = self.user_f(users), self.item_f(items)
        bu, bi = self.user_b(users).squeeze(-1), self.item_b(items).squeeze(-1)
        return self.mu + bu + bi + (pu * qi).sum(dim=-1), pu, qi, bu, bi

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.components(users, items)[0]

    @torch.no_grad()
    def scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        scores = self.mu + self.user_b(users) + self.item_b.weight.squeeze(-1).unsqueeze(0) + self.user_f(users) @ self.item_f.weight.T
        return scores.clamp(RATING_MIN, RATING_MAX)


def fit_mf(
    model: BiasedMF,
    users: np.ndarray,
    items: np.ndarray,
    ratings: np.ndarray,
    cfg: MFConfig = MFConfig(),
    seed: int = 42,
    verbose: bool = False,
) -> dict:
    """Train with mini-batch Adam, per-batch L2 and early stopping on a validation slice of the training ratings."""
    started = time.perf_counter()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    u = torch.as_tensor(users, dtype=torch.long)
    i = torch.as_tensor(items, dtype=torch.long)
    r = torch.as_tensor(ratings, dtype=torch.float32)
    n = len(r)

    perm = torch.randperm(n, generator=gen)
    n_val = int(cfg.val_fraction * n)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: list[dict] = []
    best_rmse, best_epoch, bad = math.inf, -1, 0
    best_state = None

    for epoch in range(cfg.epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=gen)]
        sq_err = 0.0
        for start in range(0, len(order), cfg.batch_size):
            b = order[start:start + cfg.batch_size]
            pred, pu, qi, bu, bi = model.components(u[b], i[b])
            mse = F.mse_loss(pred, r[b])
            reg = cfg.weight_decay * (pu.pow(2).sum(-1) + qi.pow(2).sum(-1) + bu.pow(2) + bi.pow(2)).mean()
            loss = mse + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            sq_err += mse.item() * len(b)
        train_rmse = math.sqrt(sq_err / len(order))

        model.eval()
        with torch.no_grad():
            if n_val > 0:
                vp = model(u[val_idx], i[val_idx]).clamp(RATING_MIN, RATING_MAX)
                val_rmse = float(torch.sqrt(F.mse_loss(vp, r[val_idx])))
            else:
                val_rmse = train_rmse
        history.append({"epoch": epoch, "train_rmse": round(train_rmse, 4), "val_rmse": round(val_rmse, 4)})
        if verbose:
            print(f"  epoch {epoch:3d}  train {train_rmse:.4f}  val {val_rmse:.4f}")

        if val_rmse < best_rmse - 1e-4:
            best_rmse, best_epoch, bad = val_rmse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"history": history, "best_epoch": best_epoch, "best_val_rmse": round(best_rmse, 4), "seconds": round(time.perf_counter() - started, 3)}
