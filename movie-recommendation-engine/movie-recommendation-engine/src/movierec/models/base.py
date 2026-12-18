from __future__ import annotations

import torch


class Model:
    """Common interface. ``R`` is the dense training matrix (0 = unrated); ``users`` a LongTensor of user indices."""

    name = "model"

    def scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        """Rating-scale predictions, shape [len(users), n_items]."""
        raise NotImplementedError

    def rank_scores_for_users(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        """Scores used to rank items (defaults to the rating predictions)."""
        return self.scores_for_users(R, users)

    def _over_all_users(self, fn, R: torch.Tensor, batch: int) -> torch.Tensor:
        out = []
        for start in range(0, R.shape[0], batch):
            users = torch.arange(start, min(start + batch, R.shape[0]))
            out.append(fn(R, users))
        return torch.cat(out, dim=0)

    def predict_all(self, R: torch.Tensor, batch: int = 64) -> torch.Tensor:
        return self._over_all_users(self.scores_for_users, R, batch)

    def rank_all(self, R: torch.Tensor, batch: int = 64) -> torch.Tensor:
        return self._over_all_users(self.rank_scores_for_users, R, batch)
