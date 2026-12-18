from __future__ import annotations

import numpy as np
import torch


def dense_matrix(n_users: int, n_items: int, user_idx: np.ndarray, item_idx: np.ndarray, rating: np.ndarray) -> torch.Tensor:
    """Dense user x item matrix; 0 means 'not rated' (valid ratings are 0.5-5)."""
    R = torch.zeros(n_users, n_items, dtype=torch.float32)
    R[torch.as_tensor(user_idx, dtype=torch.long), torch.as_tensor(item_idx, dtype=torch.long)] = torch.as_tensor(rating, dtype=torch.float32)
    return R
