"""Per-user hold-out split (NumPy only)."""
from __future__ import annotations

import numpy as np


def holdout_split(
    user_idx: np.ndarray,
    test_fraction: float = 0.2,
    seed: int = 42,
    min_train: int = 3,
) -> np.ndarray:
    """Return a boolean mask that is True for held-out (test) rows.

    For each user, ``ceil(test_fraction * n)`` randomly chosen ratings are held out, but never so many that the user
    keeps fewer than ``min_train`` training ratings. Users with too few ratings contribute no test rows.
    """
    user_idx = np.asarray(user_idx)
    n = len(user_idx)
    if n == 0:
        return np.zeros(0, dtype=bool)

    rng = np.random.default_rng(seed)
    keys = rng.random(n)
    order = np.lexsort((keys, user_idx))  # sort by user, then by random key -> random order inside each user
    sorted_users = user_idx[order]

    _, starts, counts = np.unique(sorted_users, return_index=True, return_counts=True)
    n_test = np.minimum(np.ceil(test_fraction * counts).astype(np.int64), counts - min_train)
    n_test = np.maximum(n_test, 0)

    position_in_user = np.arange(n) - np.repeat(starts, counts)
    test_sorted = position_in_user < np.repeat(n_test, counts)

    mask = np.zeros(n, dtype=bool)
    mask[order] = test_sorted
    return mask
