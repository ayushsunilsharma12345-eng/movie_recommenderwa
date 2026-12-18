import numpy as np

from movierec.split import holdout_split
from movierec.synthetic import make_synthetic


def _users(counts):
    return np.concatenate([np.full(c, u) for u, c in enumerate(counts)])


def test_split_respects_min_train_and_fraction():
    users = _users([50, 10, 4, 3, 2])
    mask = holdout_split(users, test_fraction=0.2, seed=1, min_train=3)
    for u, c in enumerate([50, 10, 4, 3, 2]):
        test_n = int(mask[users == u].sum())
        train_n = c - test_n
        assert train_n >= min(3, c)           # never below min_train (or the user's own size)
    assert mask[users == 0].sum() == 10        # ceil(0.2 * 50)
    assert mask[users == 1].sum() == 2         # ceil(0.2 * 10)
    assert mask[users == 2].sum() == 1         # limited by min_train: 4 - 3
    assert mask[users == 3].sum() == 0         # exactly min_train ratings -> nothing held out
    assert mask[users == 4].sum() == 0


def test_split_is_deterministic_and_seed_sensitive():
    users = _users([40, 40, 40])
    a = holdout_split(users, seed=7)
    b = holdout_split(users, seed=7)
    c = holdout_split(users, seed=8)
    assert (a == b).all()
    assert (a != c).any()


def test_split_works_when_rows_are_not_sorted_by_user():
    users = np.array([2, 0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1])
    mask = holdout_split(users, test_fraction=0.34, seed=3, min_train=2)
    assert mask.shape == users.shape
    for u in (0, 1, 2):
        assert (users == u).sum() - mask[users == u].sum() >= 2


def test_split_empty_input():
    assert holdout_split(np.array([], dtype=int)).shape == (0,)


def test_synthetic_shapes_ranges_and_uniqueness():
    ratings, movies = make_synthetic(n_users=60, n_items=80, seed=5)
    n = len(ratings["rating"])
    assert n > 60 * 10 - 1
    assert ratings["rating"].min() >= 0.5 and ratings["rating"].max() <= 5.0
    assert np.all((ratings["rating"] * 2) % 1 == 0)  # half-star steps
    pairs = set(zip(ratings["userId"].tolist(), ratings["movieId"].tolist()))
    assert len(pairs) == n                            # no duplicate (user, movie)
    assert len(movies) == 80
    assert set(ratings["movieId"].tolist()) <= {m[0] for m in movies}


def test_synthetic_is_deterministic():
    a, _ = make_synthetic(seed=11)
    b, _ = make_synthetic(seed=11)
    assert (a["rating"] == b["rating"]).all()
