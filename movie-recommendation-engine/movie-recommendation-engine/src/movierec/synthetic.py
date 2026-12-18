"""Synthetic MovieLens-shaped data for offline development and tests.

SYNTHETIC DATA: any metric computed on it is only a pipeline smoke test and must never be reported as a result.
Core generation is NumPy-only; ``write_movielens_csv`` writes ``ratings.csv`` / ``movies.csv`` like MovieLens.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Thriller", "Animation", "Documentary"]


def make_synthetic(n_users: int = 300, n_items: int = 400, dim: int = 6, mean_ratings_per_user: float = 30.0, seed: int = 0):
    """Return (ratings, movies): ratings = dict of arrays userId/movieId/rating/timestamp, movies = list of tuples."""
    rng = np.random.default_rng(seed)
    user_f = rng.normal(size=(n_users, dim))
    item_f = rng.normal(size=(n_items, dim))
    user_b = rng.normal(0.0, 0.3, n_users)
    item_b = rng.normal(0.0, 0.5, n_items)
    popularity = rng.lognormal(0.0, 1.0, n_items)
    p = popularity / popularity.sum()

    users, items = [], []
    for u in range(n_users):
        m = int(np.clip(rng.poisson(mean_ratings_per_user), 10, n_items))
        chosen = rng.choice(n_items, size=m, replace=False, p=p)
        users.extend([u] * m)
        items.extend(chosen.tolist())
    users = np.asarray(users)
    items = np.asarray(items)

    raw = 3.4 + user_b[users] + item_b[items] + 0.6 * (user_f[users] * item_f[items]).sum(axis=1) / np.sqrt(dim)
    raw += rng.normal(0.0, 0.4, len(users))
    rating = np.clip(np.round(raw * 2) / 2, 0.5, 5.0)

    ratings = {
        "userId": users + 1,
        "movieId": (items + 1) * 10,  # non-contiguous ids so index mapping is exercised
        "rating": rating,
        "timestamp": 1_000_000_000 + rng.integers(0, 10_000_000, len(users)),
    }
    movies = [
        ((i + 1) * 10, f"Synthetic Movie {i + 1} ({1980 + i % 40})", "|".join(rng.choice(GENRES, size=2, replace=False)))
        for i in range(n_items)
    ]
    return ratings, movies


def write_movielens_csv(out_dir: str | Path, ratings: dict, movies: list) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ratings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for row in zip(ratings["userId"], ratings["movieId"], ratings["rating"], ratings["timestamp"]):
            w.writerow([int(row[0]), int(row[1]), float(row[2]), int(row[3])])
    with open(out / "movies.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        w.writerows(movies)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ratings, movies = make_synthetic(args.users, args.items, seed=args.seed)
    write_movielens_csv(args.out, ratings, movies)
    print(f"Wrote SYNTHETIC data ({len(ratings['rating'])} ratings) to {args.out}. Metrics on it are NOT valid results.")


if __name__ == "__main__":
    main()
