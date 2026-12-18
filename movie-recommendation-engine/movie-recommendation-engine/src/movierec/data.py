"""Polars data pipeline: load MovieLens CSVs, clean, filter sparse users/movies and build contiguous indices."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


@dataclass
class Dataset:
    name: str
    user_idx: np.ndarray      # int64, contiguous 0..n_users-1
    item_idx: np.ndarray      # int64, contiguous 0..n_items-1
    rating: np.ndarray        # float32
    timestamp: np.ndarray     # int64
    user_ids: np.ndarray      # original userId for each user_idx
    movie_ids: np.ndarray     # original movieId for each item_idx
    titles: list[str]
    genres: list[str]
    stats: dict

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.movie_ids)


def _filter_min_counts(ratings: pl.DataFrame, min_user: int, min_item: int) -> pl.DataFrame:
    """Alternately drop movies/users below the thresholds until nothing changes (removing one can push the other under)."""
    while True:
        before = ratings.height
        item_ok = ratings.group_by("movieId").agg(pl.len().alias("n")).filter(pl.col("n") >= min_item).select("movieId")
        ratings = ratings.join(item_ok, on="movieId", how="inner")
        user_ok = ratings.group_by("userId").agg(pl.len().alias("n")).filter(pl.col("n") >= min_user).select("userId")
        ratings = ratings.join(user_ok, on="userId", how="inner")
        if ratings.height == before:
            return ratings


def load_movielens(data_dir: str | Path, min_user_ratings: int = 5, min_item_ratings: int = 5, name: str | None = None) -> Dataset:
    """Load ``ratings.csv`` + ``movies.csv`` (MovieLens latest-small format). Returns a :class:`Dataset`.

    ``stats['preprocess_seconds']`` covers reading, de-duplicating, filtering and indexing with Polars.
    """
    d = Path(data_dir)
    for f in ("ratings.csv", "movies.csv"):
        if not (d / f).exists():
            raise FileNotFoundError(f"{d / f} not found. Run `python scripts/download_movielens.py` (or `python -m movierec.synthetic`).")

    t0 = time.perf_counter()
    ratings = pl.read_csv(d / "ratings.csv").select(["userId", "movieId", "rating", "timestamp"])
    raw_rows = ratings.height
    raw_users = ratings.get_column("userId").n_unique()
    raw_items = ratings.get_column("movieId").n_unique()

    ratings = ratings.with_columns(pl.col("rating").cast(pl.Float32))
    ratings = ratings.unique(subset=["userId", "movieId"], keep="last")  # one rating per (user, movie)
    ratings = _filter_min_counts(ratings, min_user_ratings, min_item_ratings)
    if ratings.height == 0:
        raise ValueError("No ratings left after filtering; lower min_user_ratings / min_item_ratings.")

    user_ids = np.array(ratings.get_column("userId").unique().sort().to_numpy())
    movie_ids = np.array(ratings.get_column("movieId").unique().sort().to_numpy())
    user_map = pl.DataFrame({"userId": user_ids, "user_idx": np.arange(len(user_ids), dtype=np.int64)})
    item_map = pl.DataFrame({"movieId": movie_ids, "item_idx": np.arange(len(movie_ids), dtype=np.int64)})

    indexed = ratings.join(user_map, on="userId", how="inner").join(item_map, on="movieId", how="inner").sort(["user_idx", "item_idx"])
    movies = pl.read_csv(d / "movies.csv")
    meta = item_map.join(movies, on="movieId", how="left").sort("item_idx")
    elapsed = time.perf_counter() - t0

    n_users, n_items, n_ratings = len(user_ids), len(movie_ids), indexed.height
    stats = {
        "dataset": name or d.name,
        "raw_ratings": int(raw_rows),
        "raw_users": int(raw_users),
        "raw_movies": int(raw_items),
        "ratings": int(n_ratings),
        "users": int(n_users),
        "movies": int(n_items),
        "density": float(n_ratings / (n_users * n_items)),
        "min_user_ratings": min_user_ratings,
        "min_item_ratings": min_item_ratings,
        "preprocess_seconds": round(elapsed, 4),
    }
    return Dataset(
        name=stats["dataset"],
        user_idx=np.array(indexed.get_column("user_idx").to_numpy()),
        item_idx=np.array(indexed.get_column("item_idx").to_numpy()),
        rating=np.array(indexed.get_column("rating").to_numpy(), dtype=np.float32),
        timestamp=np.array(indexed.get_column("timestamp").to_numpy(), dtype=np.int64),
        user_ids=user_ids,
        movie_ids=movie_ids,
        titles=meta.get_column("title").fill_null("Unknown title").to_list(),
        genres=meta.get_column("genres").fill_null("(no genres listed)").to_list(),
        stats=stats,
    )
