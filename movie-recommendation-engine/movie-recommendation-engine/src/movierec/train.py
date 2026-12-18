"""Fit the models on ALL ratings and write ``artifacts/model.pt`` for the dashboard / Recommender.

    python -m movierec.train --data-dir data/ml-latest-small

(Use ``python -m movierec.evaluate`` for honest hold-out metrics; this command is for serving.)
The popularity-blend weights default to the values tuned by the last evaluation run (results/metrics.json).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import EvalConfig, KNNConfig, MFConfig
from .data import Dataset, load_movielens
from .matrix import dense_matrix
from .models import BiasedMF, ItemKNN, fit_mf


def build_artifacts(ds: Dataset, kcfg: KNNConfig = KNNConfig(), mcfg: MFConfig = MFConfig(), alpha_knn: float = 0.5,
                    alpha_mf: float = 0.5, seed: int = 42, skip_mf: bool = False) -> dict:
    torch.manual_seed(seed)
    R = dense_matrix(ds.n_users, ds.n_items, ds.user_idx, ds.item_idx, ds.rating)
    knn = ItemKNN(kcfg).fit(R)

    art: dict = {
        "version": 1,
        "dataset": ds.name,
        "stats": ds.stats,
        "user_ids": torch.as_tensor(ds.user_ids),
        "movie_ids": torch.as_tensor(ds.movie_ids),
        "titles": ds.titles,
        "genres": ds.genres,
        "train": {"user_idx": torch.as_tensor(ds.user_idx), "item_idx": torch.as_tensor(ds.item_idx), "rating": torch.as_tensor(ds.rating)},
        "knn": {"nbr_idx": knn.nbr_idx, "nbr_sim": knn.nbr_sim, "item_mean": knn.item_mean, "global_mean": knn.global_mean, "cfg": asdict(kcfg)},
        "alpha": {"knn": float(alpha_knn), "mf": float(alpha_mf)},
        "mf": None,
        "rating_hist": {str(v): int(c) for v, c in zip(*np.unique(ds.rating, return_counts=True))},
        "genre_counts": dict(Counter(g for gs in ds.genres for g in gs.split("|")).most_common(20)),
    }
    if not skip_mf:
        mf = BiasedMF(ds.n_users, ds.n_items, mcfg.dim, knn.global_mean)
        fit_mf(mf, ds.user_idx, ds.item_idx, ds.rating, mcfg, seed)
        art["mf"] = {"state_dict": mf.state_dict(), "dim": mcfg.dim, "global_mean": knn.global_mean}
    return art


def _tuned_alpha(results_path: Path) -> tuple[float, float]:
    try:
        tuned = json.loads(results_path.read_text())["tuned_popularity_weight"]
        return tuned["item_knn_cosine"]["alpha"], tuned.get("biased_mf", {}).get("alpha", 0.5)
    except Exception:
        return 0.5, 0.5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/ml-latest-small")
    ap.add_argument("--out", default="artifacts/model.pt")
    ap.add_argument("--alpha-knn", type=float, default=None)
    ap.add_argument("--alpha-mf", type=float, default=None)
    ap.add_argument("--skip-mf", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ecfg = EvalConfig()
    ds = load_movielens(args.data_dir, ecfg.min_user_ratings, ecfg.min_item_ratings)
    a_knn, a_mf = _tuned_alpha(Path("results/metrics.json"))
    art = build_artifacts(ds, alpha_knn=args.alpha_knn if args.alpha_knn is not None else a_knn,
                          alpha_mf=args.alpha_mf if args.alpha_mf is not None else a_mf, seed=args.seed, skip_mf=args.skip_mf)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(art, out)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB): {ds.n_users} users, {ds.n_items} movies, {len(ds.rating)} ratings")


if __name__ == "__main__":
    main()
