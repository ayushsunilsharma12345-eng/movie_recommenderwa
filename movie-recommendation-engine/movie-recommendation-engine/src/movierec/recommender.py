"""Inference service used by the Streamlit dashboard (and usable from any Python code)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import RATING_MAX, RATING_MIN, KNNConfig
from .matrix import dense_matrix
from .models import BiasedMF, HybridRanker, ItemKNN, Popularity, blend


@dataclass
class Recommendation:
    movie_id: int
    title: str
    genres: str
    predicted_rating: float
    because: list[str] = field(default_factory=list)  # movies the user rated that are most similar to this one


class Recommender:
    def __init__(self, art: dict):
        self.art = art
        self.user_ids: list[int] = art["user_ids"].tolist()
        self.movie_ids: list[int] = art["movie_ids"].tolist()
        self.titles: list[str] = art["titles"]
        self.genres: list[str] = art["genres"]
        self.n_users, self.n_items = len(self.user_ids), len(self.movie_ids)
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.movie_index = {m: i for i, m in enumerate(self.movie_ids)}

        t = art["train"]
        self.R = dense_matrix(self.n_users, self.n_items, t["user_idx"].numpy(), t["item_idx"].numpy(), t["rating"].numpy())
        self.counts = (self.R > 0).sum(dim=0).to(torch.float32)

        k = art["knn"]
        self.knn = ItemKNN(KNNConfig(**k["cfg"]))
        self.knn.nbr_idx, self.knn.nbr_sim, self.knn.item_mean, self.knn.global_mean = k["nbr_idx"], k["nbr_sim"], k["item_mean"], k["global_mean"]

        self.models = {
            "knn_pop": HybridRanker(self.knn, self.counts, art["alpha"]["knn"]),
            "knn": self.knn,
            "popularity": Popularity().fit(self.R),
        }
        if art.get("mf"):
            mf = BiasedMF(self.n_users, self.n_items, art["mf"]["dim"], art["mf"]["global_mean"])
            mf.load_state_dict(art["mf"]["state_dict"])
            mf.eval()
            self.models["mf"] = mf
            self.models["mf_pop"] = HybridRanker(mf, self.counts, art["alpha"]["mf"])
        self.pop_z = self.models["knn_pop"].pop_z
        self.alpha_knn = art["alpha"]["knn"]

    @classmethod
    def load(cls, path: str | Path = "artifacts/model.pt") -> "Recommender":
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    # ---- helpers ----------------------------------------------------------------------------
    def _because(self, item: int, user_row: torch.Tensor, n: int = 2) -> list[str]:
        idx, sim = self.knn.nbr_idx[item], self.knn.nbr_sim[item]
        out = []
        for j, s in zip(idx.tolist(), sim.tolist()):  # neighbours are sorted by similarity, descending
            if s > 0 and user_row[j] > 0:
                out.append(self.titles[j])
                if len(out) == n:
                    break
        return out

    def _top(self, rank: torch.Tensor, seen: torch.Tensor, k: int) -> list[int]:
        return rank.masked_fill(seen, float("-inf")).topk(min(k, self.n_items)).indices.tolist()

    def _build(self, items: list[int], pred: torch.Tensor, user_row: torch.Tensor) -> list[Recommendation]:
        return [Recommendation(self.movie_ids[i], self.titles[i], self.genres[i], float(pred[i]), self._because(i, user_row)) for i in items]

    # ---- public API ---------------------------------------------------------------------------
    def recommend_for_user(self, user_id: int, k: int = 10, model: str = "knn_pop") -> list[Recommendation]:
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user id {user_id}")
        u = self.user_index[user_id]
        m = self.models[model]
        uid = torch.tensor([u])
        rank = m.rank_scores_for_users(self.R, uid)[0]
        pred = m.scores_for_users(self.R, uid)[0]
        return self._build(self._top(rank, self.R[u] > 0, k), pred, self.R[u])

    def recommend_for_ratings(self, ratings: dict[int, float], k: int = 10) -> list[Recommendation]:
        """Cold start: recommend for someone who is not in the data, from a handful of {movie_id: rating} (item-kNN only)."""
        row = torch.zeros(1, self.n_items)
        for movie_id, rating in ratings.items():
            if movie_id in self.movie_index:
                row[0, self.movie_index[movie_id]] = min(max(float(rating), RATING_MIN), RATING_MAX)
        if not (row > 0).any():
            raise ValueError("None of the supplied movies are in the catalogue")
        pred = self.knn.predict_rows(row)
        rank = blend(pred, self.pop_z, self.alpha_knn)[0]
        return self._build(self._top(rank, row[0] > 0, k), pred[0], row[0])

    def similar_movies(self, movie_id: int, k: int = 10) -> list[tuple[int, str, str, float]]:
        i = self.movie_index[movie_id]
        out = []
        for j, s in zip(self.knn.nbr_idx[i].tolist(), self.knn.nbr_sim[i].tolist()):
            if s > 0:
                out.append((self.movie_ids[j], self.titles[j], self.genres[j], s))
            if len(out) == k:
                break
        return out

    def search_titles(self, query: str, limit: int = 20) -> list[tuple[int, str]]:
        q = query.strip().lower()
        hits = [i for i, t in enumerate(self.titles) if q in t.lower()]
        hits.sort(key=lambda i: -float(self.counts[i]))
        return [(self.movie_ids[i], self.titles[i]) for i in hits[:limit]]

    def popular_movies(self, n: int = 50) -> list[tuple[int, str]]:
        idx = self.counts.topk(min(n, self.n_items)).indices.tolist()
        return [(self.movie_ids[i], self.titles[i]) for i in idx]

    def time_request(self, user_id: int, k: int = 10, model: str = "knn_pop") -> float:
        """Milliseconds to produce one user's top-k list."""
        t0 = time.perf_counter()
        self.recommend_for_user(user_id, k, model)
        return (time.perf_counter() - t0) * 1000.0
