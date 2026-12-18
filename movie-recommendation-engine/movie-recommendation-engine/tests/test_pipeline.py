import json

import numpy as np
import pytest

pytest.importorskip("polars")
torch = pytest.importorskip("torch")

from movierec.config import EvalConfig, KNNConfig, MFConfig
from movierec.evaluate import run_evaluation
from movierec.synthetic import make_synthetic, write_movielens_csv

MODELS = ["popularity", "item_mean", "item_knn_cosine", "item_knn_cosine+popularity", "biased_mf", "biased_mf+popularity"]


def test_end_to_end_evaluation_on_synthetic_data(tmp_path):
    ratings, movies = make_synthetic(n_users=150, n_items=120, mean_ratings_per_user=35, seed=2)
    data_dir = tmp_path / "synthetic"
    write_movielens_csv(data_dir, ratings, movies)

    res = run_evaluation(data_dir, tmp_path / "out", EvalConfig(), KNNConfig(k_neighbors=20), MFConfig(epochs=3, batch_size=256), latency_requests=5)

    assert res["synthetic"] is True
    assert list(res["models"]) == MODELS
    for name, m in res["models"].items():
        for key in ("rmse", "precision@10", "recall@10", "ndcg@10", "coverage", "fit_seconds"):
            assert np.isfinite(m[key]), (name, key)
        assert m["latency_ms"]["p95_ms"] >= m["latency_ms"]["p50_ms"] > 0
    assert res["models"]["item_knn_cosine"]["rmse"] < res["baseline_global_mean_rmse"]
    # hybrids only change the ranking, never the rating predictions
    assert res["models"]["item_knn_cosine+popularity"]["rmse"] == res["models"]["item_knn_cosine"]["rmse"]

    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["dataset"]["ratings"] == res["dataset"]["ratings"]
    assert "SYNTHETIC" in (tmp_path / "out" / "RESUME_VALUES.md").read_text()
