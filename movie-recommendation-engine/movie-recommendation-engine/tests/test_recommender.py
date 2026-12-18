import pytest

pytest.importorskip("polars")
torch = pytest.importorskip("torch")

from movierec.config import KNNConfig, MFConfig
from movierec.data import load_movielens
from movierec.recommender import Recommender
from movierec.synthetic import make_synthetic, write_movielens_csv
from movierec.train import build_artifacts


def _recommender(tmp_path):
    ratings, movies = make_synthetic(n_users=80, n_items=90, mean_ratings_per_user=30, seed=3)
    write_movielens_csv(tmp_path / "d", ratings, movies)
    ds = load_movielens(tmp_path / "d", 5, 5)
    art = build_artifacts(ds, KNNConfig(k_neighbors=15), MFConfig(epochs=2, batch_size=256), alpha_knn=0.5, alpha_mf=0.5)
    path = tmp_path / "model.pt"
    torch.save(art, path)
    return Recommender.load(path)


def test_recommendations_never_repeat_seen_movies(tmp_path):
    rec = _recommender(tmp_path)
    uid = rec.user_ids[0]
    seen = {rec.movie_ids[j] for j in (rec.R[0] > 0).nonzero().flatten().tolist()}
    assert {"knn_pop", "knn", "popularity", "mf", "mf_pop"} <= set(rec.models)
    for model in rec.models:
        recs = rec.recommend_for_user(uid, 5, model)
        assert len(recs) == 5
        assert not ({r.movie_id for r in recs} & seen), model
        assert all(0.5 <= r.predicted_rating <= 5.0 for r in recs)


def test_cold_start_recommendations_exclude_the_supplied_movies(tmp_path):
    rec = _recommender(tmp_path)
    liked = {mid: 5.0 for mid, _ in rec.popular_movies(3)}
    recs = rec.recommend_for_ratings(liked, 5)
    assert len(recs) == 5
    assert not ({r.movie_id for r in recs} & set(liked))


def test_similar_movies_exclude_the_query_movie_and_are_sorted(tmp_path):
    rec = _recommender(tmp_path)
    mid = rec.popular_movies(1)[0][0]
    sims = rec.similar_movies(mid, 5)
    assert all(m != mid for m, _, _, _ in sims)
    scores = [s for _, _, _, s in sims]
    assert scores == sorted(scores, reverse=True)


def test_errors_for_unknown_inputs(tmp_path):
    rec = _recommender(tmp_path)
    with pytest.raises(KeyError):
        rec.recommend_for_user(-1)
    with pytest.raises(ValueError):
        rec.recommend_for_ratings({-5: 3.0})


def test_title_search_is_case_insensitive(tmp_path):
    rec = _recommender(tmp_path)
    assert rec.search_titles("synthetic movie 1", 5)
