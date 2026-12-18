import numpy as np
import pytest

pl = pytest.importorskip("polars")

from movierec.data import load_movielens
from movierec.synthetic import make_synthetic, write_movielens_csv


def test_iterative_filtering_dedup_and_indexing(tmp_path):
    (tmp_path / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n"
        "1,10,5.0,1\n1,20,4.0,1\n1,30,3.0,1\n1,10,2.0,5\n"   # duplicate (1,10): the last one wins
        "2,10,4.0,1\n2,20,2.0,1\n2,30,5.0,1\n"
        "3,10,1.0,1\n3,99,5.0,1\n"                             # movie 99 is rated once; user 3 would be left with 1 rating
    )
    (tmp_path / "movies.csv").write_text('movieId,title,genres\n10,"Toy Story, A (1995)",Animation|Comedy\n20,B (2000),Drama\n30,C (2001),Action\n99,D (2002),Drama\n')
    ds = load_movielens(tmp_path, min_user_ratings=2, min_item_ratings=2, name="tiny")

    assert ds.stats["raw_ratings"] == 9 and ds.stats["raw_users"] == 3 and ds.stats["raw_movies"] == 4
    # movie 99 (1 rating) goes, which leaves user 3 with one rating, so user 3 goes too
    assert (ds.n_users, ds.n_items, len(ds.rating)) == (2, 3, 6)
    assert ds.user_ids.tolist() == [1, 2] and ds.movie_ids.tolist() == [10, 20, 30]
    assert ds.rating[(ds.user_idx == 0) & (ds.item_idx == 0)][0] == pytest.approx(2.0)
    assert ds.titles[0] == "Toy Story, A (1995)"          # quoted comma survives CSV parsing
    assert ds.stats["preprocess_seconds"] > 0


def test_indices_are_contiguous_on_synthetic_data(tmp_path):
    ratings, movies = make_synthetic(n_users=50, n_items=70, seed=4)
    write_movielens_csv(tmp_path, ratings, movies)
    ds = load_movielens(tmp_path, 5, 5)
    assert ds.user_idx.min() == 0 and ds.user_idx.max() == ds.n_users - 1
    assert ds.item_idx.min() == 0 and ds.item_idx.max() == ds.n_items - 1
    assert np.all(np.diff(ds.movie_ids) > 0)               # sorted, unique original ids
    assert len(ds.titles) == ds.n_items == len(ds.genres)
    assert 0 < ds.stats["density"] <= 1


def test_missing_files_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_movielens(tmp_path)
