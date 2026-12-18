# Movie Recommendation Engine

Collaborative-filtering recommender built with **PyTorch** and **Polars**, with a **Streamlit** dashboard.

- **Item-based collaborative filtering with cosine similarity**: similarities on item-mean-centred ratings, shrunk by
  co-rating count, top-k neighbours, rating prediction from the neighbours a user has rated.
- **Biased matrix factorization** (PyTorch `nn.Embedding`, Adam, L2, early stopping) as a second model.
- **Polars pipeline**: read, de-duplicate, iteratively filter sparse users/movies, build contiguous indices, timed.
- **Honest evaluation**: per-user hold-out; RMSE, Precision/Recall/NDCG@10, HitRate, coverage, fit time and
  single-request latency; non-personalised baselines reported next to the models; the popularity-blend weight is tuned
  on a validation slice of the *training* data, never on the test set.
- **Dashboard**: recommendations for existing users, cold-start recommendations from a few ratings you enter, similar
  movies, model comparison and data views.

Algorithms, formulas and trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Producing the numbers for your resume: [docs/MEASURING.md](docs/MEASURING.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install                 # pip install -e ".[app,dev]"
make data-100k               # fixed MovieLens-100K benchmark (or `make data` for ml-latest-small)
python -m movierec.evaluate --data-dir data/ml-100k      # -> results/metrics.json and results/RESUME_VALUES.md
python -m movierec.train    --data-dir data/ml-100k      # fit on all ratings -> artifacts/model.pt
make app                     # streamlit run app/streamlit_app.py
```
The Makefile targets `evaluate` and `train` default to `data/ml-latest-small`; pass `--data-dir` as above for ml-100k.

No download? `make synthetic` creates a small SYNTHETIC dataset so you can try the whole pipeline offline. Metrics on
it are only a smoke test and are labelled as such in every output.

## Use it from Python

```python
from movierec.recommender import Recommender

rec = Recommender.load("artifacts/model.pt")
rec.recommend_for_user(user_id=1, k=10)                                   # existing user
rec.recommend_for_ratings({movie_id_a: 5.0, movie_id_b: 4.0}, k=10)       # cold start
rec.similar_movies(movie_id_a, k=10)
```

## Tests

```bash
pytest
```
The suite cross-checks the PyTorch implementations against independent NumPy reference implementations
(`tests/reference.py`) and hand-computed examples (similarity 0.8979 and prediction 4.583 on a 4x3 matrix, known
Precision/Recall/NDCG values). Tests that need PyTorch/Polars skip automatically if those are not installed.

## Project layout

```
src/movierec/
  data.py          Polars loading, cleaning, filtering, indexing
  split.py         per-user hold-out split (NumPy)
  models/          knn.py (cosine item-kNN), mf.py (biased MF), baselines.py, hybrid.py (popularity blend)
  metrics.py       RMSE, Precision/Recall/NDCG/HitRate@k, coverage
  evaluate.py      evaluation pipeline + resume-values report
  train.py         fit on all data -> artifacts/model.pt
  recommender.py   inference service (existing users, cold start, similar movies)
  synthetic.py     offline demo data
app/streamlit_app.py
scripts/download_movielens.py
```

## Data and attribution

MovieLens data is provided by GroupLens Research for non-commercial research and education; do not redistribute it.
Please cite: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4),
19:1-19:19. https://doi.org/10.1145/2827872. GroupLens states that the "latest" datasets change over time and are not
appropriate for reporting research results; use **ml-100k** for numbers you quote.

## Status

Written in an environment with no network access and without PyTorch, Polars or Streamlit installed, so the model,
data-loading and dashboard code **has not been executed**. What was verified there: all files parse; the split logic,
synthetic generator and NumPy reference implementations pass their tests; the algorithm design was sanity-checked with
the NumPy reference on synthetic data (cosine item-kNN reached RMSE 0.65 vs 0.77 for item means and 0.88 for the global
mean). Expect a short first-run debugging pass; if `pytest` reports failures in `test_models.py`, the NumPy reference is
the ground truth to debug against.
