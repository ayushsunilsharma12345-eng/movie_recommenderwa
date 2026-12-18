# Producing the numbers for the resume bullets

The three resume bullets this project fills:
1. *Developed a recommender using collaborative filtering and cosine similarity on [N] ratings from [N] users.*
2. *Achieved Precision@10 of [x] and RMSE of [y] on held-out data; inference in [z] ms per request.*
3. *Processed the dataset in [s] s with Polars and built an interactive Streamlit dashboard.*

## Steps
1. `make install`
2. Get a **fixed benchmark** dataset: `make data-100k` (MovieLens 100K: ~100k ratings, 943 users, ~1.7k movies).
3. `python -m movierec.evaluate --data-dir data/ml-100k` (about a minute on a laptop CPU; add `--skip-mf` for a faster run).
4. Open `results/RESUME_VALUES.md`: it contains every value, the full model comparison and the protocol.
5. Repeat with `--seed 1`, `--seed 2`, ... and report a typical value (or mean +/- spread) rather than one lucky split.
6. `python -m movierec.train --data-dir data/ml-100k && make app` to confirm the dashboard works with the same data.

## Rules for quoting the numbers
- **N ratings / N users**: use the *filtered* counts from the report and name the dataset ("MovieLens 100K").
- **Precision@10 and RMSE**: quote both for the *same model* and name it (e.g. "cosine item-kNN with popularity prior").
  Look at the `popularity` row: if your model does not beat it on Precision@10 and NDCG@10, say what you really measured
  or improve the model before quoting.
- **ms per request**: the p50 latency of that model (batch size 1, CPU). Mention CPU and the dataset size.
- **Polars seconds**: the `preprocess_seconds` value; mention the dataset size. For 100K ratings it will be a fraction of
  a second, which is honest but not impressive; do not scale the claim.
- Never use numbers from `make synthetic`: the report marks them SYNTHETIC.

## Reproducibility
`results/metrics.json` records the dataset statistics, all hyper-parameters, the seed, the tuned blend weights and the
software environment (Python, platform, PyTorch version, thread count).
