# Architecture and design notes

## Pipeline
```
ratings.csv / movies.csv
   -> Polars: read, cast, de-duplicate (last rating wins), iteratively drop users/movies below the minimum counts,
      map ids to contiguous indices                                     [data.py, timed -> "preprocess_seconds"]
   -> per-user hold-out split (20% of each user's ratings, >= 3 kept for training)   [split.py]
   -> dense user x item tensor (0 = unrated)                            [matrix.py]
   -> models: popularity, item mean, cosine item-kNN, biased MF (+ popularity-blended rankers)
   -> metrics on the held-out ratings                                   [metrics.py, evaluate.py]
```

## Item-based cosine collaborative filtering (`models/knn.py`)
1. **Damped item means** `m_i = (sum_u r_ui + d * mu) / (n_i + d)` pull movies with few ratings toward the global mean `mu`.
2. **Centre** every observed rating: `r~_ui = r_ui - m_i` (unobserved stay 0).
3. **Cosine similarity** of the centred item columns: `s_ij = <r~_i, r~_j> / (|r~_i| |r~_j|)`.
4. **Shrinkage** `s_ij <- s_ij * n_ij / (n_ij + lambda)` with `n_ij` = number of users who rated both, so similarities
   backed by two or three shared raters are discounted.
5. Keep the `k` most similar items per item (positive similarities only), computed in blocks to bound memory.
6. **Predict** `r_hat_ui = m_i + sum_{j in N_k(i)} s_ij r~_uj / sum_{j in N_k(i)} s_ij` over the neighbours `j` the user rated
   (falls back to `m_i`), clipped to [0.5, 5].
New users work without retraining: build their rating row and call `predict_rows` (used by the dashboard's cold start).

## Biased matrix factorization (`models/mf.py`)
`r_hat_ui = mu + b_u + b_i + p_u . q_i` with `nn.Embedding` parameters, Adam, mini-batch MSE plus L2 on the parameters
touched by each batch, and early stopping on a validation slice of the training ratings (best weights restored).

## Why rankings are blended with popularity (`models/hybrid.py`)
Ranking purely by predicted rating tends to surface obscure movies that a handful of similar users loved. Evaluated on
held-out *observed* ratings this often scores below simply recommending the most-rated movies. In the NumPy design check on
synthetic data, popularity reached Precision@10 0.067 against 0.031 for pure item-kNN, while a popularity-blended ranking
reached 0.076. A small popularity prior fixes the ranking: `score = z(predicted rating) + alpha * z(log(1 + n_ratings))`.
`alpha` is chosen from `{0, 0.25, 0.5, 1, 2}` by NDCG@10 on a validation slice carved from the training data (the test
split is not touched), and the evaluation reports pure and blended variants side by side. Rating predictions (RMSE)
are never altered by the blend. (The synthetic numbers only illustrate the design; real results come from your run.)

## Evaluation protocol (`evaluate.py`)
- **Split**: for each user, `ceil(0.2 n)` random ratings are held out, never leaving fewer than 3 for training.
- **RMSE**: predicted vs actual rating on all held-out ratings (the global-mean RMSE is printed for context).
- **Ranking**: for each user, rank all movies they did not rate in training; *relevant* = held-out rating >= 4.0.
  Precision@k = hits/k, Recall@k = hits/#relevant, NDCG@k with binary gains, HitRate@k, and catalogue coverage; all averaged
  over users with at least one relevant held-out item.
- **Latency**: wall-clock time to produce one user's top-10 list (batch size 1, CPU, `torch.get_num_threads()` threads),
  p50/p95 over 300 requests after warm-up.
- **Caveat**: absolute Precision@10 values depend heavily on protocol (hold-out scheme, relevance threshold, candidate set)
  and are not comparable with numbers from papers that use a different one. Always quote the protocol with the number.

## Honest limitations
- Dense user x item matrices: fine for MovieLens 100K/small (hundreds to thousands of items), not for 25M-scale data
  (use sparse tensors / approximate nearest neighbours there).
- Evaluation on observed ratings rewards popular items (exposure bias); the popularity baseline is therefore reported.
- No implicit feedback, content features or temporal modelling; a single random hold-out split (report variance by
  re-running with different `--seed` values for a tighter claim).
- The code was written without being executed end to end in the authoring environment (see README "Status").

## Good interview answers
| Question | Answer |
|---|---|
| Why centre ratings before cosine? | Raw cosine mostly measures "both are rated high"; centring compares who liked a movie more than usual. |
| Why shrink similarities? | Two items co-rated by 2 users can look perfectly similar by chance; discounting by `n/(n+lambda)` removes that noise. |
| Why damp item means? | A movie with a single 5-star rating would otherwise top every ranking. |
| Item-kNN vs MF? | kNN is explainable ("because you rated X") and supports new users instantly; MF usually gives a lower RMSE and compact models. |
| Why is popularity a strong baseline? | Held-out ratings come from what users chose to watch, so popular items are over-represented. |
| How do you avoid tuning on the test set? | The blend weight is chosen on a validation slice of the training data; the test split is used once. |
