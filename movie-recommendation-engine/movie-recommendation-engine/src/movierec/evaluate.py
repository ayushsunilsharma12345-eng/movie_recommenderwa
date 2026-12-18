"""Hold-out evaluation: RMSE, Precision/Recall/NDCG@k, coverage, fit time and single-request latency.

    python -m movierec.evaluate --data-dir data/ml-latest-small

Writes results/metrics.json and results/RESUME_VALUES.md. The popularity-blend weight is tuned on a validation
slice of the TRAINING data only; the test split is used once, for the final numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import EvalConfig, KNNConfig, MFConfig
from .data import Dataset, load_movielens
from .matrix import dense_matrix
from .metrics import ranking_metrics, rmse
from .models import BiasedMF, HybridRanker, ItemKNN, ItemMean, Popularity, blend, fit_mf, popularity_prior
from .models.base import Model
from .split import holdout_split

ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0)


def _bool_matrix(n_users: int, n_items: int, u: np.ndarray, i: np.ndarray) -> torch.Tensor:
    m = torch.zeros(n_users, n_items, dtype=torch.bool)
    m[torch.as_tensor(u, dtype=torch.long), torch.as_tensor(i, dtype=torch.long)] = True
    return m


def measure_latency(model: Model, R: torch.Tensor, k: int, n_requests: int = 300, warmup: int = 20, seed: int = 0) -> dict:
    """Time to produce one user's top-k list (batch size 1): score all items, drop seen ones, take the top k."""
    rng = np.random.default_rng(seed)
    users = rng.integers(0, R.shape[0], n_requests + warmup)
    times = []
    for n, u in enumerate(users):
        t0 = time.perf_counter()
        uid = torch.tensor([int(u)])
        scores = model.rank_scores_for_users(R, uid).masked_fill(R[uid] > 0, float("-inf"))
        _ = scores.topk(min(k, R.shape[1]), dim=1).indices.tolist()
        dt = (time.perf_counter() - t0) * 1000.0
        if n >= warmup:
            times.append(dt)
    arr = np.asarray(times)
    return {"p50_ms": round(float(np.percentile(arr, 50)), 3), "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "mean_ms": round(float(arr.mean()), 3), "requests": len(arr)}


def _fit_mf(ds_users, ds_items, ds_ratings, n_users, n_items, global_mean, cfg: MFConfig, seed: int):
    torch.manual_seed(seed)
    model = BiasedMF(n_users, n_items, cfg.dim, global_mean)
    info = fit_mf(model, ds_users, ds_items, ds_ratings, cfg, seed)
    return model, info


def _tune_alphas(u, i, r, n_users, n_items, ecfg: EvalConfig, kcfg: KNNConfig, mcfg: MFConfig, skip_mf: bool) -> dict:
    """Choose the popularity-blend weight for each base model on a validation slice carved out of the training data."""
    val_mask = holdout_split(u, 0.1, ecfg.seed + 1, min_train=2)
    sub_u, sub_i, sub_r = u[~val_mask], i[~val_mask], r[~val_mask]
    R_sub = dense_matrix(n_users, n_items, sub_u, sub_i, sub_r)
    train_mask = R_sub > 0
    vu, vi, vr = u[val_mask], i[val_mask], r[val_mask]
    sel = vr >= ecfg.relevance_threshold
    relevant = _bool_matrix(n_users, n_items, vu[sel], vi[sel])
    pop_z = popularity_prior((R_sub > 0).sum(dim=0).to(torch.float32))

    bases: dict[str, Model] = {"item_knn_cosine": ItemKNN(kcfg).fit(R_sub)}
    if not skip_mf:
        gm = float(R_sub.sum() / (R_sub > 0).sum())
        bases["biased_mf"] = _fit_mf(sub_u, sub_i, sub_r, n_users, n_items, gm, mcfg, ecfg.seed)[0]

    chosen: dict[str, dict] = {}
    for name, base in bases.items():
        S = base.predict_all(R_sub)
        best_alpha, best_ndcg, curve = 0.5, -1.0, {}
        for alpha in ALPHAS:  # ascending; strict '>' keeps the smaller alpha on ties
            m = ranking_metrics(blend(S, pop_z, alpha), train_mask, relevant, ecfg.k)
            curve[str(alpha)] = round(m["ndcg"], 4)
            if m["users_evaluated"] > 0 and m["ndcg"] > best_ndcg:
                best_alpha, best_ndcg = alpha, m["ndcg"]
        chosen[name] = {"alpha": best_alpha, "validation_ndcg_curve": curve}
    return chosen


def run_evaluation(
    data_dir: str | Path | None = None,
    out_dir: str | Path = "results",
    ecfg: EvalConfig = EvalConfig(),
    kcfg: KNNConfig = KNNConfig(),
    mcfg: MFConfig = MFConfig(),
    latency_requests: int = 300,
    skip_mf: bool = False,
    dataset: Dataset | None = None,
) -> dict:
    ds = dataset or load_movielens(data_dir, ecfg.min_user_ratings, ecfg.min_item_ratings)
    n_users, n_items = ds.n_users, ds.n_items
    torch.manual_seed(ecfg.seed)

    test_mask = holdout_split(ds.user_idx, ecfg.test_fraction, ecfg.seed, ecfg.min_train_per_user)
    tr_u, tr_i, tr_r = ds.user_idx[~test_mask], ds.item_idx[~test_mask], ds.rating[~test_mask]
    te_u, te_i, te_r = ds.user_idx[test_mask], ds.item_idx[test_mask], ds.rating[test_mask]
    R = dense_matrix(n_users, n_items, tr_u, tr_i, tr_r)
    train_mask = R > 0
    sel = te_r >= ecfg.relevance_threshold
    relevant = _bool_matrix(n_users, n_items, te_u[sel], te_i[sel])
    counts = train_mask.sum(dim=0).to(torch.float32)

    alphas = _tune_alphas(tr_u, tr_i, tr_r, n_users, n_items, ecfg, kcfg, mcfg, skip_mf)

    models: dict[str, Model] = {}
    fit_seconds: dict[str, float] = {}
    extras: dict = {}

    t = time.perf_counter(); models["popularity"] = Popularity().fit(R); fit_seconds["popularity"] = time.perf_counter() - t
    t = time.perf_counter(); models["item_mean"] = ItemMean().fit(R); fit_seconds["item_mean"] = time.perf_counter() - t
    t = time.perf_counter(); knn = ItemKNN(kcfg).fit(R); fit_seconds["item_knn_cosine"] = time.perf_counter() - t
    models["item_knn_cosine"] = knn
    models["item_knn_cosine+popularity"] = HybridRanker(knn, counts, alphas["item_knn_cosine"]["alpha"])
    fit_seconds["item_knn_cosine+popularity"] = fit_seconds["item_knn_cosine"]
    if not skip_mf:
        mf, info = _fit_mf(tr_u, tr_i, tr_r, n_users, n_items, float(R.sum() / train_mask.sum()), mcfg, ecfg.seed)
        models["biased_mf"] = mf
        models["biased_mf+popularity"] = HybridRanker(mf, counts, alphas["biased_mf"]["alpha"])
        fit_seconds["biased_mf"] = fit_seconds["biased_mf+popularity"] = info["seconds"]
        extras["mf_training"] = {k: info[k] for k in ("best_epoch", "best_val_rmse", "seconds")} | {"epochs_run": len(info["history"])}

    te_u_t, te_i_t, te_r_t = torch.as_tensor(te_u, dtype=torch.long), torch.as_tensor(te_i, dtype=torch.long), torch.as_tensor(te_r)
    global_mean = float(R.sum() / train_mask.sum())
    results: dict[str, dict] = {}
    for name, model in models.items():
        pred = model.predict_all(R)
        rank = model.rank_all(R)
        entry = {"rmse": round(rmse(pred[te_u_t, te_i_t], te_r_t), 4)}
        rm = ranking_metrics(rank, train_mask, relevant, ecfg.k)
        entry.update({f"precision@{rm['k']}": round(rm["precision"], 4), f"recall@{rm['k']}": round(rm["recall"], 4),
                      f"ndcg@{rm['k']}": round(rm["ndcg"], 4), f"hit_rate@{rm['k']}": round(rm["hit_rate"], 4),
                      "coverage": round(rm["coverage"], 4), "users_evaluated": rm["users_evaluated"]})
        entry["fit_seconds"] = round(fit_seconds[name], 3)
        entry["latency_ms"] = measure_latency(model, R, ecfg.k, latency_requests)
        results[name] = entry

    result = {
        "dataset": ds.stats,
        "synthetic": ds.name.startswith("synthetic"),
        "config": {"eval": asdict(ecfg), "knn": asdict(kcfg), "mf": asdict(mcfg)},
        "split": {"train_ratings": int(len(tr_r)), "test_ratings": int(len(te_r)), "relevant_test_ratings": int(sel.sum()),
                  "users_with_relevant": int(relevant.any(dim=1).sum())},
        "baseline_global_mean_rmse": round(rmse(torch.full_like(te_r_t, global_mean), te_r_t), 4),
        "tuned_popularity_weight": alphas,
        "models": results,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                        "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count()},
        **extras,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    (out / "RESUME_VALUES.md").write_text(render_markdown(result))
    return result


def render_markdown(res: dict) -> str:
    k = res["config"]["eval"]["k"]
    ds = res["dataset"]
    lines = ["# Measured values for the Movie Recommendation Engine bullets", ""]
    if res["synthetic"]:
        lines += ["> **SYNTHETIC DATA - these numbers are a pipeline smoke test and MUST NOT be quoted anywhere.**", ""]
    lines += [
        f"Dataset: `{ds['dataset']}` - {ds['raw_ratings']:,} raw ratings from {ds['raw_users']:,} users on {ds['raw_movies']:,} movies; "
        f"after filtering (>= {ds['min_user_ratings']} ratings per user, >= {ds['min_item_ratings']} per movie): "
        f"**{ds['ratings']:,} ratings, {ds['users']:,} users, {ds['movies']:,} movies** (density {ds['density']:.3%}).",
        f"Split: per-user hold-out, {res['split']['train_ratings']:,} train / {res['split']['test_ratings']:,} test ratings; "
        f"relevant = held-out rating >= {res['config']['eval']['relevance_threshold']}; "
        f"{res['split']['users_with_relevant']:,} users have >= 1 relevant item.",
        f"Polars preprocessing time: **{ds['preprocess_seconds']} s** (read, de-duplicate, filter, index).",
        "", f"| Model | RMSE | Precision@{k} | Recall@{k} | NDCG@{k} | HitRate@{k} | Coverage | Fit (s) | Latency p50 / p95 (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in res["models"].items():
        lines.append(
            f"| {name} | {m['rmse']} | {m[f'precision@{k}']} | {m[f'recall@{k}']} | {m[f'ndcg@{k}']} | {m[f'hit_rate@{k}']} | "
            f"{m['coverage']} | {m['fit_seconds']} | {m['latency_ms']['p50_ms']} / {m['latency_ms']['p95_ms']} |"
        )
    lines += [
        "", f"Global-mean baseline RMSE: {res['baseline_global_mean_rmse']}. Popularity-blend weights tuned on a validation slice of the "
        f"training data: " + ", ".join(f"{n}: {v['alpha']}" for n, v in res["tuned_popularity_weight"].items()) + ".",
        "", "## How to fill the resume blanks",
        "- *ratings / users*: use the filtered counts above and say which dataset (e.g. MovieLens 100K).",
        f"- *Precision@{k}* and *RMSE*: quote them for the SAME model and name it (e.g. 'cosine item-kNN'). "
        "Check the popularity row: a recommender that does not beat it on Precision is not adding value.",
        "- *inference ms per request*: latency p50 of the model you quote (one user's top-k list, batch size 1, "
        f"{res['environment']['torch_threads']} torch threads, CPU).",
        "- *Polars seconds*: the preprocessing time above (state the dataset size).", "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/ml-latest-small")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--latency-requests", type=int, default=300)
    ap.add_argument("--skip-mf", action="store_true", help="skip matrix factorization (faster)")
    args = ap.parse_args()
    run_evaluation(args.data_dir, args.out, EvalConfig(seed=args.seed), latency_requests=args.latency_requests, skip_mf=args.skip_mf)
    print((Path(args.out) / "RESUME_VALUES.md").read_text())


if __name__ == "__main__":
    main()
