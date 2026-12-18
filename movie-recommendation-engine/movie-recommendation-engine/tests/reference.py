"""Independent NumPy implementations of the algorithms, used to cross-check the PyTorch code in the tests."""
from __future__ import annotations

import numpy as np


def damped_item_means(R: np.ndarray, damping: float) -> tuple[np.ndarray, float]:
    mask = R > 0
    gm = R.sum() / max(mask.sum(), 1)
    counts = mask.sum(axis=0)
    sums = R.sum(axis=0)
    denom = counts + damping
    means = np.where(denom > 0, (sums + damping * gm) / np.where(denom > 0, denom, 1), gm)
    return means, float(gm)


def knn_predict_reference(R_train: np.ndarray, R_query: np.ndarray, k: int, shrink: float, damping: float, rmin=0.5, rmax=5.0):
    """Item-based cosine CF on item-mean-centred ratings with co-rating shrinkage and positive neighbours only."""
    mask = (R_train > 0).astype(float)
    means, gm = damped_item_means(R_train, damping)
    centered = (R_train - means) * mask
    norms = np.maximum(np.linalg.norm(centered, axis=0), 1e-8)
    unit = centered / norms
    sim = unit.T @ unit
    co = mask.T @ mask
    sim = sim * co / np.maximum(co + shrink, 1e-12)
    np.fill_diagonal(sim, 0.0)
    sim = np.clip(sim, 0.0, None)

    n_items = R_train.shape[1]
    qmask = (R_query > 0).astype(float)
    qc = (R_query - means) * qmask
    pred = np.zeros_like(R_query, dtype=float)
    for i in range(n_items):
        nbrs = np.argsort(-sim[i], kind="stable")[:k]
        w = sim[i, nbrs]
        num = (qc[:, nbrs] * w).sum(axis=1)
        den = (qmask[:, nbrs] * w).sum(axis=1)
        pred[:, i] = means[i] + np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0)
    return np.clip(pred, rmin, rmax), sim, means


def ranking_metrics_reference(scores: np.ndarray, train_mask: np.ndarray, test_rel: np.ndarray, k: int):
    """Mean Precision@k, Recall@k, NDCG@k, HitRate@k over users with >= 1 relevant held-out item; plus coverage."""
    s = np.where(train_mask, -np.inf, scores)
    prec, rec, ndcg, hit = [], [], [], []
    seen_items = set()
    for u in range(s.shape[0]):
        top = np.argsort(-s[u], kind="stable")[:k]
        seen_items.update(top.tolist())
        n_rel = int(test_rel[u].sum())
        if n_rel == 0:
            continue
        hits = test_rel[u, top].astype(float)
        disc = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = float((hits * disc).sum())
        idcg = float(disc[: min(n_rel, k)].sum())
        prec.append(hits.sum() / k)
        rec.append(hits.sum() / n_rel)
        ndcg.append(dcg / idcg)
        hit.append(float(hits.sum() > 0))
    return {
        "precision": float(np.mean(prec)), "recall": float(np.mean(rec)), "ndcg": float(np.mean(ndcg)),
        "hit_rate": float(np.mean(hit)), "coverage": len(seen_items) / scores.shape[1], "users_evaluated": len(prec),
    }
