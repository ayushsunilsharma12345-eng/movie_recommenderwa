from __future__ import annotations

import torch


def rmse(pred: torch.Tensor, true: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred - true) ** 2)))


def ranking_metrics(scores: torch.Tensor, train_mask: torch.Tensor, test_relevant: torch.Tensor, k: int = 10) -> dict:
    """Top-k ranking quality averaged over users that have at least one relevant held-out item.

    scores        [U, I] ranking scores (higher = recommended first)
    train_mask    [U, I] bool, items the user already rated in training (never recommended)
    test_relevant [U, I] bool, held-out items the user liked (rating >= threshold)

    Precision@k = hits / k;  Recall@k = hits / #relevant;  NDCG@k with binary gains;  HitRate@k = any hit;
    Coverage = share of the catalogue that appears in at least one user's top-k list (over all users).
    """
    n_users, n_items = scores.shape
    k_eff = min(k, n_items)
    masked = scores.masked_fill(train_mask, float("-inf"))
    top = masked.topk(k_eff, dim=1).indices                                   # [U, k]
    hits = test_relevant.to(torch.float32).gather(1, top)                     # [U, k]  (float: gather on bool is not guaranteed on all builds)
    n_rel = test_relevant.sum(dim=1).to(torch.float32)
    evaluable = n_rel > 0

    coverage = float(torch.unique(top).numel() / n_items)
    if int(evaluable.sum()) == 0:
        return {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0, "coverage": coverage, "users_evaluated": 0, "k": k_eff}

    discounts = 1.0 / torch.log2(torch.arange(2, k_eff + 2, dtype=torch.float32))
    dcg = (hits * discounts).sum(dim=1)
    ideal_len = n_rel.clamp(max=k_eff).clamp(min=1).long()
    idcg = torch.cumsum(discounts, dim=0)[ideal_len - 1]

    hit_counts = hits.sum(dim=1)
    precision = hit_counts / k_eff
    recall = hit_counts / n_rel.clamp(min=1)
    ndcg = dcg / idcg
    hit_rate = (hit_counts > 0).to(torch.float32)

    def avg(x: torch.Tensor) -> float:
        return float(x[evaluable].mean())

    return {
        "precision": avg(precision), "recall": avg(recall), "ndcg": avg(ndcg), "hit_rate": avg(hit_rate),
        "coverage": coverage, "users_evaluated": int(evaluable.sum()), "k": k_eff,
    }
