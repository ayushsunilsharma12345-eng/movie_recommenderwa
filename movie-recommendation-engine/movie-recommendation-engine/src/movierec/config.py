from __future__ import annotations

from dataclasses import dataclass

RATING_MIN = 0.5
RATING_MAX = 5.0


@dataclass(frozen=True)
class EvalConfig:
    seed: int = 42
    test_fraction: float = 0.2        # share of each user's ratings held out
    min_train_per_user: int = 3       # every user keeps at least this many training ratings
    min_user_ratings: int = 5         # preprocessing filter
    min_item_ratings: int = 5         # preprocessing filter (drops extremely sparse movies)
    relevance_threshold: float = 4.0  # a held-out rating >= this counts as "relevant" for ranking metrics
    k: int = 10                       # cut-off for Precision@k / Recall@k / NDCG@k


@dataclass(frozen=True)
class KNNConfig:
    k_neighbors: int = 50
    shrinkage: float = 10.0           # sim *= n_common / (n_common + shrinkage): discount similarities backed by few users
    mean_damping: float = 5.0         # item mean = (sum + damping * global_mean) / (count + damping)
    block_size: int = 1024            # items per similarity block (bounds memory)
    user_batch: int = 32              # users per prediction batch


@dataclass(frozen=True)
class MFConfig:
    dim: int = 32
    epochs: int = 40
    lr: float = 0.01
    weight_decay: float = 0.02        # L2 on the embeddings/biases touched by each mini-batch
    batch_size: int = 2048
    patience: int = 4                 # early stopping on validation RMSE
    val_fraction: float = 0.05
