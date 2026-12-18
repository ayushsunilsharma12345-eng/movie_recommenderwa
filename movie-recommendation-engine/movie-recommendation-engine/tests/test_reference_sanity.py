"""Sanity checks of the NumPy oracles themselves (hand-verifiable cases)."""
import numpy as np

from reference import knn_predict_reference, ranking_metrics_reference

R = np.array(
    [[5, 5, 1],
     [4, 4, 2],
     [1, 1, 5],
     [5, 0, 1]], dtype=float,
)


def test_knn_reference_predicts_correlated_item_high():
    pred, sim, means = knn_predict_reference(R, R, k=2, shrink=0.0, damping=0.0)
    # hand-computed: item means = [3.75, 3.333, 2.25]; cosine of centred items 0 and 1 over their 3 common users
    assert abs(sim[0, 1] - 0.8979) < 1e-3
    assert sim[0, 2] == 0.0                       # item 2 is anti-correlated -> clipped to zero
    assert abs(means[1] - 10 / 3) < 1e-9
    # user 3 rated item 0 = 5 (centred +1.25): prediction for item 1 = 3.333 + 1.25 = 4.583
    assert abs(pred[3, 1] - 4.5833) < 1e-3
    assert pred[3, 1] > means[1]


def test_ranking_reference_known_values():
    scores = np.array([[0.9, 0.8, 0.7, 0.1, 0.0],
                       [0.1, 0.2, 0.9, 0.8, 0.7]])
    train = np.zeros_like(scores, dtype=bool)
    train[0, 0] = True                              # user 0 already saw item 0 -> excluded from ranking
    rel = np.zeros_like(scores, dtype=bool)
    rel[0, [1, 4]] = True                           # user 0: relevant items 1 and 4
    rel[1, 2] = True                                # user 1: relevant item 2
    m = ranking_metrics_reference(scores, train, rel, k=2)
    # user 0 top-2 (item 0 masked) = items 1, 2 -> hits [1, 0]; user 1 top-2 = items 2, 3 -> hits [1, 0]
    assert abs(m["precision"] - 0.5) < 1e-9
    assert abs(m["recall"] - (1 / 2 + 1 / 1) / 2) < 1e-9
    assert abs(m["hit_rate"] - 1.0) < 1e-9
    # user 0: dcg = 1, idcg = 1 + 1/log2(3) ; user 1: dcg = idcg = 1
    ndcg0 = 1 / (1 + 1 / np.log2(3))
    assert abs(m["ndcg"] - (ndcg0 + 1) / 2) < 1e-9
    assert abs(m["coverage"] - 3 / 5) < 1e-9        # items {1, 2, 3} recommended
