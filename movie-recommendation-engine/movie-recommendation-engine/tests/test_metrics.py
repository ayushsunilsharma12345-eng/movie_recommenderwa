import numpy as np
import pytest

torch = pytest.importorskip("torch")

from movierec.metrics import ranking_metrics, rmse
from reference import ranking_metrics_reference


def test_rmse_known_value():
    assert rmse(torch.tensor([3.0, 4.0]), torch.tensor([5.0, 4.0])) == pytest.approx(2 ** 0.5)


def test_ranking_metrics_match_hand_computed_example():
    scores = torch.tensor([[0.9, 0.8, 0.7, 0.1, 0.0], [0.1, 0.2, 0.9, 0.8, 0.7]])
    train = torch.zeros_like(scores, dtype=torch.bool)
    train[0, 0] = True
    rel = torch.zeros_like(scores, dtype=torch.bool)
    rel[0, [1, 4]] = True
    rel[1, 2] = True
    m = ranking_metrics(scores, train, rel, k=2)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx((0.5 + 1.0) / 2)
    assert m["hit_rate"] == pytest.approx(1.0)
    assert m["ndcg"] == pytest.approx((1 / (1 + 1 / np.log2(3)) + 1) / 2)
    assert m["coverage"] == pytest.approx(3 / 5)
    assert m["users_evaluated"] == 2


def test_ranking_metrics_match_numpy_reference_on_random_data():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(40, 60))
    train = rng.random((40, 60)) < 0.2
    rel = (rng.random((40, 60)) < 0.08) & ~train
    ref = ranking_metrics_reference(scores, train, rel, 10)
    got = ranking_metrics(torch.as_tensor(scores), torch.as_tensor(train), torch.as_tensor(rel), 10)
    for key in ("precision", "recall", "ndcg", "hit_rate", "coverage"):
        assert got[key] == pytest.approx(ref[key], rel=1e-5, abs=1e-6)
    assert got["users_evaluated"] == ref["users_evaluated"]


def test_users_without_relevant_items_are_ignored():
    scores = torch.rand(3, 8)
    train = torch.zeros(3, 8, dtype=torch.bool)
    rel = torch.zeros(3, 8, dtype=torch.bool)
    assert ranking_metrics(scores, train, rel, 3)["users_evaluated"] == 0
