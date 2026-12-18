import numpy as np
import pytest

torch = pytest.importorskip("torch")

from movierec.config import KNNConfig, MFConfig
from movierec.models import BiasedMF, HybridRanker, ItemKNN, ItemMean, Popularity, blend, fit_mf, popularity_prior
from reference import knn_predict_reference

R_TINY = np.array([[5, 5, 1], [4, 4, 2], [1, 1, 5], [5, 0, 1]], dtype=np.float32)


def _knn(R, k, shrink, damping, block=1024):
    return ItemKNN(KNNConfig(k_neighbors=k, shrinkage=shrink, mean_damping=damping, block_size=block)).fit(torch.as_tensor(R))


def test_knn_matches_hand_checked_example():
    m = _knn(R_TINY, 2, 0.0, 0.0)
    pred = m.predict_all(torch.as_tensor(R_TINY))
    assert pred[3, 1].item() == pytest.approx(4.5833, abs=1e-3)   # derived by hand in test_reference_sanity
    assert m.item_mean[1].item() == pytest.approx(10 / 3, abs=1e-5)


def test_knn_matches_numpy_reference_on_random_sparse_matrix():
    rng = np.random.default_rng(3)
    R = np.where(rng.random((30, 20)) < 0.4, rng.integers(1, 11, (30, 20)) / 2.0, 0.0).astype(np.float32)
    ref, _, _ = knn_predict_reference(R.astype(float), R.astype(float), k=5, shrink=2.0, damping=1.0)
    got = _knn(R, 5, 2.0, 1.0).predict_all(torch.as_tensor(R))
    assert np.allclose(got.numpy(), ref, atol=1e-4)


def test_knn_block_size_does_not_change_predictions():
    rng = np.random.default_rng(4)
    R = np.where(rng.random((25, 17)) < 0.5, rng.integers(1, 11, (25, 17)) / 2.0, 0.0).astype(np.float32)
    a = _knn(R, 4, 3.0, 2.0, block=1024).predict_all(torch.as_tensor(R))
    b = _knn(R, 4, 3.0, 2.0, block=3).predict_all(torch.as_tensor(R))
    assert torch.allclose(a, b, atol=1e-5)


def test_knn_new_user_row_matches_training_row():
    rng = np.random.default_rng(5)
    R = np.where(rng.random((20, 15)) < 0.5, rng.integers(1, 11, (20, 15)) / 2.0, 0.0).astype(np.float32)
    m = _knn(R, 4, 3.0, 2.0)
    Rt = torch.as_tensor(R)
    assert torch.allclose(m.predict_rows(Rt[7:8]), m.scores_for_users(Rt, torch.tensor([7])), atol=1e-6)


def test_baselines_shapes_and_popularity_ranking():
    Rt = torch.as_tensor(R_TINY)
    mean = ItemMean(damping=0.0).fit(Rt)
    assert mean.predict_all(Rt).shape == (4, 3)
    pop = Popularity(damping=0.0).fit(Rt)
    assert pop.rank_all(Rt)[0].tolist() == [4.0, 3.0, 4.0]          # rating counts per item: 4, 3, 4


def test_hybrid_with_zero_weight_keeps_base_order_and_blend_formula():
    rng = np.random.default_rng(6)
    S = torch.as_tensor(rng.normal(size=(5, 12)))
    counts = torch.as_tensor(rng.integers(1, 50, 12).astype(np.float32))
    pz = popularity_prior(counts)
    assert torch.equal(blend(S, pz, 0.0).argsort(dim=1), S.argsort(dim=1))
    z = (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True, correction=0) + 1e-9)
    assert torch.allclose(blend(S, pz, 0.7), z + 0.7 * pz.unsqueeze(0))


def test_hybrid_wrapper_leaves_rating_predictions_unchanged():
    Rt = torch.as_tensor(R_TINY)
    base = ItemMean(damping=0.0).fit(Rt)
    hyb = HybridRanker(base, (Rt > 0).sum(0).to(torch.float32), 0.5)
    assert torch.equal(hyb.predict_all(Rt), base.predict_all(Rt))
    assert hyb.name == "item_mean+popularity"


def test_mf_learns_low_rank_structure_better_than_global_mean():
    rng = np.random.default_rng(7)
    n_users, n_items, d = 80, 60, 3
    U, V = rng.normal(size=(n_users, d)), rng.normal(size=(n_items, d))
    full = np.clip(3.5 + 0.9 * U @ V.T / np.sqrt(d), 0.5, 5.0)
    obs = rng.random((n_users, n_items)) < 0.35
    users, items = np.nonzero(obs)
    ratings = full[users, items].astype(np.float32)
    test = rng.random(len(ratings)) < 0.2
    torch.manual_seed(0)
    model = BiasedMF(n_users, n_items, dim=8, global_mean=float(ratings[~test].mean()))
    cfg = MFConfig(dim=8, epochs=80, lr=0.02, weight_decay=0.005, batch_size=64, patience=15)
    info = fit_mf(model, users[~test], items[~test], ratings[~test], cfg, seed=0)
    with torch.no_grad():
        pred = model(torch.as_tensor(users[test]), torch.as_tensor(items[test])).clamp(0.5, 5.0).numpy()
    rmse_mf = float(np.sqrt(np.mean((pred - ratings[test]) ** 2)))
    rmse_mean = float(np.sqrt(np.mean((ratings[~test].mean() - ratings[test]) ** 2)))
    assert rmse_mf < 0.85 * rmse_mean
    assert info["history"][-1]["train_rmse"] < info["history"][0]["train_rmse"]


def test_mf_scores_have_the_right_shape_and_range():
    model = BiasedMF(6, 9, dim=4, global_mean=3.5)
    s = model.scores_for_users(torch.zeros(6, 9), torch.tensor([0, 3]))
    assert s.shape == (2, 9)
    assert float(s.min()) >= 0.5 and float(s.max()) <= 5.0
