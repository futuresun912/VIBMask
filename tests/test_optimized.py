import numpy as np
import pytest
import torch

from vibmask.loss import compute_feature_weights
from vibmask.lowdim.refit import smooth_head
from vibmask.lowdim.synthetic import fit_lowdim
from vibmask.optimized import (
    LocalVIB,
    Settings,
    entropy_mi,
    hard_budget,
    predict,
    probability,
)
from vibmask.tables.tabular import folds, seed_head


def test_vectorized_mi():
    r = np.random.default_rng(5)
    x = r.normal(size=(120, 21)).astype("f")
    x[:, 1] = 7
    x[:, 2] = np.arange(len(x)) % 2
    y = r.integers(0, 3, len(x))
    h, mi = entropy_mi(x, y)
    np.testing.assert_allclose(
        0.8 * h - 0.2 * mi,
        compute_feature_weights(x, y, beta=0.8, gamma=0.2),
        atol=1e-12,
    )


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5])
def test_vote_and_budget(K):
    mu = torch.randn(K, 20, 11)
    mu[:, :, 0] = 0.5
    vote = (mu >= 0.5).sum(0) > K / 2
    assert torch.equal(hard_budget(mu, 11).bool(), vote)
    small = hard_budget(mu, 2).bool()
    assert (small.sum(1) <= 2).all() and not (small & ~vote).any()
    ok = torch.rand(20, 11) > 0.25
    cap = torch.arange(20) % 13
    m = hard_budget(mu, cap, ok).bool()
    assert (m.sum(1) <= cap).all() and not (m & ~(vote & ok)).any()
    assert torch.equal(m.sum(1), torch.minimum(cap, (vote & ok).sum(1)))


def test_hc_probability():
    mu = torch.tensor([0.0, 3.0, -1.0])
    p = probability(mu, "hard_concrete", 0.3, 0.5)
    torch.testing.assert_close(p, torch.sigmoid(mu + 0.5 * np.log(11)))
    with pytest.raises(ValueError):
        hard_budget(torch.randn(3, 7, 12), -1)


def test_seeded_linear_head_and_masked_input():
    r = np.random.default_rng(4)
    w, b, x = [r.normal(size=s).astype("f") for s in [(3, 9), (3,), (120, 9)]]
    net = LocalVIB(9, 3)
    seed_head(net, w, b, 1.75)
    cfg = Settings(budget=3)
    p, m = predict(net, x, cfg)
    expected = torch.tensor(1.75 * ((x * m) @ w.T + b)).softmax(1)
    np.testing.assert_allclose(p, expected.numpy(), atol=1e-6)
    assert (m.sum(1) <= 3).all()
    with pytest.raises(ValueError):
        net.predict(torch.from_numpy(x))
    with pytest.raises(ValueError):
        net(torch.from_numpy(x))


@pytest.mark.parametrize("kind", [0, 1])
def test_tied_relu_head(kind):
    r = np.random.default_rng(2)
    z = r.normal(size=(300, 4)).astype("f")
    z[:, 3] = 0.0
    y = (z[:, 0] * z[:, 1] > 0).astype("i8")
    model = smooth_head(z, y, [(0, 1)], kind, 1.0)
    assert (model(torch.from_numpy(z)).argmax(1).numpy() == y).mean() > 0.90


def test_folds():
    y = np.tile(np.arange(5), 60)
    parts = list(folds(y, 0))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([f[3] for f in parts])), np.arange(len(y))
    )
    for _, fit, val, test in parts:
        np.testing.assert_array_equal(np.sort(np.r_[fit, val, test]), np.arange(len(y)))


def test_end_to_end_local_selection():
    r = np.random.default_rng(90)
    x = r.normal(size=(400, 6)).astype("f")
    y = (x[:, 1] * x[:, 2] > 0).astype("i8")
    model, cfg, log, train, val = fit_lowdim(x, y, seed=8, steps=4, budget=2)
    p, m = model.predict(x, cfg=cfg)
    assert p.shape == (400, 2) and m.sum(1).max() <= 2 and len(train) + len(val) == 400
    assert log["best"] in {h["step"] for h in log["history"]}


def test_row_guards():
    net = LocalVIB(12, 2)
    cfg = Settings(budget=5)
    x = np.random.default_rng(81).normal(size=(20, 12)).astype("f")
    caps = np.arange(20) % 7
    _, before = predict(net, x, cfg, chunk=4)
    _, after = predict(net, x, cfg, chunk=4, row_caps=caps)
    assert (after <= before).all()
    np.testing.assert_array_equal(after.sum(1), np.minimum(caps, before.sum(1)))
    with pytest.raises(ValueError):
        predict(net, x, cfg, row_caps=np.array([1, 2]))
