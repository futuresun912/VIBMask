"""Adaptive gates learn only from the supplied training partitions."""

import numpy as np
import pytest
import torch

from vibmask import NumericReader, PointwiseCPU, SparseTable, fit_table
from vibmask.tables.adaptive import _evaluate, _support, adapt
from vibmask.tables.exchange import BoundaryLoss


def test_ties_at_cutoff():
    rng = np.random.default_rng(71)
    scores = rng.integers(0, 4, (17, 240))
    ranks = np.argsort(-scores, kind="stable", axis=1).argsort(axis=1)
    for k in (1, 22, 124, 240):
        np.testing.assert_array_equal(_support(scores, k), ranks < k)


def test_independent_inner_rows():
    rng = np.random.default_rng(927)
    data = rng.standard_normal((40, 200))
    y = np.arange(40) % 2
    train, hold = np.arange(30), np.arange(30, 40)
    old = _evaluate(data, y, train, hold, "colon", 9, 3)
    y[-1] = 1 - y[-1]
    data[-1] *= -100
    new = _evaluate(data, y, train, hold, "colon", 9, 3)
    np.testing.assert_array_equal(old[:-1], new[:-1])
    assert not np.allclose(old[-1], new[-1])


def test_insufficient_class_support():
    weight, scale, losses = adapt(
        np.ones((5, 100)), np.array([1, 0, 0, 0, 0]), "colon", 3, 3
    )
    assert weight == 0.5 and losses is None
    np.testing.assert_array_equal(scale, np.ones(5))


def test_row_regret_changes_gradient():
    scores = np.tile([1.0, 0.0], (2, 1))
    objective = BoundaryLoss(scores, -scores, 1, emphasis=np.array([1.0, 1.8]))
    votes = torch.tensor(scores[None], requires_grad=True)
    objective(votes, torch.tensor([0, 1])).backward()
    torch.testing.assert_close(votes.grad[:, 0] * 1.8, votes.grad[:, 1])


@pytest.mark.parametrize("selectors", [1, 2, 3, 5])
def test_v10_roundtrip_and_budget(tmp_path, selectors):
    x = np.random.default_rng(142).normal(size=(48, 192))
    y = np.arange(48) % 2
    table, log = fit_table(
        x[:32],
        y[:32],
        x[32:40],
        y[32:40],
        "colon",
        seed=12,
        variant="v10",
        selectors=selectors,
    )
    info = log["history"][0]
    assert 0 <= info["paired_weight"] <= 1
    assert len(info["inner_nll"]) == 3
    assert info["swap_loss"] >= 0
    np.testing.assert_array_equal(table.pool, np.arange(x.shape[1]))
    path = tmp_path / "adaptive.pt"
    table.save(path)
    loaded = SparseTable.load(path)
    p, h = table.predict_with_masks(x[40:])
    q, m = PointwiseCPU(loaded).predict_with_masks(x[40:])
    assert (h.sum(1) == 64).all()
    np.testing.assert_array_equal(h, m)
    np.testing.assert_allclose(p, q, atol=1e-6)
    reader = NumericReader(loaded, block=12)
    for i, row in enumerate(x[40:]):
        prob, chosen, accessed = reader.predict_one(row.__getitem__)
        np.testing.assert_array_equal(h[i], chosen)
        np.testing.assert_allclose(p[i], prob, atol=1e-6)
        assert len(accessed) == len(np.unique(accessed)) >= 64
