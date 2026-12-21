"""Numerical and protocol checks for the V8 exchange objective."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
from vibmask import NumericReader, PointwiseCPU, SparseTable, fit_table
from vibmask.tables.exchange import BoundaryLoss, calibrated, crossfit, gain_slope
from vibmask.tables.highdim import dual
from vibmask.tables.numeric import prior_views


def example():
    x = np.random.default_rng(728).standard_normal((48, 96))
    return x, np.arange(len(x)) % 3


def test_exchange_gradient_uses_out_of_fold_weights():
    z, y = example()
    gains = crossfit(z, y, 73)
    for tr, t in StratifiedKFold(3, shuffle=True, random_state=73).split(z, y):
        w, b = dual(z[tr], y[tr], 0.12)
        logits = z[t] @ w + b
        derivative = z[t, 4, None] * w[4] - z[t, 7, None] * w[7]

        def loss(values, t=t):
            return logsumexp(values, axis=1) - values[np.arange(len(t)), y[t]]

        eps = 1e-5
        observed = (
            loss(logits - eps * derivative) - loss(logits + eps * derivative)
        ) / (2 * eps)
        np.testing.assert_allclose(gains[t, 4] - gains[t, 7], observed, atol=1e-9)
        assert np.all(loss(logits) - loss(logits + derivative) <= observed + 1e-9)


def test_common_center_and_ablation():
    x, y = example()
    z, _, plan, denom, _, ranks = prior_views(x, y, "colon")
    args = (z, y, 89, replace(plan, saturation=1), denom, ranks, ("oof", 0.45))
    o, a, h, _ = calibrated(*args, 3)
    single, linear, _, _ = calibrated(*args, 1)
    off, flat, _, _ = calibrated(*args, 3, uniform=True)
    np.testing.assert_allclose(linear[0], a.mean(0))
    np.testing.assert_allclose(single[0], o.mean(0))
    np.testing.assert_allclose(o + a * h.mean(0), off + flat * h.mean(0))
    np.testing.assert_allclose(a.mean(1), flat.mean(1))
    assert (a >= 0).all() and np.ptp(a[0]) > 0
    np.testing.assert_array_equal(gain_slope(-h, h), np.zeros(h.shape[1]))


def test_peer_disagreement_and_null_teacher():
    scores = np.array([[1.0, 0.0]])
    gains = np.array([[0.0, 1.0]])
    loss = BoundaryLoss(scores, gains, 1)
    votes = torch.tensor([[[0.6, 0.5]], [[0.6, 0.5]], [[0.5, 0.6]]], requires_grad=True)
    loss(votes, torch.tensor([0])).backward()
    assert (votes.grad[:, :, 0] > 0).all() and (votes.grad[:, :, 1] < 0).all()
    assert votes.grad[0, 0, 0] > votes.grad[2, 0, 0]
    null = BoundaryLoss(scores, gains * 0, 1)
    assert null(votes, torch.tensor([0])).item() == 0.0


@pytest.mark.parametrize("arm", ["paired", "slope", "uniform"])
def test_sparse_export_and_access(arm, tmp_path):
    x, y = example()
    table, log = fit_table(
        x[:36], y[:36], x[36:42], y[36:42], "colon", seed=12, exchange=arm
    )
    assert log["profile"] == "v8"
    assert ("swap_loss" in log["history"][0]) == (arm == "paired")
    assert np.all(table.model.local.detach().numpy() >= 0)
    table.save(tmp_path / "swap.pt")
    model = SparseTable.load(tmp_path / "swap.pt")
    fast = PointwiseCPU(model)
    reader = NumericReader(model, block=4)
    p, h = table.predict_with_masks(x[42:])
    assert np.all(h.sum(1) == table.cfg.budget)
    for row, mask, prob in zip(x[42:], h, p, strict=True):
        q, m = fast.predict_one(row)
        r, u, cols = reader.predict_one(lambda indices, row=row: row[indices])
        np.testing.assert_array_equal(m, mask)
        np.testing.assert_array_equal(u, mask)
        np.testing.assert_allclose(r, prob, atol=1e-6)
        np.testing.assert_allclose(q, prob, atol=1e-6)
        assert len(set(cols)) == len(cols) and mask[cols].sum() == mask.sum()


def test_invalid_arm():
    x, y = example()
    for options in [
        dict(variant="v7", exchange="paired"),
        dict(variant="bad"),
        dict(exchange="unknown"),
    ]:
        with pytest.raises(ValueError):
            fit_table(x[:36], y[:36], x[36:42], y[36:42], "colon", **options)


def test_unsigned_frequency_sort(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from controls import fixed

    counts = np.array([0, 13, 13, 0, 20], dtype=np.uint64)
    np.testing.assert_array_equal(fixed(counts, 2), np.array([0, 1, 0, 0, 1]))


def test_probe_and_training_partition(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import position_score
    from train import split

    y = np.arange(62) % 2
    for protocol in ("cv", "appendix"):
        _, a, b, t = split("colon", y, 501, 0, protocol)
        tr = np.r_[a, b]
        np.testing.assert_array_equal(np.sort(np.r_[tr, t]), np.arange(len(y)))
        # Equal budgets and perfect position-only leakage.
        mask = np.eye(2, dtype="f")[y]
        assert position_score(mask[tr], y[tr], mask[t], y[t]) == 100
        mask[:] = [1, 0]
        assert position_score(mask[tr], y[tr], mask[t], y[t]) == 50
