"""Check additive gain targets, monotonicity, and isolation after training."""

import numpy as np
import torch

from vibmask.optimized import predict
from vibmask.tables.fourier import neighbor_rank
from vibmask.tables.fourier_gain import _slope, fit_fourier_gain


def test_neighbor_margin_decomposition():
    x = np.array(
        [[2.0, 1.0, 1.0], [-1.0, 2.0, 1.0], [1.0, -3.0, 1.0], [0.0, -1.0, 1.0]]
    )
    y = np.array([0, 0, 1, 1])
    ranking, (u, query, both) = neighbor_rank(x, y, with_gains=True)
    np.testing.assert_array_equal(ranking, neighbor_rank(x, y))
    np.testing.assert_array_equal(u, x)
    a = x[0]
    same = x[1]
    other = x[3]
    margin = (a - other) ** 2 - (a - same) ** 2
    np.testing.assert_allclose(margin, both[0])
    np.testing.assert_allclose(margin - (other**2 - same**2), 2 * query[0])
    response = _slope(abs(u), query)
    assert response[-1] == 0
    assert (np.isfinite(response) & (response >= 0)).all()


def test_gain_model_is_coordinatewise():
    rng = np.random.default_rng(141)
    x = rng.normal(size=(80, 76)).astype("f")
    y = np.arange(80) % 3
    for k in (1, 3):
        model, cfg, transform, pool, log = fit_fourier_gain(
            x[:55], y[:55], x[55:69], y[55:69], "mfeat", 124, selectors=k
        )
        assert log["history"][0]["warm_start"] == "neighbor_margin"
        assert model.num_selectors == k and (model.local >= 0).all()
        np.testing.assert_array_equal(pool, np.arange(76))
        test = transform(x[69:])
        prob, m = predict(model, test, cfg)
        np.testing.assert_equal(m.sum(1), 22)
        z = torch.from_numpy(test)
        h = torch.from_numpy(m)
        with torch.no_grad():
            np.testing.assert_array_equal(
                model.selector_logits(z)[:, h > 0],
                model.selector_logits(z * h)[:, h > 0],
            )
            np.testing.assert_allclose(
                model.classify(z * h).softmax(1), prob, atol=1e-6
            )
