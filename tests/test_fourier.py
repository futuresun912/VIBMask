import numpy as np
import torch

from vibmask.optimized import predict
from vibmask.tables.fourier import fit_fourier, neighbor_rank


def test_neighborhood_rank_small_classes():
    x = np.arange(15).reshape(5, 3)
    rank = neighbor_rank(x, np.array([0, 0, 1, 1, 2]))
    assert np.all(np.isfinite(rank))
    np.testing.assert_allclose(neighbor_rank(x, np.arange(5)), 0.5)


def test_fourier_hard_prediction_and_locality():
    rng = np.random.default_rng(505)
    raw = rng.normal(size=(90, 76)).astype("f")
    y = np.arange(90) % 3
    for k in range(1, 6):
        model, cfg, transform, pool, _ = fit_fourier(
            raw[:60], y[:60], raw[60:78], y[60:78], "mfeat", 114, selectors=k
        )
        assert model.num_selectors == k
        np.testing.assert_array_equal(pool, np.arange(76))
        x = transform(raw[78:])
        p, m = predict(model, x, cfg)
        np.testing.assert_equal(m.sum(1), 22)
        with torch.no_grad():
            v = torch.as_tensor(x)
            before = model.selector_logits(v)
            after = model.selector_logits(v * torch.as_tensor(m))
            np.testing.assert_array_equal(before[:, m > 0], after[:, m > 0])
            expected = model.classify(v * torch.as_tensor(m)).softmax(1)
        np.testing.assert_allclose(p, expected, atol=1e-6)
