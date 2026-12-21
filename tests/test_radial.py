"""Small-sample regularization must use training statistics and the selected values."""

import numpy as np
import torch

from vibmask.optimized import predict
from vibmask.tables.fourier import (
    BANDWIDTH,
    METRIC_WEIGHT,
    PENALTY,
    fit_fourier,
    neighbor_rank,
    radial_settings,
)
from vibmask.tables.radial import RadialHead


def test_shrinkage_decreases_with_class_size():
    ratio = np.ones(76)
    rank = np.linspace(0.0, 1.0, len(ratio))
    y = np.arange(80) % 4
    small, reg, weight = radial_settings(ratio, rank, y, shrink=True)
    large, large_reg, large_weight = radial_settings(
        ratio, rank, np.tile(y, 20), shrink=True
    )
    base, baseline_reg, baseline_weight = radial_settings(ratio, rank, y)
    assert PENALTY == baseline_reg < large_reg < reg
    assert 0 < weight < large_weight < baseline_weight == METRIC_WEIGHT
    assert np.all((base <= large) & (large <= small) & (small <= 1))


def test_shrunk_refit_uses_only_selected_values():
    x = np.random.default_rng(47).normal(size=(105, 76)).astype("f")
    y = np.arange(96) % 4
    model, cfg, transform, pool, log = fit_fourier(
        x[:72], y[:72], x[72:96], y[72:], "mfeat", 19, lite=True, shrink=True
    )
    np.testing.assert_array_equal(pool, np.arange(76))
    z = transform(x[:96])
    _, m = predict(model, z, cfg)
    sd = x[:96].std(0, dtype=float)
    gain, penalty, weight = radial_settings(
        sd / sd.mean(), neighbor_rank(z, y), y, shrink=True
    )
    assert log["history"][0]["metric_weight"] == weight
    ref = RadialHead(76, len(y), 4)
    ref.initialize(z * m, y, gain, BANDWIDTH, penalty)
    u = transform(x[96:])
    p, h = predict(model, u, cfg)
    assert np.all(h.sum(1) == 22)
    with torch.inference_mode():
        expected = ref(torch.from_numpy(u * h)).softmax(1).numpy()
    np.testing.assert_allclose(p, expected, atol=1e-6)
