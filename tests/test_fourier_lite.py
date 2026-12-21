"""Verify that reducing the warm solve preserves a full masked RBF refit."""

import numpy as np
import torch
from vibmask.optimized import predict
from vibmask.tables.fourier import BANDWIDTH, PENALTY, metric
from vibmask.tables.fourier_gain import fit_fourier_gain
from vibmask.tables.radial import RadialHead


def test_rare_class_and_final_refit():
    x = np.random.default_rng(81).normal(size=(100, 76)).astype("f")
    y = np.repeat([0, 1, 2], [42, 46, 2])
    net, cfg, transform, _, log = fit_fourier_gain(
        x[:80], y[:80], x[80:90], y[80:], "mfeat", 29, lite=True
    )
    assert cfg.steps == 12
    assert log["history"][0]["warm_centers"] == 42
    assert not net.predictor.training
    assert net.num_selectors == 3
    z = transform(x[:90])
    _, m = predict(net, z, cfg)
    sd = x[:90].std(0, dtype=float)
    weight = metric(z, y, sd / sd.mean())
    ref = RadialHead(76, len(y), 3)
    ref.initialize(z * m, y, weight, BANDWIDTH, PENALTY)
    torch.testing.assert_close(
        net.predictor.state_dict(), ref.state_dict(), atol=0, rtol=0
    )
    p, h = predict(net, transform(x[90:]), cfg)
    assert np.all(h.sum(axis=1) == 22)
    with torch.inference_mode():
        direct = ref(torch.from_numpy(transform(x[90:]) * h)).softmax(1)
    np.testing.assert_allclose(direct, p, atol=1e-6)
