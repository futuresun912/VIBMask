"""Word-model refits preserve the hard budget and use only observed terms."""

import numpy as np
import pytest

from vibmask import PointwiseCPU, fit_table


@pytest.mark.parametrize("name", ["pcmac", "relathe", "cnae"])
def test_text_refit(name, tmp_path):
    rng = np.random.default_rng(355)
    x = rng.poisson(0.24, (80, 150)).astype("f")
    y = np.arange(len(x)) % (3 if name == "cnae" else 2)
    # Only the second training partition has observed the penultimate term.
    x[:, -2:] = 0
    x[70:, -2] = 1
    model, info = fit_table(
        x[:70], y[:70], x[70:], y[70:], name, seed=14, variant="v10"
    )
    assert info["refit"] and info["best"] == 16
    path = tmp_path / "words.pt"
    model.save(path)
    test = np.zeros((4, x.shape[1]), dtype="f")
    test[1, -2:] = 1
    test[2:, :-2] = 1
    test[3, :-2:2] = 12
    p, h = model.predict_with_masks(test)
    assert h[1, -2] and not h[:, -1].any()
    assert not h[test == 0].any()
    assert np.all(h.sum(1) <= model.cfg.budget)
    assert not np.array_equal(h[2], h[3])
    q, m = PointwiseCPU.load(path).predict_with_masks(test)
    np.testing.assert_array_equal(h, m)
    np.testing.assert_allclose(p, q, atol=1e-6)


def test_text_requires_observations():
    x = np.zeros((24, 80), dtype="f")
    y = np.arange(len(x)) % 2
    with pytest.raises(ValueError, match="at least one term"):
        fit_table(x[:20], y[:20], x[20:], y[20:], "pcmac", variant="v10")
