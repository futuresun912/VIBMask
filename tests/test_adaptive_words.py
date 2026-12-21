"""A count can change a term's priority as well as its selected value."""

import numpy as np
import pytest
import torch

from vibmask import PointwiseCPU, SparseTable
from vibmask.tables.adaptive_words import fit_adaptive_words
from vibmask.tables.deploy import from_fit


@pytest.mark.parametrize("k", [1, 3])
def test_adaptive_words(tmp_path, k):
    raw = np.random.default_rng(191).poisson(0.2, size=(80, 64)).astype("f")
    raw[:, -1] = 0
    y = np.arange(len(raw)) % 3
    net, cfg, _, pool, log = fit_adaptive_words(
        raw[:72], y[:72], raw[72:], y[72:], "cnae", 12, selectors=k
    )
    with torch.no_grad():
        net.local.clamp_(min=0)
        votes = net.selector_logits(torch.ones(1, raw.shape[1]))
        scores = votes.median(0).values[0]
    table = from_fit(raw, "cnae", net, cfg, pool, log["history"], 3)
    # Increase only the count immediately below the unit-frequency cutoff.
    ix = torch.argsort(scores, descending=True, stable=True)[cfg.budget].item()
    z = np.ones((4, raw.shape[1]), dtype="f")
    z[1, ix] = 4
    z[2:] = 0
    z[2, :4] = 1
    p, h = table.predict_with_masks(z)
    assert not h[0, ix] and h[1, ix]
    assert not h[:, -1].any() and not h[z == 0].any()
    np.testing.assert_array_equal(h.sum(1), [7, 7, 3, 0])
    # A selected positive count survives the predictor's preprocessing.
    values = torch.tensor(table.transform(z) * h)
    np.testing.assert_allclose(net.encode(values).numpy(), values.numpy(), atol=1e-6)
    assert values[1, ix] > 1
    checkpoint = tmp_path / "adaptive.pt"
    table.save(checkpoint)
    fast = PointwiseCPU(SparseTable.load(checkpoint))
    for row, proba, mask in zip(z, p, h, strict=True):
        q, m = fast.predict_one(row)
        np.testing.assert_allclose(q, proba, atol=1e-6)
        np.testing.assert_array_equal(m, mask)
