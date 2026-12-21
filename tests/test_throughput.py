"""Equivalence and isolation checks for batched CPU inference."""

import numpy as np
import torch
import pytest

from vibmask import PointwiseCPU, fit_table
from vibmask.optimized import hard_budget
from vibmask.tables.tabular import TEXT


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_stable_projection(k):
    rng = np.random.default_rng(220)
    n, d = 15, 533
    mus = torch.tensor(rng.integers(2, 10, (k, n, d)), dtype=torch.float32) * 0.125
    valid = torch.tensor(rng.random((n, d)) < 0.78)
    for cap in (0, 14, d + 2, torch.arange(n) * 55):
        score = mus.median(0).values
        allowed = valid & (score >= 0.5)
        order = score.masked_fill(~allowed, -torch.inf).argsort(
            dim=1, descending=True, stable=True
        )
        rank = order.argsort(1)
        caps = cap if isinstance(cap, int) else cap[:, None]
        expected = (rank < caps) & allowed
        result = hard_budget(mus, cap, valid, stable_ties=True)
        torch.testing.assert_close(result, expected.float())


@pytest.mark.parametrize(
    "name", ["colon", "tox", "lung", "cnae", "relathe", "mfeat", "prostate", "pcmac"]
)
def test_compiled_batch(name):
    torch.set_num_threads(1)
    rng = np.random.default_rng(32)
    x = rng.normal(size=(88, 384 if name != "mfeat" else 76)).astype("f")
    if name == "tox":
        x = np.exp(x)
    if name in TEXT:
        x = rng.binomial(3, 0.05, size=x.shape).astype("f")
    x[-1] = 0
    y = np.arange(len(x)) % (3 if name in {"mfeat", "cnae"} else 2)
    table, _ = fit_table(
        x[:60], y[:60], x[60:70], y[60:70], name, seed=18, variant="v9"
    )
    engine = PointwiseCPU(table)
    for caps in (None, np.arange(18) * 3):
        p, h = table.predict_with_masks(x[70:], row_caps=caps, chunk=7)
        q, m = engine.predict_with_masks(x[70:], row_caps=caps, chunk=7)
        np.testing.assert_array_equal(h, m)
        np.testing.assert_allclose(p, q, rtol=0, atol=1e-6)
        for idx, row in enumerate(x[70:]):
            cap = int(caps[idx]) if caps is not None else None
            a, b = engine.predict_one(row, row_cap=cap)
            np.testing.assert_array_equal(b, m[idx])
            np.testing.assert_allclose(a, q[idx], atol=3e-5, rtol=0)
    for bad in ([True] * 18, np.full(18, -1), np.ones(2)):
        with pytest.raises(ValueError):
            engine.predict_with_masks(x[70:], row_caps=bad)
