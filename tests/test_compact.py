"""Hard support, class counts and export with complementary word priorities."""

import numpy as np
import pytest
import torch

from vibmask import PointwiseCPU, SparseTable
from vibmask.tables.compact import fit_compact
from vibmask.tables.deploy import from_fit


@pytest.mark.parametrize("k", [1, 3])
def test_compact_word_gate(tmp_path, k):
    rng = np.random.default_rng(108)
    raw = rng.poisson(0.19, size=(96, 80)).astype("f")
    y = np.arange(96) % 3
    raw[:80, -1] = 0
    raw[-2, :] = 0
    raw[-1, :] = 1
    net, cfg, _, pool, log = fit_compact(
        raw[:72], y[:72], raw[72:80], y[72:80], "cnae", 9, selectors=k
    )
    with torch.no_grad():
        net.local.clamp_(min=0)
    table = from_fit(raw[:80], "cnae", net, cfg, pool, log["history"], 3)
    z = raw[80:]
    p, h = table.predict_with_masks(z)
    assert not h[z == 0].any() and not h[:, -1].any()
    assert p.shape == (len(z), 3) and len(net.selectors) == k
    assert (h.sum(1) <= cfg.budget).all() and h[-1].sum() == cfg.budget
    assert not h[-2].any()
    file = tmp_path / "compact.pt"
    table.save(file)
    fast = PointwiseCPU(SparseTable.load(file))
    for row, q, expected in zip(z, p, h):
        single, mask = fast.predict_one(row)
        np.testing.assert_allclose(single, q, atol=1e-6)
        np.testing.assert_array_equal(mask, expected)
