"""End-to-end checks of local gates, masks, caps and read requests."""

import numpy as np
import pytest
import torch

from vibmask import NumericReader, PointwiseCPU, SparseTable, fit_table
from vibmask.tables.fast import stable_mask
from vibmask.tables.tabular import TEXT


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_order_statistic_ties(k):
    scores = np.array([0.1, 0.7, 0.5, 0.6, 0.6, 0.5, 0.6])
    eligible = np.array([1, 0, 1, 1, 1, 1, 1], dtype=bool)
    selected = stable_mask(scores, k, eligible)
    np.testing.assert_array_equal(
        np.flatnonzero(selected), np.sort([3, 4, 6, 2, 5][:k])
    )


@pytest.mark.parametrize(
    "name", ["mfeat", "tox", "colon", "lung", "prostate", "relathe", "pcmac", "cnae"]
)
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_deployment(name, k, tmp_path):
    rng = np.random.default_rng(511)
    x = rng.normal(size=(75, 80)).astype("f")
    y = np.arange(75) % 2
    if name == "tox":
        x = np.exp(x)
    if name in TEXT:
        x = rng.binomial(2, 0.18, x.shape).astype("f")
        x[-1, :] = 0
    table, _ = fit_table(x[:55], y[:55], x[55:65], y[55:65], name, seed=33, selectors=k)
    assert table.model.num_selectors == k
    assert len(table.pool) == x.shape[1]
    p, h = table.predict_with_masks(x[65:])
    assert (h.sum(1) <= table.cfg.budget).all()
    if name in TEXT:
        assert not h[-1].any() and not h[x[65:] == 0].any()
        with pytest.raises(ValueError):
            NumericReader(table)
    pth = tmp_path / "tab.pt"
    table.save(pth)
    loaded = SparseTable.load(pth)
    fast = PointwiseCPU(loaded)
    for i, row in enumerate(x[65:]):
        a, b = fast.predict_one(row)
        np.testing.assert_allclose(a, p[i], atol=3e-6)
        np.testing.assert_array_equal(b, h[i])
        for cap in (0, 2):
            pc, mc = fast.predict_one(row, row_cap=cap)
            q, m = loaded.predict_with_masks(row[None], row_caps=np.array([cap]))
            assert m.sum() <= cap and np.all(m[0] <= b)
            np.testing.assert_array_equal(mc, m[0])
            np.testing.assert_allclose(pc, q[0], atol=1e-6)
        if name not in TEXT:
            seen = []

            def read(columns, seen=seen, row=row):
                seen.extend(columns)
                return row[columns]

            q, m, ids = NumericReader(loaded, block=9).predict_one(read)
            np.testing.assert_array_equal(seen, ids)
            assert len(set(seen)) == len(ids) and set(np.flatnonzero(b)).issubset(seen)
            np.testing.assert_array_equal(m, b)
            np.testing.assert_allclose(q, a, atol=1e-6)
    with pytest.raises(ValueError):
        fast.predict_one(x[0], row_cap=True)
    with torch.no_grad():
        table.model.local[0, 0, 0] = -1
    with pytest.raises(ValueError):
        PointwiseCPU(table)


def test_ablation_and_penalty(tmp_path):
    rng = np.random.default_rng(90)
    x = rng.normal(size=(40, 128)).astype("f")
    y = np.arange(40) % 2
    args = (x[:32], y[:32], x[32:], y[32:])
    model, info = fit_table(*args, "colon", bounded=False, faith=0.0)
    assert model.model.saturation == 0 and info["faith"] == 0
    model.save(tmp_path / "off.pt")
    restored = SparseTable.load(tmp_path / "off.pt")
    assert restored.model.saturation == 0
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            fit_table(*args, "colon", faith=invalid)
    with pytest.raises(ValueError):
        fit_table(*args, "mfeat", bounded=False)
