"""The low-latency paths must keep the exact frozen model and budget."""

import numpy as np
import pytest
import torch

from vibmask import NumericReader, PointwiseCPU, SparseTable
from vibmask.optimized import LocalVIB, Settings
from vibmask.tables.fast import _FrozenHead
from vibmask.tables.highdim import PRESET, WideVIB
from vibmask.tables.radial import RadialHead
from vibmask.tables.tabular import set_local
from vibmask.tables.words import WordVIB


@pytest.mark.parametrize("kind", ["binary", "multiclass", "wide", "radial", "fallback"])
@torch.inference_mode()
def test_frozen_head_is_exact(kind):
    d = 79
    if kind in {"binary", "multiclass"}:
        model = WordVIB(d, 2 if kind == "binary" else 4)
        model.tf.fill_(0.35)
    elif kind == "wide":
        model = WideVIB(d, 4, PRESET["colon"])
    else:
        model = LocalVIB(d, 4)
        if kind == "radial":
            model.predictor = RadialHead(d, 81, 4)
            model.predictor.centers.normal_()
            model.predictor.log_width.fill_(-4)
    head = _FrozenHead(model.eval())
    for n in (1, 5, 33):
        x = torch.rand(n, d) * 3
        x[:, ::2] = 0
        torch.testing.assert_close(head(x), model.classify(x), atol=0, rtol=0)


def test_incremental_scores_and_caps():
    # Unequal slopes put columns in a different order than their initial scores.
    rng = np.random.default_rng(401)
    d = 331
    net = WideVIB(d, 2, PRESET["colon"])
    net.saturation = 1.5
    set_local(net, rng.uniform(0.3, 0.8, (3, d)), rng.random((3, d)))
    prep = {"mean": torch.zeros(d), "sd": torch.ones(d), "gain": torch.ones(d)}
    table = SparseTable(
        "colon",
        d,
        2,
        Settings(budget=19, stable_ties=True),
        np.arange(d),
        net.eval(),
        prep,
        {},
    )
    engine = PointwiseCPU(table)
    reader = NumericReader(table, block=7)
    for row in (rng.normal(size=d), np.zeros(d), rng.uniform(-20, 20, d)):
        p, h, seen = reader.predict_one(row.__getitem__)
        np.testing.assert_array_equal(seen, reader.priority[: len(seen)])
        if not row.any():
            assert len(seen) > table.cfg.budget
        expected, support = table.predict_with_masks(row[None])
        np.testing.assert_array_equal(h, support[0])
        np.testing.assert_array_equal(p, expected[0])
        for cap in (0, 7, d):
            caps = np.array([cap])
            a, b = table.predict_with_masks(row[None], row_caps=caps)
            c, e = engine.predict_with_masks(row[None], row_caps=caps)
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, e)
