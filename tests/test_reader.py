"""Boundary and acquisition checks for the numeric callback path."""

import numpy as np
import pytest
import torch

from vibmask import NumericReader, SparseTable
from vibmask.optimized import Settings
from vibmask.tables.highdim import PRESET, WideVIB
from vibmask.tables.tabular import set_local


def make_table(offsets, slopes, k=2, count=3):
    d = len(offsets)
    net = WideVIB(d, 2, PRESET["colon"])
    set_local(net, np.tile(offsets, (count, 1)), np.tile(slopes, (count, 1)))
    prep = {"mean": torch.zeros(d), "sd": torch.ones(d), "gain": torch.ones(d)}
    cfg = Settings(budget=k, stable_ties=True)
    return SparseTable("colon", d, 2, cfg, np.arange(d), net.eval(), prep, {})


def test_short_final_block_and_ties():
    # Column 0 ties column 2 after reading the first two candidates. Column 0
    # wins by index. Columns 3 and 4 cannot reach the current cutoff.
    table = make_table([0.6, 0.7, 0.6, 0.55, 0.52], [0, 1, 1, 0, 0])
    reader = NumericReader(table, block=32)
    row = np.zeros(5, dtype="f")
    blocks = []

    def read(ids):
        blocks.append(ids.tolist())
        return row[ids]

    p, m, seen = reader.predict_one(read)
    assert blocks == [[1, 2], [0]]
    np.testing.assert_array_equal(seen, [1, 2, 0])
    np.testing.assert_array_equal(m, [1, 1, 0, 0, 0])
    row[3:] = [1e12, -1e12]
    pred, masks = table.predict_with_masks(row[None])
    np.testing.assert_array_equal(m, masks[0])
    np.testing.assert_array_equal(p, pred[0])


def test_threshold_can_rule_out_every_feature():
    table = make_table([0.4, 0.4, 0.4], [0, 0, 0])
    reader = NumericReader(table)
    p, m, seen = reader.predict_one(lambda _: pytest.fail("Unexpected callback"))
    assert len(seen) == 0 and not m.any()
    pred, masks = table.predict_with_masks(np.ones((1, 3), dtype="f"))
    np.testing.assert_array_equal(m, masks[0])
    np.testing.assert_array_equal(p, pred[0])


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_reader_matches_full_inference(count):
    rng = np.random.default_rng(19)
    d = 53
    table = make_table(rng.random(d), rng.random(d), k=12, count=count)
    table.model.saturation = 2.0
    with torch.no_grad():
        for gate in table.model.selectors:
            gate.bias.add_(torch.tensor(rng.normal(0, 0.1, d)))
    x = rng.normal(size=(5, d)).astype("f")
    x[0] = 0
    x[1] *= 100
    for block in (1, 7, 64):
        reader = NumericReader(table, block=block)
        for row in x:
            p, mask, seen = reader.predict_one(row.__getitem__)
            np.testing.assert_array_equal(reader.priority[: len(seen)], seen)
            pred, masks = table.predict_with_masks(row[None])
            np.testing.assert_array_equal(mask, masks[0])
            np.testing.assert_array_equal(p, pred[0])


def test_cancellation_at_upper_bound():
    # Near the clip point, float32 saturation can round a smaller argument
    # slightly higher. A large coefficient amplifies the difference.
    table = make_table([0.0, 0.7, 0.2], [1e8, 0, 0], k=1)
    table.model.saturation = 5.0
    with torch.no_grad():
        net = table.model
        end = net.selector_logits(torch.full((1, 3), 4.0))[:, 0, 0]
        for bias, offset in zip(net.selectors, end, strict=True):
            bias.bias[0] = -offset
    reader = NumericReader(table, block=1)
    row = np.array([3.9999993, 0, 0], dtype="f")
    p, m, seen = reader.predict_one(row.__getitem__)
    assert 0 in seen
    pred, masks = table.predict_with_masks(row[None])
    np.testing.assert_array_equal(m, masks[0])
    np.testing.assert_array_equal(p, pred[0])
