"""Positive and negative controls for sparse two-stage evaluation."""

import numpy as np
import pytest
import torch
from torch import nn
from vibmask.lowdim.api import certify, read_selected
from vibmask.optimized import LocalVIB, Settings, predict


@torch.no_grad()
def routed(d=5):
    torch.manual_seed(207)
    model = LocalVIB(d, 2, sel=(3,), pred=(4,))
    model.local.zero_()
    for s in model.selectors:
        s.net[1] = nn.Tanh()
        a, _, b = s.net
        a.weight.zero_()
        a.weight[0, 2] = 4.0
        a.bias.zero_()
        b.weight.zero_()
        b.weight[0, 0] = -0.9
        b.weight[4, 0] = 0.9
        b.bias.copy_(torch.tensor([0.5, 0.1, 1.15, 0.1, 0.5]))
    return model.eval(), Settings(budget=2)


def test_monotone_switch():
    m, c = routed()
    x = np.random.default_rng(4000).normal(size=(257, 5)).astype("f")
    x[1, 2] = 0.0
    x[-1, 2] = 1.0e-9
    assert certify(m, c) == (2,)
    visits = np.zeros_like(x)

    def read(r, j):
        np.add.at(visits, (r, j), 1)
        return x[r, j]

    p, h = read_selected(m, c, len(x), read)
    full, masks = predict(m, x, c)
    np.testing.assert_array_equal(visits, masks)
    np.testing.assert_array_equal(p, full)
    np.testing.assert_array_equal(h, masks)
    assert (h[:, 2] == 1).all() and (h.sum(1) == 2).all()


def test_constant_gate():
    m, c = routed()
    with torch.no_grad():
        for s in m.selectors:
            s.net[0].weight.zero_()
    assert certify(m, c) == ()
    x = np.random.default_rng(211).normal(size=(519, 5)).astype("f")
    full, masks = predict(m, x, c)
    calls = []
    hook = m.selectors[0].register_forward_hook(lambda *args: calls.append(1))
    try:
        for reuse, count in ((False, 5), (True, 2)):
            calls.clear()
            visits = np.zeros_like(x)

            def read(rows, cols, visits=visits):
                np.add.at(visits, (rows, cols), 1)
                return x[rows, cols]

            p, h = read_selected(m, c, len(x), read, reuse_static=reuse)
            assert len(calls) == count
            np.testing.assert_array_equal(h, masks)
            np.testing.assert_array_equal(p, full)
            np.testing.assert_array_equal(visits, masks)
    finally:
        hook.remove()


def test_omitted_input_path():
    m, c = routed()
    with torch.no_grad():
        for s in m.selectors:
            s.net[2].bias[2] = 0.0
    assert certify(m, c) is None
    x = np.zeros((2, 5), "f")
    x[:, 2] = [-1.0, 1.0]
    _, h = predict(m, x, c)
    assert not h[:, 2].any() and not np.array_equal(h[0], h[1])
    with pytest.raises(ValueError):
        read_selected(m, c, 2, lambda r, j: x[r, j])


def test_control_displaced():
    m, c = routed()
    c.budget = 1
    assert certify(m, c) is None


def test_unpruned_residual():
    m, c = routed()
    with torch.no_grad():
        m.local[0, 0, 1] = 0.01
    assert certify(m, c) is None


def test_unverified_extra_input():
    m, c = routed()
    with torch.no_grad():
        m.selectors[1].net[0].weight[0, 0] = 1.0
    assert certify(m, c) is None


def test_generator_controls():
    from vibmask.data import generate_synthetic

    for name in ("syn4", "syn5", "syn6"):
        d = generate_synthetic(name, n=500, seed=11)
        assert (d.gt[:, 10] == 1).all()
        neg = d.X[:, 10] < 0
        assert (
            np.ptp(d.gt[neg], axis=0).sum() == 0
            and np.ptp(d.gt[~neg], axis=0).sum() == 0
        )
        assert np.any(d.gt[neg][0] != d.gt[~neg][0])
