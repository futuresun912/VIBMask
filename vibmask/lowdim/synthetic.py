"""Low-dimensional neural VIBMask with moment-based warm starts. No dataset ID or oracle in fitting."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

from ..optimized import LocalVIB, Settings, predict, train_joint


def moments(x, y):
    """Univariate and pairwise standardized contrasts, restricted to initialization."""
    n, d = x.shape
    a, b = np.triu_indices(d, k=1)
    z = np.column_stack([x, np.abs(x), x * x, x[:, a] * x[:, b]])
    u, v = np.r_[np.tile(np.arange(d), 3), a], np.r_[np.tile(np.arange(d), 3), b]
    z = (z - z.mean(0)) / np.maximum(z.std(0), 1.0e-6)
    group = x < x.mean(0)
    sy = (y - y.mean()) / max(y.std(), 1.0e-6)
    den = group.sum(0).clip(1, n - 1)
    sums = (z * sy[:, None]).T @ group.astype(float)
    left = sums / den
    right = ((z.T @ sy)[:, None] - sums) / (n - den)
    include = (u[:, None] != np.arange(d)) & (v[:, None] != np.arange(d))
    change = ((np.abs(left) - np.abs(right)) ** 2 * include).sum(0)
    j = int(np.argmax(change))
    dynamic = bool(change[j] > 0.32)
    effect = (left[:, j], right[:, j]) if dynamic else (z.T @ sy / n,) * 2
    supports = []
    dirs = []
    for c in effect:
        score = np.zeros(d)
        strength = np.abs(c)
        if dynamic:
            strength = strength * include[:, j]
        np.maximum.at(score, u, strength)
        np.maximum.at(score, v, strength)
        cutoff = 4.25 / np.sqrt(n / (2 if dynamic else 1))
        if dynamic:
            score[j] = 1.0
        supports.append(0.5 + 0.95 * np.tanh((score - cutoff) / 0.029))
        for l, r in zip(
            u[(u != v) & (strength > cutoff)], v[(u != v) & (strength > cutoff)]
        ):
            if (int(l), int(r)) not in dirs:
                dirs.append((int(l), int(r)))
    return (j if dynamic else None), supports, dirs, float(change[j])


def initialize_selectors(model, x, y, seed):
    rng = np.random.default_rng(seed)
    meta = []
    pairs = set()
    for k, s in enumerate(model.selectors):
        idx = rng.choice(len(y), size=round(0.92 * len(y)), replace=False)
        xx = x[idx].astype(float)
        yy = y[idx]
        j, (lo, hi), directions, score = moments(xx, yy)
        pairs.update(directions)
        a, b = s.net[0], s.net[-1]
        with torch.no_grad():
            b.weight.mul_(0.15)
            b.bias.copy_(torch.as_tensor((lo + hi) / 2, dtype=torch.float32))
            if j is not None:
                # One data-dependent direction in a fully trainable dense selector.
                gain = (10.0 + 2.0 * k) / max(float(xx[:, j].std()), 0.01)
                a.weight[0].zero_()
                a.weight[0, j] = gain
                a.bias[0] = -gain * float(np.median(xx[:, j]))
                b.weight[:, 0].copy_(
                    torch.as_tensor((hi - lo) / 2, dtype=torch.float32)
                )
        meta.append({"direction": j, "contrast": score})
    return sorted(pairs), meta


def initialize_predictor(model, x, y, pairs, reg):
    # A shared one-hidden-layer LeakyReLU MLP. Every unit is trainable.
    d = x.shape[1]
    e = np.eye(d)
    directions = list(e)
    for i, j in pairs:
        directions.extend([(e[i] + e[j]) / np.sqrt(2.0), (e[i] - e[j]) / np.sqrt(2.0)])
    knots = np.array(
        [
            -2.8,
            -2.0,
            -1.4,
            -1.0,
            -0.6,
            -0.3,
            -0.06,
            0.0,
            0.06,
            0.3,
            0.6,
            1.0,
            1.4,
            2.0,
            2.8,
        ]
    )
    w = np.repeat(directions, len(knots), axis=0)
    bias = -np.tile(knots, len(directions))
    # Near-zero knots allow a sharp but continuous transition. All coordinates treated equally.
    scales = np.where(np.abs(bias) <= 0.061, 4.0, 1.0)
    w *= scales[:, None]
    bias *= scales
    hidden = x.astype(float) @ w.T + bias
    hidden = np.maximum(hidden, 0.01 * hidden)
    center = np.maximum(bias, 0.01 * bias)
    lin = LogisticRegression(C=reg, tol=2e-5, max_iter=1000, solver="lbfgs").fit(
        hidden - center, y
    )
    net = nn.Sequential(
        nn.Linear(d, len(bias)), nn.LeakyReLU(), nn.Linear(len(bias), 2)
    )
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor(w))
        net[0].bias.copy_(torch.tensor(bias))
        vec = lin.coef_[0] / 2
        intercept = lin.intercept_[0] / 2 - vec @ center
        net[-1].weight.copy_(torch.tensor(np.stack([-vec, vec])))
        net[-1].bias.copy_(torch.tensor([-intercept, intercept]))
    model.predictor = net


def fit_lowdim(
    x,
    y,
    seed=0,
    budget=5,
    steps=120,
    reg=0.5,
    beta=0.002,
    gamma=0.006,
    warm_start=True,
    device="cpu",
    *,
    selectors=3,
):
    """Shared low-dimensional configuration, caller supplies training data only."""
    if isinstance(selectors, bool) or selectors not in (1, 3):
        raise ValueError("Expected one or three selectors")
    torch.manual_seed(seed)
    fit, val = train_test_split(
        np.arange(len(y)), test_size=0.1, stratify=y, random_state=seed
    )
    cfg = Settings(
        budget=budget,
        steps=steps,
        every=max(1, steps // 6),
        warm=max(1, steps // 6),
        beta=beta,
        gamma=gamma,
        lr_selector=0.0008 if warm_start else 0.003,
        lr_predictor=0.0003 if warm_start else 0.003,
        batch=128,
        seed=seed,
        balanced=False,
        hard_weight=0.75,
        device=device,
    )
    model = LocalVIB(x.shape[1], 2, sel=(24,), pred=(160,), sigma=0.32).to(device)
    for s in model.selectors:
        s.net[1] = nn.Tanh()
    meta = {}
    if warm_start:
        pairs, stats = initialize_selectors(model, x[fit], y[fit], seed)
        meta = {"init": stats, "pairs": pairs}
        _, m = predict(model, x[fit], cfg)
        initialize_predictor(model, x[fit] * m, y[fit], pairs, reg)
    if selectors == 1:
        # Retain the middle selector after the common warm start.
        model.selectors = nn.ModuleList([model.selectors[1]])
        model.local = nn.Parameter(model.local[1:2].detach().clone())
        model.num_selectors = 1
    model, log = train_joint(
        model,
        x[fit],
        y[fit],
        x[val],
        y[val],
        cfg,
    )
    if selectors == 1 and warm_start:
        meta["init"] = meta["init"][1:2]
    return model, cfg, dict(**log, **meta), fit, val
