"""Fit a smooth, low-dimensional ReLU head on fixed binary masks; fold into a single MLP."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from ..optimized import measure, predict


def design(z, pairs, kind):
    """A small set of tied piecewise-linear functions. No branch-wise predictor or mask input."""
    d = z.shape[1]
    eye = np.eye(d)
    vecs = list(eye)
    for i, j in pairs:
        vecs.extend(
            [(eye[i] + eye[j]) / np.sqrt(2.0), (eye[i] - eye[j]) / np.sqrt(2.0)]
        )
    v = np.array(vecs)
    p = z.astype(float) @ v.T
    # Linear interpolation of a convex square from pairs of ReLUs. Linear tails beyond the last knot.
    grid = 0.125
    n = 32

    def curve(a):
        count = np.floor(a.clip(0) / grid + 0.5).clip(0, n)
        return 2 * grid * count * (a - 0.5 * grid * count)

    qp = curve(p)
    qm = curve(-p)
    cols = [z, np.abs(z), qp[:, :d] + qm[:, :d]]
    if kind:
        cols.extend([qp[:, :d] - qm[:, :d], np.clip(z / 0.06, -1, 1)])
    if pairs:
        f = (qp + qm)[:, d:]
        cols.append((f[:, 0::2] - f[:, 1::2]) * 0.5)
    return np.column_stack(cols), v, grid, n


def smooth_head(z, y, pairs, kind, reg):
    # Optimize the shared predictor's output weights in a tied basis and materialize
    # a conventional Linear-ReLU-Linear network for inference.
    feat, v, grid, n = design(z, pairs, kind)
    clf = LogisticRegression(C=reg, tol=1.0e-7, max_iter=800).fit(feat, y)
    coef = clf.coef_[0]
    d = z.shape[1]
    rows = []
    bias = []
    out = []

    def add(r, b, a):
        rows.append(r)
        bias.append(b)
        out.append(a)

    for i, r in enumerate(v):
        if i < d:
            if not np.any(z[:, i]):
                continue
            for sign in (1, -1):
                a = sign * coef[i] + coef[d + i]
                q = coef[2 * d + i]
                if kind:
                    a += sign * coef[4 * d + i] / 0.06
                    add(sign * r, -0.06, -sign * coef[4 * d + i] / 0.06)
                    q += sign * coef[3 * d + i]
                add(sign * r, 0.0, a)
                for j in range(n):
                    add(sign * r, -(j + 0.5) * grid, 2.0 * grid * q)
        else:
            a = coef[(5 if kind else 3) * d + (i - d) // 2] * (
                1 if (i - d) % 2 == 0 else -1
            )
            for sign in (1, -1):
                for j in range(n):
                    add(sign * r, -(j + 0.5) * grid, grid * a)
    if not rows:
        add(v[0], 0.0, 0.0)
    model = nn.Sequential(nn.Linear(d, len(rows)), nn.ReLU(), nn.Linear(len(rows), 2))
    with torch.no_grad():
        model[0].weight.copy_(torch.as_tensor(np.array(rows)))
        model[0].bias.copy_(torch.as_tensor(bias))
        model[2].weight.copy_(torch.tensor(np.stack([-np.array(out), out]) * 0.5))
        model[2].bias.copy_(torch.tensor([-clf.intercept_[0], clf.intercept_[0]]) * 0.5)
        xx = torch.as_tensor(z[:64], dtype=torch.float32)
        logits = model(xx)
        np.testing.assert_allclose(
            (logits[:, 1] - logits[:, 0]).numpy(),
            clf.decision_function(feat[:64]),
            atol=0.0003,
            rtol=0.0001,
        )
    return model


def validation_refit(model, cfg, fit_x, fit_y, val_x, val_y, pairs):
    """Choose by inner validation NLL, with the same masks for every candidate."""
    _, m = predict(model, fit_x, cfg)
    init, vm = predict(model, val_x, cfg)
    metrics = [measure(val_y, init, vm)]
    choices = [model.predictor]
    for kind, reg in [(0, 1.0), (1, 1.0), (1, 5.0)]:
        net = smooth_head(fit_x * m, fit_y, pairs, kind, reg).to(cfg.device)
        choices.append(net)
        with torch.no_grad():
            v = (
                net(torch.as_tensor(val_x * vm, dtype=torch.float32, device=cfg.device))
                .softmax(1)
                .cpu()
                .numpy()
            )
        metrics.append(measure(val_y, v, vm))
    best = min(
        range(len(metrics)), key=lambda j: (metrics[j]["nll"], -metrics[j]["acc"])
    )
    model.predictor = choices[best]
    return model, dict(candidate=best, inner=metrics)
