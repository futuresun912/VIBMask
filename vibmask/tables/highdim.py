"""Ridge-based warm start and optional inner model selection, before VIB training."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata

from ..optimized import LocalVIB


@dataclass(frozen=True)
class Plan:
    k: int
    ridge: float
    mix: float
    local: float
    standard: bool
    center: bool
    unit: bool
    saturation: float = 0.0


# mix interpolates between the coefficient norm and standardized class separation.
PRESET = {
    "colon": Plan(64, 4.0, 0.86, 0.095, True, True, True),
    "tox": Plan(608, 0.04, 0.48, 0.062, True, False, False),
    "lung": Plan(560, 4.0, 0.47, 0.063, False, True, True),
    "prostate": Plan(128, 0.5, 0.18, 0.094, False, True, False),
}


def dual(x, y, lam):
    """Balanced ridge with unregularized intercept and trace-scaled regularization."""
    x = x.astype(float, copy=False)
    n = len(y)
    Y = np.eye(int(y.max()) + 1)[y]
    wt = 1 / (Y.mean(0)[y] * Y.shape[1])
    mu = wt @ x / wt.sum()
    z = x - mu
    b = wt @ Y / wt.sum()
    gram = z @ z.T
    alpha = max(1.0e-8, lam * gram.trace() / n)
    coef = z.T @ np.linalg.solve(gram + np.diag(alpha / wt), Y - b)
    return coef, b - mu @ coef


def setup(x, y, name):
    p = PRESET[name]

    def features(u):
        u = np.asarray(u, dtype=float)
        return np.log1p(u) if name == "tox" else u

    a = features(x)
    mean = a.mean(0)
    std = a.std(0)
    std = std.clip(min=(0.05 * np.median(std) + 1e-5))
    # A constant global scale keeps the local derivative comparable across tasks.
    unit = std if p.standard else float(np.median(std))

    def prep(z):
        return ((features(z) - mean) / unit).clip(-4.0, 4.0)

    z = prep(x)
    w, _ = dual(z, y, 0.12)
    means = np.stack([z[y == i].mean(0) for i in np.unique(y)])
    within = np.sqrt(np.mean([z[y == i].var(0) for i in np.unique(y)], 0)).clip(1e-4)
    sep = np.linalg.norm(means, axis=0) / (within + 0.1 * np.median(within))
    return z, prep, rankdata(sep), rankdata(np.linalg.norm(w, axis=1))


def masked_scale(x, center, unit):
    """Apply only AFTER masking. No omitted input contributes to a row statistic."""
    if not (center or unit):
        return x
    active = (x != 0).to(x.dtype)
    size = active.sum(1, keepdim=True).clamp(min=1)
    if center:
        x = x - active * (x.sum(1, keepdim=True) / size)
    if unit:
        x = x / ((x * x).sum(1, keepdim=True) / size + 1.0e-4).sqrt()
    return x


class RowPredictor(LocalVIB):
    def __init__(self, d, c, p):
        super().__init__(d, c, sel=(16,), pred=(48,), sigma=0.24)
        self.center = p.center
        self.unit = p.unit

    def classify(self, z):
        return self.predictor(masked_scale(z, self.center, self.unit))


def normalize(z, p):
    return masked_scale(torch.from_numpy(z), p.center, p.unit).numpy()


class WideVIB(RowPredictor):
    """Rank features using a bounded function of their own absolute value."""

    def __init__(self, d, c, plan):
        super().__init__(d, c, plan)
        self.saturation = plan.saturation

    def selector_logits(self, x):
        from ..model import VIBMask

        z = x / self.scale
        a = z.abs().log1p()
        return VIBMask.selector_logits(self, z) + self.local * (
            a / (1 + self.saturation * a)
        ).unsqueeze(0)
