"""Fit a local gate response using first-order changes in out-of-fold log loss."""

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from .highdim import dual

# Prior family, response saturation and slope multiplier. Development 61-62.
EXCHANGE = {
    "colon": ("oof", 0.0, 0.45),
    "lung": ("blend", 2.0, 0.45),
    "prostate": ("oof", 2.0, 0.45),
    "tox": ("robust", 2.0, 0.45),
}


def crossfit(z, y, seed):
    """For a swap a -> b, the predicted reduction in loss is gain[b]-gain[a]."""
    y = np.asarray(y, dtype=int)
    g = np.zeros_like(z, dtype=float)
    splits = min(3, int(np.bincount(y).min()))
    if splits < 2:
        return g
    cv = StratifiedKFold(splits, shuffle=True, random_state=seed)
    eye = np.eye(int(y.max()) + 1)
    for tr, hold in cv.split(z, y):
        w, b = dual(z[tr], y[tr], 0.12)
        p = softmax(z[hold] @ w + b, axis=1)
        g[hold] = z[hold] * ((eye[y[hold]] - p) @ w.T)
    return g


def gain_slope(g, h):
    """Estimate monotone response to local strength with ridge shrinkage."""
    centered = h - h.mean(0)
    v = (centered**2).mean(0)
    coeff = (g * centered).mean(0) / (v + v.mean() + 1e-12)
    return np.maximum(coeff, 0.0)


def calibrated(z, y, seed, plan, denom, ranks, profile, selectors, *, uniform=False):
    """Project swap utility onto a response deployable without other columns."""
    from .tabular import interpolate

    family, rate = profile
    k = plan.k
    h = np.log1p(abs(z) / denom)
    h /= 1 + plan.saturation * h
    # Only the out-of-fold prior needs teacher predictions at uniform slope.
    gain = crossfit(z, y, seed) if not uniform or family == "oof" else None
    if uniform:
        amplitude = np.full(z.shape[1], rate * plan.local)
    else:
        # Centered ranks have exactly zero mean, including tied responses.
        rank = rankdata(gain_slope(gain, h))
        amplitude = rate * plan.local * (1 + 1.5 * (rank - rank.mean()) / len(rank))
    base, _, ridge, robust = ranks
    views = np.stack((base, ridge, robust))
    if family == "oof":
        order = 0.8 * base + 0.2 * rankdata(gain.mean(0))
    elif family == "robust":
        order = np.median(views, axis=0)
    elif family == "blend":
        order = views.mean(0)
    else:
        raise ValueError(family)

    def offset(scores):
        return -np.log1p((rankdata(-scores) - 0.5) / k)

    # Three centered priors. A single gate has exactly the same mean parameters.
    deviation = np.stack([offset(v) for v in views])
    intercept = offset(order) + 0.10 * (deviation - deviation.mean(0))
    slopes = amplitude[None, :] * np.array([0.82, 1.0, 1.18])[:, None]
    offsets = intercept - slopes * h.mean(0)
    return interpolate(offsets, selectors), interpolate(slopes, selectors), h, gain


class BoundaryLoss:
    """Compare the last accepted features to the first excluded ones.

    A gate receives extra weight for a pair if the other votes are split.
    Pair membership and teacher targets stay fixed during the short joint fit.
    """

    def __init__(self, scores, gains, budget, width=16, *, emphasis=None):
        import torch

        size = min(width, budget, scores.shape[1] - budget)
        if size < 1:
            raise ValueError("The budget must leave candidates on both sides")
        ordered = np.argsort(-scores, axis=1, kind="stable")
        keep = ordered[:, budget - size : budget][:, ::-1].copy()
        drop = ordered[:, budget : budget + size]
        delta = np.take_along_axis(gains, keep, axis=1) - np.take_along_axis(
            gains, drop, axis=1
        )
        self.keep = torch.tensor(keep, dtype=torch.long)
        self.drop = torch.tensor(drop, dtype=torch.long)
        self.target = torch.tensor(np.sign(delta), dtype=torch.float32)
        self.confidence = torch.tensor(
            np.minimum(3, abs(delta) / (np.mean(abs(delta)) + 1e-12)),
            dtype=torch.float32,
        )

        if emphasis is not None:
            self.confidence *= torch.as_tensor(emphasis, dtype=torch.float32)[:, None]

    def __call__(self, votes, rows):
        import torch.nn.functional as F

        k = len(votes)

        def gather(ids):
            return votes.gather(2, ids[rows].unsqueeze(0).expand(k, -1, -1))

        diff = gather(self.keep) - gather(self.drop)
        signs = diff.detach().sign()
        peers = signs.sum(0, keepdim=True) - signs
        weight = self.confidence[rows] * (1 + (peers == 0).float())
        return (
            weight * F.softplus(-self.target[rows] * diff / 0.05)
        ).sum() / weight.sum().clamp_min(1.0)
