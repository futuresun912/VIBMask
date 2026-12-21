"""Fixed-column controls for numerical data.

Compare a local support with fixed columns chosen by inner CV and with the most
frequently used columns. Refit the identical head on each support. Numeric only.
"""

import numpy as np
import torch
from scipy.stats import rankdata
from score import bacc
from sklearn.model_selection import StratifiedKFold

from vibmask.optimized import entropy_mi
from vibmask.tables.fourier import (
    BANDWIDTH,
    NEIGHBOR_WEIGHT,
    VIEWS,
    neighbor_rank,
    radial_settings,
)
from vibmask.tables.highdim import normalize
from vibmask.tables.numeric import init_weights, prior_views
from vibmask.tables.radial import RadialHead


def fixed(rank, k):
    # Packed masks unpack as uint8. Negating unsigned sums would favor zero counts.
    rank = np.asarray(rank, dtype=np.float64)
    m = np.zeros(len(rank), dtype=np.float32)
    m[np.argsort(-rank, kind="stable")[:k]] = 1.0
    return m


def prepare(x, y, t, name, *, shrink=False):
    """Fit all transforms and four global orders on the supplied training rows."""
    if name == "mfeat":
        mu = x.mean(0, dtype=float)
        sd = x.std(0, dtype=float).clip(1e-5)
        ratio = sd / sd.mean()

        def scale(a):
            return np.ascontiguousarray(
                np.clip((a - mu) / sd, -4, 4) * ratio**0.75, dtype="f"
            )

        z, u = scale(x), scale(t)
        mat = z.T @ np.eye(int(y.max()) + 1)[y]
        w = np.linalg.solve(z.T @ z + 40 * np.eye(x.shape[1]), mat)
        r = np.stack(
            [
                rankdata(v)
                for v in (
                    np.linalg.norm(mat, axis=1),
                    np.linalg.norm(w, axis=1),
                    entropy_mi(z, y)[1],
                    sd,
                )
            ]
        )
        rank = neighbor_rank(z, y)
        weight, penalty, _ = radial_settings(ratio, rank, y, shrink=shrink)
        priority = (1 - NEIGHBOR_WEIGHT) * (
            VIEWS @ r / r.shape[1]
        ) + NEIGHBOR_WEIGHT * rank
        orders = np.vstack([np.median(priority, axis=0), r[0], r[1], rank])

        @torch.inference_mode()
        def head(m, h):
            model = RadialHead(z.shape[1], len(z), int(y.max()) + 1)
            model.initialize(z * m, y, weight, BANDWIDTH, penalty)
            return model(torch.from_numpy(u * h)).argmax(1).numpy()
    else:
        _, transform, plan, _, _, orders = prior_views(x, y, name)
        z, u = [np.ascontiguousarray(transform(a), dtype="f") for a in (x, t)]

        def head(m, h):
            _, w, bias = init_weights(z, np.broadcast_to(m, z.shape), plan, y, name)
            return (normalize(u * h, plan) @ w + bias).argmax(1)

    return orders, head


def learn(name, x, y, t, m, h, k, seed, *, shrink=False):
    """No outer evaluation labels are arguments of the fitting routine."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = []
    for a, b in cv.split(x, y):
        orders, head = prepare(x[a], y[a], x[b], name, shrink=shrink)
        masks = [fixed(order, k) for order in orders]
        scores.append([bacc(y[b], head(mask, mask)) for mask in masks])
    scores = np.asarray(scores)
    choice = scores.mean(0).argmax()
    orders, head = prepare(x, y, t, name, shrink=shrink)
    g = fixed(orders[choice], k)
    freq = fixed(m.sum(0), k)
    return dict(
        inner=scores,
        choice=choice,
        global_cols=np.flatnonzero(g),
        frequency_cols=np.flatnonzero(freq),
        local=head(m, h),
        nested=head(g, g),
        frequency=head(freq, freq),
    )
