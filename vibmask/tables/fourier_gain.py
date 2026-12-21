"""Learn a nonnegative response to evidence for each coordinate.

For a fixed set of neighboring examples, the squared-distance margin is the
distance to different-class examples minus the distance to same-class ones.
When only the query's j-th coordinate changes from 0 to x_j, its margin
increases by 2*x_j*(mean_hit_j - mean_miss_j). When that coordinate is
activated on both sides the increase is mean_miss_dist2_j - mean_hit_dist2_j.
These gains are additive, so replacing j with l changes the corresponding
margin by gain_l - gain_j. They are surrogates for classification gain.
"""

import numpy as np
from vibmask.tables.fourier import NEIGHBOR_WEIGHT, VIEWS, fit_fourier
from vibmask.tables.tabular import interpolate, set_local

STRENGTH = 0.08


def _slope(values, gain):
    """Nonnegative least-squares slope with a free intercept, normalized across columns."""
    centered = values - values.mean(0)
    estimate = (centered * gain).mean(0) / (centered**2).mean(0).clip(1e-8)
    estimate = np.maximum(0, estimate)
    return estimate / max(1e-3, np.quantile(estimate, 0.9))


def _initialize(net, views, rank, metric, gains):
    x, query, both = gains
    mag = np.abs(x).astype(float)
    prior = (1 - NEIGHBOR_WEIGHT) * (VIEWS @ views) + NEIGHBOR_WEIGHT * rank
    responses = np.stack([metric, _slope(mag, query), _slope(mag, both)])
    offsets = prior - STRENGTH * responses * mag.mean(0)
    k = net.num_selectors
    set_local(
        net,
        0.15 + 1.1 * interpolate(offsets, k),
        1.1 * STRENGTH * interpolate(responses, k),
    )


def fit_fourier_gain(
    raw, y, raw_val, yv, name, seed, *, selectors=3, faith=0.5, lite=False
):
    """Initialize three complementary views before VIB and a masked RBF refit."""
    model, cfg, transform, pool, log = fit_fourier(
        raw,
        y,
        raw_val,
        yv,
        name,
        seed,
        selectors=selectors,
        faith=faith,
        gain_init=None if lite else _initialize,
        lite=lite,
    )
    if not lite:
        log["history"][0].update(amp=STRENGTH, warm_start="neighbor_margin")
    return model, cfg, transform, pool, log
