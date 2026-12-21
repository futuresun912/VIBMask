"""Fourier coefficients. Use train-only neighborhood separation for local priors and RBF distances."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from vibmask.optimized import LocalVIB, Settings, entropy_mi, predict, train_joint
from vibmask.tables.radial import RadialHead
from vibmask.tables.tabular import set_local

VIEWS = np.array(
    [[0.60, 0.10, 0.20, 0.10], [0.15, 0.60, 0.15, 0.10], [0.15, 0.10, 0.60, 0.15]]
)
NEIGHBOR_WEIGHT = 0.55
AMPLITUDE = 0.025
EXPONENT = 1.25
METRIC_WEIGHT = 2.0
BANDWIDTH = 2.5
PENALTY = 0.04


def neighbor_rank(x, y, *, with_gains=False):
    """Rank relative separation from nearby observations of a different class.

    k is reduced on tiny inputs. Singleton classes cannot supply their own
    same-class neighbors. Exclude those rows as anchors, retaining all columns.
    """
    counts = np.bincount(y)[y]
    anchors = np.flatnonzero(counts > 1)
    if not len(anchors):
        result = np.full(x.shape[1], 0.5)
        if with_gains:
            zeros = np.zeros_like(x)
            return result, (x, zeros, zeros)
        return result
    k = min(5, counts[anchors].min() - 1, len(y) - counts[anchors].max())
    if k < 1:
        raise ValueError("At least two classes required")
    dist = cdist(x[anchors], x, "sqeuclidean")
    dist[np.arange(len(anchors)), anchors] = np.inf
    same = y[anchors, None] == y[None, :]

    def dispersion(eligible):
        idx = np.argpartition(np.where(eligible, dist, np.inf), k, axis=1)[:, :k]
        delta = x[anchors, None] - x[idx]
        return (delta**2).mean(axis=1), delta.mean(axis=1) if with_gains else None

    hit, to_hit = dispersion(same)
    miss, to_miss = dispersion(~same)
    separation = (miss - hit).mean(axis=0) / hit.mean(axis=0).clip(1e-6)
    rank = rankdata(separation) / x.shape[1]
    if with_gains:
        u = x[anchors]
        return rank, (u, u * (to_miss - to_hit), miss - hit)
    return rank


def _gain(ratio, rank, weight=METRIC_WEIGHT):
    return ratio ** (EXPONENT - 0.75) * np.exp(weight * (rank - 1.0))


def metric(x, y, ratio):
    """Use the same RBF weights for local and fixed-column controls."""
    return _gain(ratio, neighbor_rank(x, y))


def _budget(d):
    return min(int(0.3867 * d), 22)


def radial_settings(ratio, rank, y, *, shrink=False):
    """Shrink noisy log-distance weights and regularize small-sample fits.

    Two examples per retained coordinate form the reference sample size.
    The interpolation tends to the original metric as each class grows.
    """
    amount = 0.0
    if shrink:
        k = _budget(len(rank))
        per_class = len(y) / len(np.unique(y))
        amount = 2 * k / (2 * k + per_class)
    weight = METRIC_WEIGHT * (1 - amount)
    return _gain(ratio, rank, weight), PENALTY * (1 + 4 * amount), weight


def _init(net, views, rank):
    priors = (1 - NEIGHBOR_WEIGHT) * (VIEWS @ views) + NEIGHBOR_WEIGHT * rank
    k = net.num_selectors
    if k == 1:
        offsets = priors.mean(0, keepdims=True)
    else:
        points = np.linspace(0, 2, k)
        offsets = np.stack([np.interp(points, (0, 1, 2), v) for v in priors.T], axis=1)
    slopes = 1.1 * AMPLITUDE * (np.linspace(0.65, 1.35, k) if k > 1 else np.ones(1))
    set_local(net, 0.15 + 1.1 * offsets, slopes)


def fit_fourier(
    raw,
    y,
    raw_val,
    yv,
    name,
    seed,
    *,
    selectors=3,
    faith=0.5,
    gain_init=None,
    lite=False,
    shrink=False,
):
    """Fixed training steps followed by a support-preserving RBF refit."""
    if shrink and not lite:
        raise ValueError("Shrinkage requires the shared-response initializer")
    if lite and gain_init is not None:
        raise ValueError("Choose one initializer")
    if name != "mfeat" or selectors not in range(1, 6):
        raise ValueError((name, selectors))
    torch.manual_seed(seed)
    raw = np.concatenate((raw, raw_val))
    y = np.concatenate((y, yv))
    n, d = raw.shape
    cls = int(y.max()) + 1
    mean = raw.mean(0, dtype=float)
    sd = raw.std(0, dtype=float).clip(min=1e-5)
    ratio = sd / sd.mean()
    gain = ratio**0.75

    def transform(u):
        return np.ascontiguousarray(((u - mean) / sd).clip(-4, 4) * gain, dtype="f")

    x = transform(raw)
    stats = entropy_mi(x, y)
    mat = x.T @ np.eye(cls)[y]
    ridge = np.linalg.solve(x.T @ x + 40 * np.eye(d), mat)
    views = np.stack(
        [
            rankdata(a) / d
            for a in (
                np.linalg.norm(mat, axis=1),
                np.linalg.norm(ridge, axis=1),
                stats[1],
                sd,
            )
        ]
    )
    if gain_init is None or lite:
        rank = neighbor_rank(x, y)
    else:
        rank, gains = neighbor_rank(x, y, with_gains=True)
    distance_gain, penalty, weight = radial_settings(ratio, rank, y, shrink=shrink)
    net = LocalVIB(d, cls, sel=(16,), pred=(64,), sigma=0.21, K=selectors)
    warm = slice(None)
    if lite:
        # Keep the first kernel solve small without dropping rare classes.
        rng = np.random.default_rng(seed)
        warm = np.concatenate(
            [rng.permutation(np.flatnonzero(y == c))[:20] for c in np.unique(y)]
        )
    net.predictor = RadialHead(d, len(warm) if lite else n, cls)
    cfg = Settings(
        budget=_budget(d),
        seed=seed,
        steps=12 if lite else 48,
        every=12 if lite else 48,
        warm=6,
        batch=80,
        lr_selector=0.00018,
        lr_predictor=0.00012,
        hard_weight=0.9,
        beta=0.0007,
        gamma=0.003,
        stable_ties=True,
    )
    if lite:
        # Share one metric response across gates, centered on training magnitudes.
        from .tabular import interpolate

        prior = (1 - NEIGHBOR_WEIGHT) * (VIEWS @ views) + NEIGHBOR_WEIGHT * rank
        # Shrink only the readout. Preserve the original gate warm start.
        slope = AMPLITUDE * _gain(ratio, rank)
        offsets = prior - slope * np.abs(x).mean(0)
        set_local(
            net,
            0.15 + 1.1 * interpolate(offsets, selectors),
            1.1 * np.broadcast_to(slope, (selectors, d)),
        )
    elif gain_init is None:
        _init(net, views, rank)
    else:
        gain_init(net, views, rank, _gain(ratio, rank), gains)

    @torch.no_grad()
    def refit(indices=slice(None)):
        rows = x[indices]
        if lite:
            z = torch.from_numpy(rows)
            mask = net.project(z, net.selector_logits(z), cfg).numpy()
        else:
            _, mask = predict(net, rows, cfg)
        net.predictor.initialize(
            rows * mask, y[indices], distance_gain, BANDWIDTH, penalty
        )

    refit(warm)
    net, log = train_joint(
        net, x, y, None, None, cfg, stats, faith=faith, fixed_steps=True
    )
    if gain_init is not None or lite:
        with torch.no_grad():
            net.local.clamp_(min=0)
    if lite:
        with torch.random.fork_rng(devices=[]):
            net.predictor = RadialHead(d, n, cls).eval()
    refit()
    log["history"][0].update(
        neighbor_weight=NEIGHBOR_WEIGHT,
        metric_weight=weight,
        amp=AMPLITUDE,
        exponent=EXPONENT,
        bandwidth=BANDWIDTH,
        reg_radial=penalty,
        readout_refit=True,
    )
    if lite:
        log["history"][0].update(warm_centers=len(warm), warm_start="shared_response")
    return net, cfg, transform, np.arange(d), log
