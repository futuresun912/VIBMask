"""Training-only cross-fitting of response strength and per-row regret."""

from dataclasses import replace

import numpy as np
from scipy.special import expit, log_softmax
from sklearn.model_selection import StratifiedKFold

from .exchange import EXCHANGE, calibrated
from .highdim import normalize
from .numeric import init_weights, prior_views


def _support(scores, k):
    """Fixed cardinality with ties broken by column number."""
    cutoff = np.partition(scores, -k, axis=1)[:, -k, None]
    keep = scores >= cutoff
    # Only tied rows require a second pass.
    for i in np.flatnonzero(keep.sum(1) > k):
        extra = keep[i].sum() - k
        keep[i, np.flatnonzero(scores[i] == cutoff[i])[-extra:]] = False
    return keep.astype("f")


def _loss(z, y, mask, n, plan, name):
    a, w, b = init_weights(z[:n], mask[:n], plan, y[:n], name)
    scale = min(30.0, 1.8 / max(0.04, (a @ w + b).std(1).mean()))
    logits = normalize(z[n:] * mask[n:], plan) @ w + b
    return -log_softmax(scale * logits, axis=1)[np.arange(len(y) - n), y[n:]]


def _evaluate(raw, y, train, hold, name, seed, selectors):
    """Relearn all preprocessing, priors and readouts on the inner fit rows."""
    z, prep, plan, den, _, ranks = prior_views(raw[train], y[train], name)
    family, saturation, gain = EXCHANGE[name]
    plan = replace(plan, saturation=saturation)
    opt = (z, y[train], seed, plan, den, ranks, (family, gain), selectors)
    offset, slope, response, _ = calibrated(*opt)
    center = offset + slope * response.mean(0)
    flat = slope.mean(1, keepdims=True)
    values = np.concatenate([z, prep(raw[hold])])
    h = np.log1p(abs(values) / den)
    h = h / (1 + saturation * h) - response.mean(0)
    x = values.astype("f")
    labels = y[np.r_[train, hold]]
    losses = []
    for rate in (flat, slope, np.zeros_like(flat)):
        votes = center[:, None, :] + rate[:, None, :] * h
        i = (selectors - 1) // 2
        score = np.partition(votes, i, axis=0)[i]
        mask = _support(score, plan.k)
        losses.append(_loss(x, labels, mask, len(train), plan, name))
    return np.stack(losses, axis=1)


def adapt(raw, y, name, seed, selectors):
    """Blend two local initializations. The global comparator is never deployed."""
    n = min(3, int(np.bincount(y).min()))
    if n < 2:
        return 0.5, np.ones(len(y)), None
    losses = np.empty((len(y), 3))
    cv = StratifiedKFold(n, shuffle=True, random_state=seed)
    for tr, hold in cv.split(raw, y):
        losses[hold] = _evaluate(raw, y, tr, hold, name, seed, selectors)
    uniform, paired, fixed = losses.T
    # Shrink the decision toward equal weights when inner samples disagree.
    delta = uniform - paired
    noise = np.sqrt(np.mean(delta**2) / len(y) + 1e-6)
    weight = float(expit(delta.mean() / noise))
    regret = (1 - weight) * uniform + weight * paired - fixed
    # Emphasize harmful exchanges without forcing a common support.
    emphasis = 1 + np.tanh(np.maximum(regret, 0) / (np.mean(abs(regret)) + 1e-6))
    return weight, emphasis, losses.mean(0).tolist()
