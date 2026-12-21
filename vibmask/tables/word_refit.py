"""Train sparse word models on both partitions of the outer training fold."""

import numpy as np
import torch
from scipy.stats import rankdata

from ..optimized import Settings, predict, train_joint
from .adaptive_words import fit_adaptive_words
from .tabular import interpolate, linear_start, seed_head, set_local
from .words import WordVIB, count_transform


def _binary_prior(presence, labels, seed, selectors):
    """Blend a margin-based order with smoothed word evidence per class."""
    n, d = presence.shape
    totals = np.bincount(labels)
    if len(totals) != 2:
        raise ValueError("The binary text profiles require two classes")
    hits = np.eye(2)[labels].T @ presence
    df = hits.sum(0)
    seen = df > 0
    if not seen.any():
        raise ValueError("Training requires at least one term")
    idf = 1 + np.log((n + 1) / (1 + df))
    idf /= idf[seen].mean()
    w, _ = linear_start(presence * idf.astype("f"), labels, 0.15, seed)
    margin = rankdata(np.abs(w[0])) / d
    evidence = np.log((hits[1] + 1) / (hits[0] + 1))
    order = rankdata(np.abs(evidence)) / d
    # Use the per-class incidence ratio for the readout, so class imbalance
    # alone cannot amplify the contribution of a common word.
    ratio = np.abs(evidence - np.log((totals[1] + 2) / (totals[0] + 2)))
    ratio[~seen] = 0
    ratio /= max(ratio.mean(), 1e-5)
    weights = idf**0.7 * np.sqrt(0.25 + ratio)
    mix = interpolate([0.65, 0.8, 0.95], selectors)[:, None]
    priority = margin + mix * (order - margin)
    return priority, seen, weights


def fit_word_refit(raw, y, raw_val, yv, name, seed, *, selectors=3, faith=0.5):
    """Use one fixed training schedule without holding out readout selection rows."""
    if name == "cnae":
        return fit_adaptive_words(
            raw,
            y,
            raw_val,
            yv,
            name,
            seed,
            faith=faith,
            selectors=selectors,
            positive_prior=True,
        )
    if name not in ("pcmac", "relathe"):
        raise ValueError(name)
    torch.manual_seed(seed)
    x = count_transform(np.concatenate((raw, raw_val)))
    labels = np.concatenate((y, yv))
    d = x.shape[1]
    priority, seen, weights = _binary_prior(x > 0, labels, seed, selectors)
    net = WordVIB(d, 2)
    # The middle selector gives log(count) a weight of 0.22 relative to
    # the range of its unit-count prior. Unseen terms start below threshold.
    slopes = interpolate([0.9, 1.1, 1.3], selectors)[:, None]
    set_local(net, 0.8 + 0.3 * priority - slopes, slopes * seen)
    net.term_scale.copy_(torch.as_tensor(weights))
    net.tf.fill_(0.5)
    cfg = Settings(
        budget=int(0.075 * d),
        text_fraction=0.49,
        stable_ties=True,
        seed=seed,
        steps=16,
        every=16,
        warm=6,
        batch=32,
        lr_selector=0.0002,
        lr_predictor=0.0004,
        hard_weight=0.85,
    )
    # Seed the classifier on the initial hard support before joint updates.
    _, mask = predict(net, x, cfg)
    z = net.encode(torch.from_numpy(x * mask)).numpy()
    w, b = linear_start(z, labels, 0.05, seed)
    del z, mask
    seed_head(net, w, b, gain=2.1)
    net, log = train_joint(
        net, x, labels, None, None, cfg, faith=faith, fixed_steps=True
    )
    return net, cfg, count_transform, np.arange(d), log
