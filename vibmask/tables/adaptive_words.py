"""CNAE-9 gates that keep local count evidence in both scoring and prediction."""

import numpy as np
import torch

from vibmask.optimized import Settings, train_joint
from vibmask.tables.cnae import _word_prior
from vibmask.tables.tabular import interpolate, seed_head, set_local
from vibmask.tables.words import WordVIB, count_transform


def fit_adaptive_words(
    raw, y, raw_val, yv, name, seed, *, faith=0.5, selectors=3, positive_prior=False
):
    """Jointly train word gates on both partitions of the outer training set."""
    if name != "cnae":
        raise ValueError(name)
    torch.manual_seed(seed)
    x = count_transform(np.concatenate([raw, raw_val]))
    labels = np.concatenate([y, yv])
    d = x.shape[1]
    ranking, seen, w, bias = _word_prior(x > 0, labels, seed)
    if positive_prior:
        # Short documents often have a single class-specific term. Discount
        # negative class votes after matching the two margin scales.
        positive = np.maximum(w, 0)
        positive -= positive.mean(0)
        positive *= w.std() / max(positive.std(), 1e-8)
        w = 0.7 * w + 0.3 * positive
        bias = 0.4 * bias
    # Start at a shared document-length-discounted prior at count one.
    # For a seen word the middle gate adds 1.07 * 0.06 * log(count).
    # This is ~0.32 log(count) in units of the initial priority range.
    slopes = interpolate([0.88, 1.07, 1.26], selectors)[:, None]
    offsets = 0.92 + 0.20 * ranking - slopes
    model = WordVIB(d, len(bias))
    set_local(model, offsets, slopes * seen)
    # count_transform already computes 1 + log(count) on active terms.
    # Retain this value rather than clipping it to binary support.
    model.tf.fill_(1.0)
    seed_head(model, w, bias, gain=2.8)
    cfg = Settings(
        budget=min(7, int(0.3867 * d)),
        text_fraction=0.67,
        stable_ties=True,
        seed=seed,
        steps=16,
        every=16,
        warm=6,
        batch=32,
        lr_selector=0.0003,
        lr_predictor=0.00025,
        hard_weight=0.85,
    )
    model, log = train_joint(
        model, x, labels, None, None, cfg, faith=faith, fixed_steps=True
    )
    return model, cfg, count_transform, np.arange(d), log
