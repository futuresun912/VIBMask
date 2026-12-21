"""Compact CNAE gates initialized with complementary word statistics."""

import numpy as np
import torch
from scipy.stats import rankdata

from vibmask.optimized import Settings, train_joint
from vibmask.tables.cnae import _word_prior
from vibmask.tables.tabular import interpolate, seed_head, set_local
from vibmask.tables.words import WordVIB, count_transform


def fit_compact(raw, y, raw_val, yv, name, seed, *, faith=0.5, selectors=3):
    """Jointly train word gates on both partitions of the outer training set."""
    if name != "cnae":
        raise ValueError(name)
    torch.manual_seed(seed)
    x = count_transform(np.concatenate([raw, raw_val]))
    labels = np.concatenate([y, yv])
    d = x.shape[1]
    ranking, seen, w, bias = _word_prior(x > 0, labels, seed)
    # Each gate starts from a separate fold-local view. The first discounts
    # long documents. The next two use logit spread and the top-two gap.
    sorted_weights = np.sort(w, axis=0)
    gap = sorted_weights[-1] - sorted_weights[-2]
    spread = w.std(0)
    priority = interpolate(
        [ranking, rankdata(spread) / d, rankdata(gap) / d], selectors
    )
    model = WordVIB(d, len(bias))
    set_local(
        model, -0.43 + 0.76 * priority, 1.07 * seen[None].repeat(selectors, axis=0)
    )
    seed_head(model, w, 0.5 * bias, gain=2.8)
    cfg = Settings(
        budget=min(7, int(0.3867 * d)),
        text_fraction=0.67,
        stable_ties=True,
        seed=seed,
        steps=24,
        every=24,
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
