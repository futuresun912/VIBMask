"""Local CNAE-9 gates, raw incidence for margins and length-corrected evidence."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from sklearn.svm import LinearSVC

from vibmask.optimized import Settings, train_joint
from vibmask.tables.tabular import linear_start, seed_head
from vibmask.tables.words import WordVIB, count_transform

from .tabular import interpolate, set_local


def _design(terms, scale):
    """Balance document lengths in the initialization solve only."""
    values = terms.multiply(scale).tocsr()
    norm = np.sqrt(values.multiply(values).sum(axis=1).A).clip(min=1e-6)
    return values.multiply(3.0 / norm).tocsr()


def _word_prior(presence, labels, seed):
    """Fold class-vs-complement evidence and margins into one affine map."""
    n, d = presence.shape
    counts = np.bincount(labels)
    terms = csr_matrix(presence, dtype=np.float64)
    df = terms.sum(axis=0).A1
    observed = df > 0
    if not observed.any():
        raise ValueError("CNAE initialization requires nonempty training documents.")
    idf = 1.0 + np.log((n + 1) / (df + 1))
    idf /= idf[observed].mean()
    # Shared reference for the intercept and the overall coefficient scale.
    scale = idf**1.5
    base, bias = linear_start(_design(terms, scale), labels, 0.08, seed)
    base = base * scale

    # Discount occurrences in long documents then restore each term's total
    # frequency, so rare terms still receive appropriate additive smoothing.
    membership = np.eye(len(counts))[labels].T
    hits = membership @ terms
    length = terms.getnnz(axis=1)
    weight = 1.0 / (1.0 + 0.4 * np.maximum(0, length - 1))
    adjusted = (membership * weight) @ terms
    adjusted *= df / adjusted.sum(axis=0).clip(min=1e-12)
    alpha = 0.05
    complement = np.maximum(0.0, df - adjusted)
    ratio = np.log((adjusted + alpha) / (complement + alpha))
    # Magnitude changes the regularization of each word separately for
    # each class. The margin solver learns the sign. No solver is exported.
    raw_ratio = np.log((hits + alpha) / (df - hits + alpha))
    margins = np.empty_like(base)
    for j in range(len(counts)):
        term_scale = idf * (np.abs(raw_ratio[j]) + 0.2)
        fit = LinearSVC(C=0.08, dual=True, random_state=seed, max_iter=1800, tol=0.0005)
        fit.fit(_design(terms, term_scale), labels == j)
        margins[j] = fit.coef_[0] * term_scale
    # Keep the V5 gate prior independent of this change to the readout.
    discounted = np.empty_like(base)
    for j in range(len(counts)):
        scale = idf * (np.abs(ratio[j]) + 0.2)
        fit = LinearSVC(C=0.08, dual=True, random_state=seed, max_iter=1800, tol=0.0005)
        fit.fit(_design(terms, scale), labels == j)
        discounted[j] = fit.coef_[0] * scale
    rank = rankdata(discounted.std(axis=0)) / d
    margins *= base.std() / max(margins.std(), 1e-12)
    # Amplify the change relative to the shared margin. The final contrast
    # also discounts terms missing from many same-class documents.
    contrast = ratio - np.log(counts[:, None] - hits + alpha)
    coef = margins + 0.25 * (margins - base) + 0.08 * contrast
    coef -= coef.mean(axis=0)
    coef[:, ~observed] = 0
    return rank, observed, coef.astype("f"), bias - bias.mean()


def fit_cnae(
    raw,
    y,
    raw_val,
    yv,
    name,
    seed,
    *,
    faith=0.5,
    selectors=3,
):
    """Refit on both partitions of the outer training set at a fixed step count."""
    if name != "cnae":
        raise ValueError(name)
    torch.manual_seed(seed)
    x = count_transform(np.concatenate([raw, raw_val]))
    labels = np.concatenate([y, yv])
    d = x.shape[1]
    rank, observed, w, bias = _word_prior(x > 0, labels, seed)
    model = WordVIB(d, len(bias))
    response = interpolate([1.05, 1.07, 1.09], selectors)
    set_local(
        model,
        np.tile(-0.43 + 0.76 * rank, (selectors, 1)),
        response[:, None] * observed,
    )
    seed_head(model, w, bias, gain=2.8)
    cfg = Settings(
        budget=min(10, int(0.3867 * d)),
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
        model,
        x,
        labels,
        None,
        None,
        cfg,
        faith=faith,
        fixed_steps=True,
    )
    return model, cfg, count_transform, np.arange(d), log
