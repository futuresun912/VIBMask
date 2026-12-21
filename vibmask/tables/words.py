"""Fold-local text initialization with a shared VIBMask network and sparse hard validation."""

import numpy as np
import torch
from scipy.special import log_softmax
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score
from torch.nn import functional as F

from ..optimized import LocalVIB, Settings, entropy_mi, predict, train_joint
from .tabular import interpolate, linear_start, seed_head, set_local


class WordVIB(LocalVIB):
    """Only selected word values enter length normalization in the prediction path."""

    def __init__(self, d, cls):
        super().__init__(d, cls, sel=(12,), pred=(48,), sigma=0.23)
        self.register_buffer("term_scale", torch.ones(d))
        self.register_buffer("tf", torch.tensor(0.0))
        self.normalize = cls == 2

    def selector_logits(self, x):
        # Restore a presence-like local signal while preserving a small count response.
        z = x.clamp(max=1.0) + 0.06 * (x - 1.0).relu()
        return super().selector_logits(z)

    def encode(self, z):
        # Counts are transformed coordinatewise, exclusively after masking.
        value = (z.clamp(max=1.0) + self.tf * (z - 1.0).relu()) * self.term_scale
        if self.normalize:
            value = 5.0 * F.normalize(value, dim=1, eps=1.0e-5)
        return value

    def classify(self, z):
        return self.predictor(self.encode(z))


def count_transform(x):
    # Both zero and one are fixed points of the input transform.
    return np.ascontiguousarray((x > 0) + np.log(np.maximum(x, 1.0)), dtype=np.float32)


def fit_binary(raw, y, raw_val, yv, name, seed, *, selectors=3, faith=0.5):
    if name not in ("pcmac", "relathe"):
        raise ValueError(name)
    torch.manual_seed(seed)
    n, d = raw.shape
    x, v = count_transform(raw), count_transform(raw_val)
    presence = (raw > 0).astype("f")
    df = presence.sum(0)
    if not np.any(df):
        raise ValueError("Training requires at least one term")
    idf = 1 + np.log((n + 1) / (1 + df))
    idf /= idf[df > 0].mean()
    cls = int(y.max()) + 1
    pr = np.stack(
        [(presence[y == i].sum(0) + 1) / ((y == i).sum() + 2) for i in range(cls)]
    )
    ratio = np.log(pr.max(0) / pr.min(0))
    ratio[df == 0] = 0
    ratio /= max(ratio.mean(), 1e-5)
    w, _ = linear_start(presence * idf, y, 0.15, seed)
    weight = rankdata(np.linalg.norm(w, axis=0)) / d
    freq = rankdata(ratio) / d
    # Disagree over the weight given to document evidence and repetitions.
    mix = interpolate([0.10, 0.35, 0.60], selectors)
    response = interpolate([0.88, 1.04, 1.20], selectors)
    prior = weight + mix[:, None] * (freq - weight)
    model = WordVIB(d, cls)
    set_local(model, -0.26 + 0.6 * prior + (1.04 - response[:, None]), response)
    cfg = Settings(
        budget=int(0.075 * d),
        text_fraction=0.49,
        seed=seed,
        steps=32,
        every=8,
        warm=6,
        batch=32,
        lr_selector=0.0002,
        lr_predictor=0.0004,
        hard_weight=0.85,
        stable_ties=True,
    )
    zm = torch.tensor(x * predict(model, x, cfg)[1])
    zv = torch.tensor(v * predict(model, v, cfg)[1])
    choices = [
        (1.0, 0.0, 0.0, 0.05),
        (0.75, 0.0, 0.35, 0.08),
        (0.7, 0.5, 0.0, 0.13),
        (0.7, 0.5, 0.35, 0.08),
        (0.5, 0.85, 0.0, 0.12),
    ]
    scores = []
    for a, b, tf, c in choices:
        weights = idf**a * (0.25 + ratio) ** b
        model.term_scale.copy_(torch.tensor(weights))
        model.tf.fill_(tf)
        w, intercept = linear_start(model.encode(zm).numpy(), y, c, seed)
        logits = 2.1 * (model.encode(zv).numpy() @ w.T + intercept)
        bacc = 100 * balanced_accuracy_score(yv, logits.argmax(1))
        nll = float(-log_softmax(logits, 1)[np.arange(len(yv)), yv].mean())
        scores.append(((bacc - 12 * nll, -nll), weights, tf, w, intercept))
    ix = max(range(len(scores)), key=lambda i: scores[i][0])
    _, weights, tf, w, intercept = scores[ix]
    model.term_scale.copy_(torch.tensor(weights))
    model.tf.fill_(tf)
    seed_head(model, w, intercept, 2.1)
    model, log = train_joint(model, x, y, v, yv, cfg, entropy_mi(x, y), faith=faith)
    log["history"][0].update(grid_index=ix, prior_mix=mix.tolist())
    return model, cfg, count_transform, np.arange(d), log
