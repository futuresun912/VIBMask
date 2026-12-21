"""Fold-local preparation and supervised warm starts for the eight real datasets."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

TEXT = {"relathe", "pcmac", "cnae"}
BIO = {"colon", "tox", "prostate", "lung"}


def folds(y, repeat):
    # Independent repeated stratified CV. Test indices never enter inner validation.
    for fold, (outer, test) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=2700 + repeat).split(y, y)
    ):
        seed = 8100 + repeat * 5 + fold
        train, val = train_test_split(
            outer, test_size=0.1, random_state=seed, stratify=y[outer]
        )
        yield seed, train, val, test


def linear_start(x, y, C, seed):
    lin = LinearSVC(
        C=C,
        class_weight="balanced",
        dual=True,
        random_state=seed,
        tol=0.001,
        max_iter=1800,
    )
    lin.fit(csr_matrix(x) if x.shape[1] > 700 and np.mean(x != 0) < 0.2 else x, y)
    w, b = lin.coef_.astype("f"), lin.intercept_.astype("f")
    if len(w) == 1:
        w, b = np.vstack([-w, w]), np.r_[-b, b]
    return w, b


@torch.no_grad()
def seed_head(model, w, b, gain):
    # For LeakyReLU a, (a(z)-a(-z))/1.01 = z. No external classifier at deployment.
    h = model.predictor.net[0]
    out = model.predictor.net[-1]
    c = len(w)
    h.weight[: 2 * c].copy_(torch.tensor(np.vstack([w, -w])))
    h.bias[: 2 * c].copy_(torch.tensor(np.r_[b, -b]))
    out.weight.zero_()
    out.bias.zero_()
    out.weight[:, : 2 * c].copy_(
        torch.cat([torch.eye(c), -torch.eye(c)], 1) * gain / 1.01
    )


class Offset(torch.nn.Module):
    """The gate's learned intercept. No dense cross-feature parameters."""

    def __init__(self, value):
        super().__init__()
        self.bias = torch.nn.Parameter(
            torch.as_tensor(value, dtype=torch.float32).clone()
        )

    def forward(self, x):
        return self.bias.expand_as(x)


@torch.no_grad()
def set_local(net, offsets, slopes):
    n, d = np.asarray(offsets).shape
    if n < 1 or d != net.input_dim:
        raise ValueError("Unexpected gate dimensions")
    slopes = np.array(slopes, dtype="f").reshape(n, -1)
    net.selectors = torch.nn.ModuleList(Offset(b) for b in offsets)
    net.local = torch.nn.Parameter(
        torch.as_tensor(np.broadcast_to(slopes, (n, d)).copy())[:, None, :]
    )
    net.num_selectors = n


def interpolate(views, k):
    """Interpolate three training priors on a common interval for the K study."""
    views = np.asarray(views)
    if k == 1:
        return views.mean(0, keepdims=True)
    t = np.linspace(0, 2, k).reshape((k,) + (1,) * (views.ndim - 1))
    return (
        views[1]
        + np.maximum(0, 1 - t) * (views[0] - views[1])
        + np.maximum(0, t - 1) * (views[2] - views[1])
    )
