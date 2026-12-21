"""Calibrate a learned one-direction selector with fit-only change-point evidence.

The functions here see training matrices and training labels. They have no
dataset names, control indices, ground-truth supports or data-generating model.
"""

from copy import deepcopy

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from torch import nn

from vibmask.lowdim.calibration import lowdim_refit, regular_head, shrink_selector
from vibmask.lowdim.synthetic import fit_lowdim
from vibmask.model import Selector
from vibmask.optimized import LocalVIB, measure, predict


@torch.no_grad()
def _retarget(model, j, center):
    for selector in model.selectors:
        first = selector.net[0]
        first.bias[0].copy_(-first.weight[0, j] * float(center))


def _change_posterior(u, ll_difference, prior_std):
    """Integrate a Gaussian prior over intervals between consecutive fit values."""
    order = np.argsort(u)
    edges = ndtr(u[order] / prior_std)
    bounds = np.r_[0, edges, 1]
    log_ratio = np.r_[0, np.cumsum(ll_difference[order])]
    mass = np.diff(bounds) * np.exp(log_ratio - log_ratio.max())
    mass /= mass.sum()
    cdf = np.r_[0.0, np.cumsum(mass)]

    def quantile(q):
        i = np.searchsorted(cdf, q, side="right") - 1
        w = (q - cdf[i]) / mass[i]
        return float(prior_std * ndtri((1 - w) * bounds[i] + w * bounds[i + 1]))

    return [quantile(q) for q in (0.1, 0.5, 0.9)]


@torch.no_grad()
def update_location(model, cfg, x, y, pairs, anchor):
    """Use one masked predictor trained away from the transition, then calibrate.

    No permanent second predictor is introduced. Counterfactual scores are used
    during fitting only. The proposed test rule remains a smooth tanh selector
    followed by the existing exact majority vote and budget cap.
    """
    j, c, sd = anchor
    n, d = x.shape
    tau = sd / np.sqrt(n * d)
    distance = x[:, j].astype(float) - c
    near = np.abs(distance) <= 6.0 * tau
    far = ~near
    if near.sum() < 5 or min(np.bincount(y[far], minlength=2)) < 5:
        return c, sd, {"status": "too_few"}
    _, mask = predict(model, x[far], cfg)
    # The held-out transition rows do not enter this auxiliary readout fit.
    # The masks, pairing directions and rough centers came from VIB training.
    net, _ = regular_head(x[far] * mask, y[far], pairs, anchor)
    net.to(cfg.device)
    losses = []
    for side in (-1.0, 1.0):
        shifted = x[near].copy()
        shifted[:, j] = c + side * max(6.0 * tau, 2.0 * sd / np.sqrt(far.sum()))
        t = torch.as_tensor(shifted, dtype=torch.float32, device=cfg.device)
        local = model.project(t, model.selector_logits(t), cfg)
        if not (local[:, j] > 0).all():
            return c, sd, {"status": "missing_direction"}
        logits = net(t * local)
        labels = torch.as_tensor(y[near], device=cfg.device, dtype=torch.long)
        log_p = (
            nn.functional.log_softmax(logits, dim=1)
            .gather(1, labels[:, None])
            .flatten()
        )
        losses.append(log_p.double().cpu().numpy())
    ll_delta = (losses[0] - losses[1]).clip(-5, 5)
    qlo, qmid, qhi = _change_posterior(distance[near], ll_delta, tau)
    center = c + qmid
    _retarget(model, j, center)
    width = max(2 * tau, (qhi - qlo) * 0.5)
    return (
        center,
        width * np.sqrt(n),
        {
            "status": "fit",
            "near": int(near.sum()),
            "prior_mean": c,
            "prior_std": float(tau),
            "location": center,
            "q10": c + qlo,
            "q90": c + qhi,
            "width": float(width),
        },
    )


def _score(model, x, y, cfg):
    p, m = predict(model, x, cfg)
    return measure(y, p, m)


def paired_refit(joint, cfg, stats, x, y, fit, val):
    """Keep an uncalibrated fallback trained from the same joint checkpoint."""
    v4, _, v4log, _ = lowdim_refit(joint, cfg, stats, x, y, fit, val)
    xf, yf, xv, yv = x[fit], y[fit], x[val], y[val]
    proposal = shrink_selector(joint, xf, stats)
    if proposal is None:
        # A single change point is inappropriate without strong selector consensus.
        return (
            v4,
            {
                "accepted": False,
                "status": "no_consensus",
                "candidate": v4log["candidate"],
            },
            v4,
            v4log,
        )
    trial, j, c, sd = proposal
    pairs = stats["pairs"]
    center, width_scale, location = update_location(
        trial, cfg, xf, yf, pairs, (j, c, sd)
    )
    base_score = _score(v4, xv, yv, cfg)
    _, m = predict(trial, xf, cfg)
    z = xf * m
    network, _ = regular_head(z, yf, pairs, (j, center, width_scale))
    candidates = [network, v4.predictor]
    scores = []
    for head in candidates:
        trial.predictor = head.to(cfg.device)
        scores.append(_score(trial, xv, yv, cfg))
    # Use a small tie margin so isolated deviance fluctuations seldom replace
    # the newly calibrated fit. The fallback never consults test examples.
    best = 0
    for h, score in enumerate(scores):
        if score["nll"] < scores[best]["nll"] - 0.003:
            best = h
    trial.predictor = candidates[best].to(cfg.device)
    take = bool(
        scores[best]["nll"] <= base_score["nll"] + 0.06
        and scores[best]["acc"] >= base_score["acc"] - 2.0
        and scores[best]["mean_k"] <= base_score["mean_k"] + 0.05
    )
    code = 5 if take and best == 0 else v4log["candidate"]
    summary = {
        "accepted": take,
        "status": location["status"],
        "candidate": code,
        "direction": j,
        "location": location,
        "v4_score": base_score,
        "alternatives": scores,
        "choice": best,
    }
    return trial if take else v4, summary, v4, v4log


def guarded_refit(joint, cfg, stats, x, y, fit, val):
    proposed, log, v4, report = paired_refit(joint, cfg, stats, x, y, fit, val)
    log.update(static_guard=False)
    if any(row["direction"] is not None for row in stats["init"]):
        return proposed, log, v4, report
    _, m = predict(proposed, x[fit], cfg)
    patterns, n = np.unique(m, axis=0, return_counts=True)
    mode = patterns[n.argmax()]
    support = n.max() / len(fit)
    if support < 0.85 or not 0 < mode.sum() <= cfg.budget:
        return proposed, log, v4, report
    # Prune residual routes only when the three learned selectors did not find
    # a switching direction and the fit masks strongly agree. Readout unchanged.
    trial = deepcopy(proposed)
    with torch.no_grad():
        trial.local.zero_()
        for s in trial.selectors:
            s.net[0].weight.zero_()
            s.net[-1].weight.zero_()
            s.net[-1].bias.copy_(
                torch.as_tensor(mode, dtype=torch.float32, device=cfg.device)
            )
    current = measure(y[val], *predict(proposed, x[val], cfg))
    validation = measure(y[val], *predict(trial, x[val], cfg))
    take = bool(
        validation["nll"] <= current["nll"] + 0.02
        and validation["acc"] >= current["acc"] - 1.0
        and validation["mean_k"] <= current["mean_k"] + 0.01
    )
    log.update(
        static_guard=take,
        mode_fraction=float(support),
        original_validation=current,
        restricted_validation=validation,
    )
    return trial if take else proposed, log, v4, report


def fit_synthetic(x, y, seed=0, budget=5, *, selectors=3, gamma=0.006):
    """Fit from training observations alone. The final outputs contain the split."""
    model, cfg, stats, fit, val = fit_lowdim(
        x, y, seed=seed, budget=budget, selectors=selectors, gamma=gamma
    )
    final, log, _, _ = guarded_refit(model, cfg, stats, x, y, fit, val)
    return final, cfg, {"training": stats, "refit": log}, fit, val


@torch.no_grad()
def certify(model, cfg):
    """Find a sufficient first read, empty or a singleton, from trained weights.

    For the one-coordinate case reject networks with >1 active hidden unit
    per selector. Each output is then monotone or constant on the real line.
    Split at a common point. A componentwise range bound on either half-line
    also bounds the coordinatewise median, including in the case of ties.
    """
    if (
        type(model) is not LocalVIB
        or model.training
        or model.gate_type != "gaussian_clip"
        or cfg.text_fraction
        or torch.device(cfg.device).type != "cpu"
        or model.scale.dtype != torch.float32
        or model.scale.device.type != "cpu"
        or any(
            p.dtype != torch.float32 or p.device.type != "cpu"
            for p in model.parameters()
        )
    ):
        return None
    if torch.count_nonzero(model.local) or torch.count_nonzero(model._selector_prior):
        return None
    if not torch.isfinite(model.scale).all() or (model.scale <= 0).any():
        return None
    if len(model.selectors) != 3 or not 1 <= cfg.budget <= model.scale.numel():
        return None
    used = set()
    pieces = []
    points = []
    for selector in model.selectors:
        if type(selector) is not Selector or type(selector.net) is not nn.Sequential:
            return None
        if len(selector.net) != 3 or [type(m) for m in selector.net] != [
            nn.Linear,
            nn.Tanh,
            nn.Linear,
        ]:
            return None
        first, _, last = selector.net
        if any(not torch.isfinite(p).all() for p in selector.parameters()):
            return None
        used.update(first.weight.nonzero()[:, 1].tolist())
        active = last.weight.any(dim=0).nonzero().flatten().tolist()
        if len(used) > 1 or len(active) > 1:
            return None
        bias = last.bias.double().cpu().numpy()
        if not active:
            pieces.append((0.0, 0.0, np.zeros_like(bias), bias))
            continue
        k = active[0]
        slope = 0.0
        if used:
            j = next(iter(used))
            slope = float(first.weight[k, j]) / float(model.scale[j])
        intercept = float(first.bias[k])
        if slope:
            points.append(-intercept / slope)
        pieces.append(
            (slope, intercept, last.weight[:, k].double().cpu().numpy(), bias)
        )
    if not used:
        return ()
    j = next(iter(used))
    split = float(np.median(points)) if points else 0.0
    # Pad margins. These are analytic bounds for the trained real-valued
    # recurrence, not an IEEE directed-rounding proof.
    for direction in (-1.0, 1.0):
        lows = []
        highs = []
        for s, t, a, b in pieces:
            at_split = b + a * np.tanh(s * split + t)
            at_inf = b + a * (np.sign(direction * s) if s else np.tanh(t))
            lows.append(np.minimum(at_split, at_inf))
            highs.append(np.maximum(at_split, at_inf))
        lower = np.median(lows, 0)[j] - 1.0e-6
        upper = np.median(highs, 0) + 1.0e-6
        if not np.isfinite(upper).all() or not np.isfinite(lower) or lower < 0.5:
            return None
        challengers = upper >= lower
        challengers[j] = False
        if int(challengers.sum()) >= cfg.budget:
            return None
    return (j,)


@torch.no_grad()
def read_selected(model, cfg, n, read_rows, *, reuse_static=True):
    """Two-stage evaluation. The callback reads requested (row, column) pairs only.

    Requires a pure callback returning one float32 vector and a fixed eval model.
    With a constant certificate, equal-size zero batches share their projection.
    Set reuse_static=False to benchmark the original per-batch implementation.
    """
    first = certify(model, cfg)
    if first is None:
        raise ValueError("No replay certificate")
    if not isinstance(n, int) or n < 1:
        raise ValueError("Expected a positive batch size")
    d = model.scale.numel()
    z = np.zeros((n, d), np.float32)
    read = np.zeros_like(z, dtype=bool)

    def collect(rows, cols):
        if len(rows):
            vals = np.asarray(read_rows(rows, cols), dtype=np.float32)
            if vals.shape != rows.shape or not np.isfinite(vals).all():
                raise ValueError("Invalid feature response")
            z[rows, cols] = vals
            read[rows, cols] = True

    if first:
        collect(np.arange(n), np.full(n, first[0]))
    masks = []
    for x in torch.from_numpy(z).split(128):
        # A constant certificate leaves z entirely zero until collect() below.
        # Keep the final partial batch separate to preserve kernel shapes.
        if reuse_static and not first and masks and len(x) == len(masks[0]):
            masks.append(masks[0])
        else:
            masks.append(model.project(x, model.selector_logits(x), cfg).bool().numpy())
    m = np.vstack(masks)
    if np.any(read & ~m):
        raise RuntimeError("A routing input was not selected")
    collect(*np.nonzero(m & ~read))
    # All gate inputs are already known after the first request. Skip the
    # redundant second gate pass and classify the zero-filled support directly.
    if not np.array_equal(read, m) or (m.sum(1) > cfg.budget).any():
        raise RuntimeError("Read set differs from the certified support")
    logits = [model.classify(chunk) for chunk in torch.from_numpy(z).split(128)]
    return torch.cat(logits).softmax(1).numpy(), m.astype("u1")
