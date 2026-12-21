"""Robust majority of coordinatewise gates in the original input space."""

from dataclasses import asdict, replace

import numpy as np
import torch
from scipy.stats import rankdata

from ..optimized import Settings, predict, train_joint
from .highdim import PRESET, WideVIB, dual, normalize, setup
from .tabular import interpolate, seed_head, set_local

RECIPES = {
    "colon": (0.06, 1.65, True, True, 64),
    "prostate": (0.18, 1.0, False, False, 128),
    "lung": (0.66, 1.0, False, False, 403),
    "tox": (0.66, 0.55, True, True, 438),
}


SETTINGS = {"colon": (0.25, 24.0), "lung": (-0.25, 8.0)}


def prior_views(data, y, name):
    z, prep, r, w = setup(data, y, name)
    mix, power, scale, center, cap = RECIPES[name]
    plan = replace(
        PRESET[name],
        center=center,
        mix=mix,
        local=power,
        k=min(cap, int(0.3867 * z.shape[1])),
    )
    denom = z.std(0).clip(0.2) if scale else np.ones(z.shape[1])
    amp = np.log1p(abs(z) / denom)
    # A bounded response for the outlier-resistant view.
    robust = np.tanh(z / denom)
    weights, _ = dual(robust, y, 0.12)
    alt = rankdata(np.linalg.norm(weights, axis=1))
    cls = range(int(y.max()) + 1)
    centroids = np.asarray([robust[y == c].mean(0) for c in cls])
    sep = rankdata(np.linalg.norm(centroids - centroids.mean(0), axis=0))
    base = mix * r + (1 - mix) * w
    clipped = mix * sep + (1 - mix) * alt
    return z, prep, plan, denom, amp.mean(0), np.stack([base, r, w, clipped])


def members(plan, typical, ranks, family="contrast", amplitude=1.0):
    base, r, w, clipped = ranks
    if family == "one":
        priorities = [base]
    elif family == "contrast":
        priorities = [r, base, clipped]
    elif family == "independent":
        priorities = [r, w, clipped]
    elif family == "mild":
        priorities = [0.5 * (base + r), base, 0.5 * (base + clipped)]
    elif family == "coefficient":
        priorities = [w, base, clipped]
    else:
        raise ValueError(family)
    bias = []
    response = []
    for j, s in enumerate(priorities):
        order = rankdata(-s) - 0.5
        slope = amplitude * plan.local
        offset = -np.log1p(order / plan.k) - 0.5 * slope * (typical - typical.mean())
        bias.append(offset)
        response.append(slope)
    return np.asarray(bias), np.array(response)


def init_weights(z, mask, plan, y, name):
    exponent, ridge = SETTINGS.get(name, (0.0, plan.ridge))
    normalized = normalize(np.asarray(z * mask, dtype="f"), plan)
    scaling = (0.15 + mask.mean(0)) ** exponent
    w, b = dual(normalized * scaling, y, ridge)
    return normalized, w * scaling[:, None], b


# family, amplitude multiplier, saturation, chosen on development folds 35–36
PROFILES = {
    "colon": ("mild", 1.2, 2.0),
    "lung": ("contrast", 0.28, 2.0),
    "prostate": ("coefficient", 1.5, 2.0),
    "tox": ("coefficient", 1.0, 1.0),
}


def fit_wide(
    raw,
    y,
    raw_val,
    yv,
    name,
    seed,
    *,
    selectors=3,
    faith=0.5,
    gamma=0.001,
    bounded=True,
    exchange=None,
):
    torch.manual_seed(seed)
    raw = np.concatenate((raw, raw_val))
    y = np.concatenate((y, yv))
    emphasis = None
    calibration = {}
    if exchange == "adaptive":
        from .adaptive import adapt

        weight, emphasis, losses = adapt(raw, y, name, seed, selectors)
        calibration.update(paired_weight=weight, inner_nll=losses)
    z, prep, plan, denom, typical, ranks = prior_views(raw, y, name)
    if exchange is None:
        family, gain, saturation = PROFILES[name]
        if not bounded:
            saturation = 0.0
        plan = replace(plan, saturation=saturation)
        offsets, slopes = members(plan, typical, ranks, family, gain)
        amp = np.log1p(abs(z) / denom)
        amp = amp / (1 + saturation * amp)
        # Preserve average gate response while varying the local derivatives.
        delta = slopes * np.array([-0.18, 0, 0.18])
        offsets = interpolate(offsets - delta[:, None] * amp.mean(0), selectors)
        slopes = interpolate(slopes + delta, selectors)

        slopes = slopes[:, None]
    else:
        from .exchange import EXCHANGE, calibrated

        family, saturation, gain = EXCHANGE[name]
        plan = replace(plan, saturation=saturation)
        offsets, slopes, amp, utility = calibrated(
            z,
            y,
            seed,
            plan,
            denom,
            ranks,
            (family, gain),
            selectors,
            uniform=exchange == "uniform",
        )

        if exchange == "adaptive":
            # Preserve the mean gate scores when interpolating derivatives.
            blended = weight * slopes + (1 - weight) * slopes.mean(1, keepdims=True)
            offsets += (slopes - blended) * amp.mean(0)
            slopes = blended

    def transform(x):
        return np.ascontiguousarray(prep(x), dtype="f")

    x = transform(raw)
    net = WideVIB(z.shape[1], int(y.max()) + 1, plan)
    net.scale.copy_(torch.as_tensor(denom))
    cfg = Settings(
        budget=plan.k,
        seed=seed,
        steps=20,
        batch=32,
        every=20,
        warm=5,
        beta=0.00022,
        gamma=gamma,
        lr_selector=0.00032,
        lr_predictor=0.000075,
        hard_weight=0.88,
        weight_decay=0.001,
        stable_ties=True,
    )
    s = np.partition(
        offsets[:, None, :] + slopes[:, None, :] * amp, (selectors - 1) // 2, axis=0
    )[(selectors - 1) // 2]
    q = np.quantile(np.partition(-s, plan.k - 1, axis=1)[:, plan.k - 1], 0.98)
    set_local(net, 0.72 + 0.5 * (q + offsets), 0.5 * slopes)

    def seed_readout():
        _, m = predict(net, x, cfg)
        a, w, b = init_weights(x, m, plan, y, name)
        gain = min(30.0, 1.8 / max(0.04, (a @ w + b).std(1).mean()))
        seed_head(net, w.T, b, gain)

    boundary = None
    if exchange in ("paired", "adaptive"):
        from .exchange import BoundaryLoss

        boundary = BoundaryLoss(s, utility, plan.k, emphasis=emphasis)
    seed_readout()
    net, log = train_joint(
        net,
        x,
        y,
        None,
        None,
        cfg,
        faith=faith,
        fixed_steps=True,
        exchange_loss=boundary,
    )
    if exchange is not None:
        with torch.no_grad():
            net.local.clamp_(min=0)
    # Use the same deterministic refit for all numeric profiles and all K.
    seed_readout()
    log["history"][0].update(
        plan=asdict(plan),
        family=family,
        slope_factor=gain,
        readout_refit=True,
        **calibration,
    )
    return net, cfg, transform, np.arange(z.shape[1]), log
