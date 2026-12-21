"""Optional post-training regularization for the low-dimensional neural model.

There is no task name, coordinate ID, test example, true mask or population
threshold argument here. Precondition: a jointly trained fit_lowdim model.
"""

from copy import deepcopy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from ..optimized import measure, predict
from .refit import design, validation_refit
from .synthetic import fit_lowdim


@torch.no_grad()
def shrink_selector(model, x, stats):
    """Post-prune dominant one-direction tanh selectors on comparable features.

    Estimate the shared location using the fit set only. Require all three
    selectors to agree on the learned direction and the retained hidden unit
    to dominate that direction. If those assumptions fail, retain the initial model.
    """
    directions = [a["direction"] for a in stats["init"]]
    j = directions[0]
    if j is None or len(set(directions)) != 1:
        return None
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(0)
    if sd.min() <= 0 or sd.max() > 1.25 * sd.min():
        return None
    means = x.mean(0)
    if np.ptp(means) > 6 * sd.mean() / np.sqrt(len(x)):
        return None
    c = float(means.mean())
    proposal = deepcopy(model)
    proposal.local.zero_()
    for s in proposal.selectors:
        a, b = s.net[0], s.net[2]
        gain = a.weight[0, j].item()
        # The first hidden node was initialized from the contrast of
        # conditional moments. Its trained weights must still support this.
        if gain < 4 or gain < 0.98 * a.weight[0].norm().item():
            return None
        coef = b.weight[:, 0].clone()
        switch = coef.abs() > (b.bias - 0.5).abs()
        if not switch.any() or switch[j] or b.bias[j] <= 0.5:
            return None
        a.weight.zero_()
        a.bias.zero_()
        a.weight[0, j] = gain
        a.bias[0] = -gain * c
        b.weight.zero_()
        b.weight[switch, 0] = coef[switch]
        # A smooth transition crossing the vote level at the fitted center.
        b.bias[switch] = 0.5
    return proposal, j, c, float(sd[j])


def _restrictions(features, y, families):
    """Wald screening and tying in the output layer. A heuristic, not inference."""
    probe = LogisticRegression(C=5.0, tol=1e-7, max_iter=800).fit(features, y)
    p = probe.predict_proba(features)[:, 1]
    aug = np.column_stack([features, np.ones(len(y))])
    gram = (aug.T * (p * (1 - p))) @ aug
    gram[:-1, :-1] += 0.2 * np.eye(features.shape[1])
    cov = np.linalg.inv(gram)[:-1, :-1]
    b = probe.coef_[0]
    keep = np.flatnonzero(abs(b) > 2.5 * np.sqrt(np.diag(cov)))
    if not keep.size:
        keep = [np.argmax(abs(b))]
    groups = []
    for i in keep:

        def similar(h, i=i):
            se = np.sqrt(cov[i, i] + cov[h, h] - 2 * cov[i, h])
            return families[i] == families[h] and abs(b[i] - b[h]) < 2 * se

        for group in groups:
            if all(similar(h) for h in group):
                group.append(i)
                break
        else:
            groups.append([i])
    tie = np.zeros((features.shape[1], len(groups)))
    for k, group in enumerate(groups):
        tie[group, k] = 1.0
    return tie


def regular_head(z, y, pairs, anchor):
    """Fit a regularized, tied readout of an ordinary shared ReLU MLP.

    Expanded basis follows refit.design. A clipped hinge function of the
    inferred routing coordinate, if any, is formed from *masked* inputs only.
    """
    d = z.shape[1]
    base, v, grid, n = design(z, pairs, 1)
    feat = [base[:, : 4 * d], base[:, 5 * d :]]
    families = list(np.repeat(np.arange(4), d)) + [4] * len(pairs)
    if anchor is not None:
        j, center, sd = anchor
        width = max(sd / np.sqrt(len(y)), 1e-4)
        feat.append(np.clip((z[:, j].astype(float) - center) / width, -1, 1))
        families.append(5)
    features = np.column_stack(feat)
    tie = _restrictions(features, y, families)
    clf = LogisticRegression(C=5, tol=1e-8, max_iter=800).fit(features @ tie, y)
    coef = tie @ clf.coef_[0]
    intercept = clf.intercept_[0]
    rows, biases, vals = [], [], []

    def add(w, b, a):
        if a != 0:
            rows.append(w)
            biases.append(b)
            vals.append(a)

    for i, r in enumerate(v):
        for sign in (-1, 1):
            if i < d:
                add(sign * r, 0.0, sign * coef[i] + coef[d + i])
                q = coef[2 * d + i] + sign * coef[3 * d + i]
            else:
                q = 0.5 * coef[4 * d + (i - d) // 2] * (1 if (i - d) % 2 == 0 else -1)
            if q:
                for h in range(n):
                    add(sign * r, -(h + 0.5) * grid, 2 * grid * q)
    if anchor is not None:
        add(v[j], width - center, coef[-1] / width)
        add(v[j], -width - center, -coef[-1] / width)
        intercept -= coef[-1]
    if not rows:
        rows, biases, vals = [v[0]], [0.0], [0.0]
    net = nn.Sequential(nn.Linear(d, len(vals)), nn.ReLU(), nn.Linear(len(vals), 2))
    with torch.no_grad():
        net[0].weight.copy_(torch.as_tensor(np.array(rows)))
        net[0].bias.copy_(torch.tensor(biases))
        net[2].weight.copy_(torch.as_tensor(np.outer([-0.5, 0.5], vals)))
        net[2].bias.copy_(torch.tensor([-intercept / 2, intercept / 2]))
        logits = net(torch.as_tensor(z[:128], dtype=torch.float32))
        np.testing.assert_allclose(
            (logits[:, 1] - logits[:, 0]).numpy(),
            clf.decision_function(features[:128] @ tie),
            rtol=1e-4,
            atol=3e-4,
        )
    return net, int(tie.shape[1])


def lowdim_refit(model, cfg, stats, x, y, fit, val):
    """Fit-only selector projection and inner-validation predictor selection."""
    xfit, yfit, xv, yv = x[fit], y[fit], x[val], y[val]
    pairs = stats["pairs"]
    base, log = validation_refit(deepcopy(model), cfg, xfit, yfit, xv, yv, pairs)
    proposal = shrink_selector(model, xfit, stats)
    if proposal:
        candidate, *anchor = proposal
        candidate, trial = validation_refit(candidate, cfg, xfit, yfit, xv, yv, pairs)
    else:
        candidate, anchor, trial = deepcopy(base), None, deepcopy(log)
    _, m = predict(candidate, xfit, cfg)
    refit, ngroup = regular_head(xfit * m, yfit, pairs, anchor)
    prev = candidate.predictor
    candidate.predictor = refit.to(cfg.device)
    pnew, mnew = predict(candidate, xv, cfg)
    trial["inner"].append(measure(yv, pnew, mnew))
    best = min(
        [trial["candidate"], len(trial["inner"]) - 1],
        key=lambda i: trial["inner"][i]["nll"],
    )
    trial["candidate"] = best
    if best != len(trial["inner"]) - 1:
        candidate.predictor = prev
    # Prefer the pruned selector unless inner NLL deteriorates beyond a
    # small tolerance or inner accuracy loses more than one percentage point.
    b, c = log["inner"][log["candidate"]], trial["inner"][best]
    take = bool(c["nll"] <= b["nll"] + 0.005 and c["acc"] >= b["acc"] - 1.0)
    result = {
        "base": log,
        "trial": trial,
        "anchor": anchor,
        "groups": ngroup,
        "take": take,
        "projected": take and anchor is not None,
        "candidate": best if take else log["candidate"],
    }
    return (candidate if take else base), cfg, result, base


def fit_refined(x, y, seed=0, **kwargs):
    """Standalone entry point. Input is the outer training sample only."""
    model, cfg, stats, fit, val = fit_lowdim(x, y, seed=seed, **kwargs)
    final, cfg, log, _ = lowdim_refit(model, cfg, stats, x, y, fit, val)
    return final, cfg, {"training": stats, "refit": log}, fit, val
