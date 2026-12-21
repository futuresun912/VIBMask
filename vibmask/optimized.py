"""Paper-style VIBMask with train-only priors, joint training and hard validation."""

import copy
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, log_loss
from torch import nn

from .loss import bootstrap_weights, gaussian_cdf
from .model import VIBMask


def entropy_mi(x, y):
    """Vectorized equivalent of the five-bin natural-log H and MI from loss.py."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(0)
    sd = x.std(0)
    bins = sum((x >= mu + a * sd).astype(np.int16) for a in (-2, -1, 1, 2))
    bins[:, sd < 1e-12] = 0
    p = np.stack([(bins == j).mean(0) for j in range(5)])

    def ent(prob):
        return -(prob * np.log(prob.clip(min=1e-30))).sum(0)

    h = ent(p)
    cond = np.zeros_like(h)
    for lab in np.unique(y):
        ix = y == lab
        b = bins[ix]
        cond += ix.mean() * ent(np.stack([(b == j).mean(0) for j in range(5)]))
    return h, np.maximum(h - cond, 0.0)


def probability(mus, gate, sigma, hc_beta):
    if gate == "gaussian_clip":
        return gaussian_cdf(mus / sigma)
    if gate == "hard_concrete":
        return torch.sigmoid(mus - hc_beta * math.log(0.1 / 1.1))
    raise ValueError(gate)


def ranked_indices(scores, k, stable_ties=False):
    """Stable column order is invariant to the largest budget in this batch."""
    if stable_ties:
        return torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return scores.topk(k, 1).indices


def vote_median(mus):
    """Lower median, without allocating an index tensor for one or three votes."""
    if len(mus) == 1:
        return mus[0]
    if len(mus) == 3:
        a, b, c = mus.unbind()
        return torch.maximum(torch.minimum(a, b), torch.minimum(torch.maximum(a, b), c))
    return mus.median(0).values


def _stable_cpu(scores, valid, cap):
    """Keep the lowest original indices in a tie without sorting all columns."""
    keep = valid.numpy()
    values = scores.detach().numpy()
    k = cap if isinstance(cap, int) else cap.numpy()
    # Most rows already satisfy the budget. Only partition rows that overflow.
    for i in np.flatnonzero(keep.sum(1) > k):
        limit = k if isinstance(k, int) else int(k[i])
        if not limit:
            keep[i] = False
            continue
        idx = np.flatnonzero(keep[i])
        active = values[i, idx]
        threshold = np.partition(active, -limit)[-limit]
        keep[i, idx[active < threshold]] = False
        same = idx[active == threshold]
        needed = limit - np.count_nonzero(active > threshold)
        keep[i, same[needed:]] = False
    return valid.float()


def hard_budget(mus, cap, eligible=None, gate="gaussian_clip", *, stable_ties=False):
    """Strict majority for the 0.5 gate threshold, with projection only if over budget.
    The lower median is the score of the last selector needed to win a vote.
    """
    scores = vote_median(mus)
    valid = scores >= (0.5 if gate == "gaussian_clip" else 0.0)
    if eligible is not None:
        valid = valid & eligible
    if isinstance(cap, int):
        if cap < 0:
            raise ValueError("negative budget")
    elif cap.ndim != 1 or cap.shape[0] != scores.shape[0] or (cap < 0).any():
        raise ValueError("Need one nonnegative budget per row")
    if (
        stable_ties
        and scores.device.type == "cpu"
        and scores.dtype in (torch.float32, torch.float64)
        and scores.shape[1] >= 256
    ):
        return _stable_cpu(scores, valid, cap)
    scores = scores.masked_fill(~valid, -torch.inf)
    if isinstance(cap, int):
        k = min(cap, scores.shape[1])
        if k == scores.shape[1]:
            return valid.float()
        chosen = ranked_indices(scores, k, stable_ties)
        return torch.zeros_like(scores).scatter_(1, chosen, 1.0) * valid
    cap = cap.clamp(max=scores.shape[1])
    k = int(cap.max())
    chosen = ranked_indices(scores, k, stable_ties)
    keep = (torch.arange(k, device=scores.device)[None, :] < cap[:, None]).float()
    return torch.zeros_like(scores).scatter_(1, chosen, keep) * valid


@dataclass
class Settings:
    budget: int
    beta: float = 0.00025
    gamma: float = 0.001
    steps: int = 80
    lr_selector: float = 0.001
    lr_predictor: float = 0.001
    batch: int = 64
    every: int = 20
    selector_clip: float = 0.25  # Inert field kept to reload historical settings.
    warm: int = 0
    seed: int = 0
    text_fraction: float = 0.0
    balanced: bool = True
    hard_weight: float = 0.5
    grad_clip: float = 1.0
    weight_decay: float = 0.0001
    device: str = "cpu"
    legacy_text_rounding: bool = False
    stable_ties: bool = False


def active_budget(count, fraction, cap):
    """Exact decimal ceil(fraction * count), including integral boundaries."""
    value = Fraction(str(fraction)).limit_denominator(1000000)
    if not 0 <= value <= 1 or cap < 0:
        raise ValueError("Expected a nonnegative cap and a fraction in [0, 1]")
    a, b = value.numerator, value.denominator
    return ((count * a + b - 1) // b).clamp(max=cap)


class LocalVIB(VIBMask):
    """Adds a trainable diagonal ReLU pair and a fold-specific bias to each selector MLP."""

    def __init__(self, d, c, sel=(24,), pred=(64,), sigma=0.35, K=3, dropout=0.0):
        super().__init__(
            d,
            c,
            num_selectors=K,
            sel_hidden=sel,
            pred_hidden=pred,
            sigma=sigma,
            activation=nn.LeakyReLU,
            pred_dropout=dropout,
        )
        self.local = nn.Parameter(torch.zeros((K, 1, d)))
        self.register_buffer("scale", torch.ones(d))

    def predict(self, x, hard=True, *, cfg=None):
        if not hard or cfg is None:
            raise ValueError(
                "Use vibmask.optimized.predict(model, X, cfg) for budgeted inference."
            )
        return predict(self, x, cfg)

    def forward(self, x):
        if not self.training:
            raise ValueError(
                "Use vibmask.optimized.predict(model, X, cfg) for budgeted inference."
            )
        return super().forward(x)

    def selector_logits(self, x):
        z = x / self.scale
        return super().selector_logits(z) + self.local * z.abs().unsqueeze(0)

    def project(self, x, mus, cfg):
        if cfg.text_fraction:
            allowed = x != 0
            limit = active_budget(allowed.sum(1), cfg.text_fraction, cfg.budget)
            if cfg.legacy_text_rounding:
                limit = (
                    (allowed.sum(1) * cfg.text_fraction)
                    .ceil()
                    .long()
                    .clamp(max=cfg.budget)
                )
            return hard_budget(
                mus, limit, allowed, self.gate_type, stable_ties=cfg.stable_ties
            )
        return hard_budget(
            mus, cfg.budget, gate=self.gate_type, stable_ties=cfg.stable_ties
        )

    def classify(self, z):
        return self.predictor(z)


@torch.no_grad()
def predict(model, x, cfg, chunk=128, *, row_caps=None):
    """Return class probabilities and the exact mask entering the predictor.
    row_caps is optional. It can only reduce the fitted model's budget.
    """
    if row_caps is not None:
        row_caps = torch.as_tensor(row_caps, device=cfg.device)
        if (
            row_caps.shape != (len(x),)
            or row_caps.dtype
            not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or (row_caps < 0).any()
        ):
            raise ValueError("Need a nonnegative integer cap per row")
    offset = 0
    model.eval()
    masks = []
    logits = []
    for part in torch.as_tensor(x, dtype=torch.float32, device=cfg.device).split(chunk):
        mus = model.selector_logits(part)
        mask = model.project(part, mus, cfg)
        if row_caps is not None:
            caps = row_caps[offset : offset + len(part)].long().clamp(max=cfg.budget)
            mask = hard_budget(
                mus, caps, mask.bool(), model.gate_type, stable_ties=cfg.stable_ties
            )
            offset += len(part)
        masks.append(mask.cpu())
        logits.append(model.classify(part * mask).cpu())
    m = torch.cat(masks).numpy().astype(np.uint8)
    p = torch.cat(logits).softmax(1).cpu().numpy()
    if not (m.sum(1) <= cfg.budget).all():
        raise RuntimeError("Budget exceeded")
    return p, m


def measure(y, p, m):
    acc = (p.argmax(1) == y).mean() * 100.0
    bacc = balanced_accuracy_score(y, p.argmax(1)) * 100.0
    nll = log_loss(
        y,
        p.astype(float) / p.astype(float).sum(1, keepdims=True),
        labels=np.arange(p.shape[1]),
    )
    k = m.sum(1)
    prob = m.mean(0)
    return dict(
        acc=acc,
        bacc=bacc,
        nll=nll,
        mean_k=k.mean(),
        max_k=int(k.max()),
        p95_k=float(np.quantile(k, 0.95, method="higher")),
        empty_pct=100 * (k == 0).mean(),
        distinct=int(len(np.unique(np.packbits(m, axis=1), axis=0))),
        change_pct=100 * (2 * prob * (1 - prob)).mean(),
    )


def train_joint(
    model,
    fit_x,
    fit_y,
    val_x,
    val_y,
    cfg,
    stats=None,
    *,
    faith=0.0,
    fixed_steps=False,
    exchange_loss=None,
):
    """Never sees outer test data. Only the final deployed binary path selects checkpoints."""
    if not math.isfinite(faith) or faith < 0:
        raise ValueError("faith must be finite and nonnegative")
    torch.manual_seed(cfg.seed)
    device = cfg.device
    model.to(device)
    h, mi = entropy_mi(fit_x, fit_y) if stats is None else stats
    w = torch.as_tensor(
        cfg.beta * h - cfg.gamma * mi, dtype=torch.float32, device=device
    )
    x = torch.as_tensor(fit_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(fit_y, dtype=torch.long, device=device)
    class_weight = None
    if cfg.balanced:
        count = torch.bincount(y).float()
        class_weight = count.sum() / (len(count) * count.clamp(min=1))
    optim = torch.optim.AdamW(
        [
            dict(
                params=[
                    p
                    for n, p in model.named_parameters()
                    if not n.startswith("predictor.")
                ],
                lr=cfg.lr_selector,
            ),
            dict(params=model.predictor.parameters(), lr=cfg.lr_predictor),
        ],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, cfg.steps, eta_min=1e-6)
    best = None
    history = []
    for t in range(1, cfg.steps + 1):
        model.train()
        idx = torch.randint(len(y), (min(cfg.batch, len(y)),), device=device)
        xb, yb = x[idx], y[idx]
        mus = model.selector_logits(xb)
        gates = model.gates_from_logits(mus, True, model.gate_type, model.hc_beta)
        soft = gates.mean(0)
        pred_soft = model.classify(xb * soft)
        soft_loss = F.cross_entropy(pred_soft, yb, weight=class_weight)
        hard = model.project(xb, mus.detach(), cfg)
        # Forward on exact deployment support. STE differentiates through the average noisy gate.
        straight = hard + (soft - soft.detach())
        pred_hard = model.classify(xb * straight)
        hard_loss = F.cross_entropy(pred_hard, yb, weight=class_weight)
        mass = probability(mus, model.gate_type, model.sigma, model.hc_beta)
        boot = bootstrap_weights(len(xb), model.num_selectors, device=device)
        reg = (((mass * w).sum(-1)) * boot).mean()
        progress = min(1.0, t / max(1, cfg.warm))
        alpha = cfg.hard_weight * progress
        loss = (1 - alpha) * soft_loss + alpha * hard_loss + progress * reg
        terms = {}
        if exchange_loss is not None:
            pairing = exchange_loss(mus, idx)
            loss = loss + 0.05 * progress * pairing
            terms["swap_loss"] = float(pairing.detach())
        if faith:
            from .faith import mask_cost

            scatter, discrepancy = mask_cost(
                model, xb, yb, mus, hard, cfg, pred_hard.shape[1]
            )
            loss = loss + progress * faith * (scatter + 10.0 * discrepancy)
            terms.update(
                mask_scatter=float(scatter.detach()),
                consistency=float(discrepancy.detach()),
            )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()
        sched.step()
        if fixed_steps:
            if t == cfg.steps:
                history.append(
                    dict(
                        step=t,
                        reg=float(reg.detach()),
                        ce=float(hard_loss.detach()),
                        **terms,
                    )
                )
                return model.eval(), dict(best=t, history=history)
            continue
        if (t % cfg.every == 0 and t >= cfg.warm) or t == cfg.steps:
            p, m = predict(model, val_x, cfg)
            v = measure(val_y, p, m)
            key = (v["bacc"] if cfg.balanced else v["acc"], -v["nll"], -v["mean_k"])
            history.append(
                dict(
                    step=t,
                    reg=float(reg.detach()),
                    ce=float(hard_loss.detach()),
                    **terms,
                    **v,
                )
            )
            if best is None or key > best[0]:
                best = (key, copy.deepcopy(model.state_dict()), t)
    model.load_state_dict(best[1])
    return model, dict(best=best[2], history=history)
