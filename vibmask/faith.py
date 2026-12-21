"""Training-only diagnostics for shortcut suppression in hard selection."""

import torch
from torch.nn import functional as F


def mask_cost(model, x, y, mus, hard, cfg, classes):
    """Penalize between-class mask scatter and reliance on omitted inputs.

    This is a proxy, not an estimator of conditional mutual information.
    Only scores near the active selection boundary have substantial derivative.
    Text conditions the reference mask on each document's vocabulary and count.
    """
    scores = mus.median(0).values
    k = hard.sum(1, keepdim=True)
    total = k.sum().clamp_min(1.0)
    edge = scores.detach().masked_fill(hard == 0, torch.inf).amin(1, keepdim=True)
    threshold = 0.5 if model.gate_type == "gaussian_clip" else 0.0
    eligible = x.ne(0) if cfg.text_fraction else torch.ones_like(x, dtype=torch.bool)
    potential = (eligible & (scores.detach() >= threshold)).sum(1, keepdim=True)
    edge = torch.where((k > 0) & (potential > k), edge, threshold)
    approx = torch.sigmoid((scores - edge) / 0.09) * eligible
    mask = hard + (approx - approx.detach())
    # Residual against uniform random selection at the same row budget.
    residual = mask - eligible * (k / eligible.sum(1, keepdim=True).clamp_min(1))
    labels = F.one_hot(y, num_classes=classes).to(x.dtype)
    centered = residual - residual.mean(0)
    sums = labels.T @ centered
    scatter = (sums.square().sum(1) / labels.sum(0).clamp_min(1)).sum() / total
    # The reference value for an omitted feature is zero in transformed space.
    # Hold the realized support fixed here, and differentiate through both passes.
    # For diagonal gates each retained score depends only on its own value.
    # The consistency loss and its gradient are identically zero in this case.
    from .optimized import LocalVIB
    from .tables.highdim import WideVIB
    from .tables.tabular import Offset
    from .tables.words import WordVIB

    if type(model) in (LocalVIB, WideVIB, WordVIB) and all(
        type(g) is Offset for g in model.selectors
    ):
        return scatter, mus.new_zeros(())
    masked_scores = model.selector_logits(x * hard)
    discrepancy = ((mus - masked_scores).square() * hard).sum() / (len(mus) * total)
    return scatter, discrepancy
