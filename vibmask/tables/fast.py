"""Inference for frozen coordinatewise gates with exact budget tie breaking."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import torch

from ..model import Predictor
from ..optimized import LocalVIB, vote_median
from .deploy import SparseTable, check_local
from .highdim import WideVIB, masked_scale
from .radial import RadialHead
from .words import WordVIB, count_transform


def stable_mask(scores, k, eligible):
    if not k:
        return np.zeros_like(scores, dtype=bool)
    valid = scores >= 0.5
    if eligible is not True:
        valid &= eligible
    if np.count_nonzero(valid) <= k:
        return valid
    threshold = np.partition(scores[valid], -k)[-k]
    keep = valid & (scores >= threshold)
    extra = np.count_nonzero(keep) - k
    if extra:
        # Drop the last equal scores to prefer the smallest column indices.
        keep[np.flatnonzero(valid & (scores == threshold))[-extra:]] = False
    return keep


def upper_bound(net, gain):
    """Upper endpoints after standardization and clipping. Retain ambiguous ties."""
    with torch.inference_mode():
        hi = torch.from_numpy(np.asarray(4 * gain, dtype="f")[None])
        upper = vote_median(net.selector_logits(hi))[0].numpy()
        # Include the individual offsets in the rounding guard in case of
        # cancellation between the intercept and a large saturated response.
        scale = torch.stack([g.bias for g in net.selectors]).abs().amax(0).numpy()
    bound = upper + 1e-5 * (1 + np.maximum(np.abs(upper), scale))
    bound[~np.isfinite(bound)] = np.inf
    return bound


def _median(votes):
    if len(votes) == 3:
        a, b, c = votes
        return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
    if len(votes) == 1:
        return votes[0]
    k = (len(votes) - 1) // 2
    return np.partition(votes, k, axis=0)[k]


class _FrozenHead:
    """Cache constant parts of known heads. Keep PyTorch reductions in their original order."""

    @torch.no_grad()
    def __init__(self, net):
        self.net = net
        head = net.predictor
        self.radial = type(net) is LocalVIB and type(head) is RadialHead
        self.mlp = (
            type(net) in (WideVIB, WordVIB)
            and type(head) is Predictor
            and tuple(map(type, head.net))
            == (torch.nn.Linear, torch.nn.LeakyReLU, torch.nn.Linear)
        )
        if self.radial:
            self.centers = head.centers.T
            self.norms = head.centers.square().sum(1)
            self.rate = head.log_width.exp()
            self.gain = head.gain
            self.output = head.readout.weight, head.readout.bias
        elif self.mlp:
            hidden, activation, out = head.net
            self.hidden = hidden.weight, hidden.bias
            self.slope = activation.negative_slope
            self.output = out.weight, out.bias

    def __call__(self, z):
        if self.radial:
            z = z * self.gain
            square = z.square().sum(1, keepdim=True) + self.norms
            distance = (square - 2 * (z @ self.centers)).clamp_min(0)
            h = torch.exp(-distance * self.rate)
        elif self.mlp:
            if type(self.net) is WideVIB:
                z = masked_scale(z, self.net.center, self.net.unit)
            else:
                z = self.net.encode(z)
            h = torch.nn.functional.linear(z, *self.hidden)
            h = torch.nn.functional.leaky_relu(h, self.slope)
        else:
            return self.net.classify(z)
        return torch.nn.functional.linear(h, *self.output)


def _magnitude(net, z, scale):
    mag = np.abs(z / scale)
    if isinstance(net, WideVIB):
        # Match the torch log1p used during training even near a cutoff.
        mag = torch.from_numpy(mag).log1p().numpy()
        if net.saturation:
            mag = mag / (1 + net.saturation * mag)
    return mag


class PointwiseCPU:
    """Frozen table with cached gate parameters. Rebuild after model changes."""

    def __init__(self, table):
        check_local(table)
        if table.model.training or table.model.local.device.type != "cpu":
            raise ValueError("Expected a CPU model in eval mode")
        self.table = deepcopy(table)
        net = self.table.model
        self._head = _FrozenHead(net)
        self.wide = isinstance(net, WideVIB)
        self.text = isinstance(net, WordVIB)
        self.offset = np.stack([g.bias.detach().numpy() for g in net.selectors])
        self.scale = net.scale.detach().numpy()
        self.slopes = net.local[:, 0].detach().numpy()
        self.k = table.cfg.budget
        if self.text:
            if table.cfg.legacy_text_rounding:
                raise ValueError("Legacy budget rounding requires SparseTable")
            self.ratio = Fraction(str(table.cfg.text_fraction)).limit_denominator(
                1000000
            )
            return
        self.cols = np.arange(table.dimension)
        self.mean, self.sd, self.gain = [
            table.prep[k].numpy().copy() for k in ("mean", "sd", "gain")
        ]
        if self.k > 0 and self.wide:
            # Every row has at least k scores above or at the kth intercept.
            # A smaller row cap can only increase this lower bound.
            floor = max(0.5, np.partition(_median(self.offset), -self.k)[-self.k])
            self.cols = np.flatnonzero(upper_bound(net, self.gain) >= floor)
            self.mean, self.sd, self.gain = [
                v[self.cols] for v in (self.mean, self.sd, self.gain)
            ]
            self.scale = self.scale[self.cols]
            self.slopes = self.slopes[:, self.cols].copy()
            self.offset = self.offset[:, self.cols].copy()

    @classmethod
    def load(cls, path):
        return cls(SparseTable.load(path))

    def _numeric_scores(self, x):
        """Compute only scores that can reach the threshold, with original indices."""
        u = np.take(x, self.cols, axis=-1).astype(float, copy=False)
        if self.table.name == "tox":
            u = np.log1p(u)
        z = np.asarray(
            ((u - self.mean) / self.sd).clip(-4.0, 4.0) * self.gain, dtype="f"
        )
        mag = _magnitude(self.table.model, z, self.scale)
        if x.ndim == 1:
            return z, _median(self.offset + self.slopes * mag)
        return z, _median(self.offset[:, None, :] + self.slopes[:, None, :] * mag)

    def _numbers(self, x, caps):
        z, score = self._numeric_scores(x)
        k = int(caps[0])
        if 0 < k < score.shape[1] and (caps == k).all():
            cut = np.partition(score, -k, axis=1)[:, -k, None]
            keep = (score >= cut) & (score >= 0.5)
            # An exact tie on the boundary may overfill a row.
            for i in np.flatnonzero(keep.sum(1) > k):
                keep[i] = stable_mask(score[i], k, True)
        else:
            keep = np.stack(
                [stable_mask(s, int(k), True) for s, k in zip(score, caps, strict=True)]
            )
        h = np.zeros(x.shape, dtype="u1")
        h[:, self.cols] = keep
        selected = np.zeros(x.shape, dtype="f")
        selected[:, self.cols] = z * keep
        return selected, h

    def _word_scores(self, values, j):
        z = count_transform(values)
        mag = (np.minimum(z, 1) + 0.06 * np.maximum(z - 1, 0)) / self.scale[j]
        return z, _median(self.offset[:, j] + self.slopes[:, j] * mag)

    def _words(self, x, caps):
        """Rank present terms only. Nonzero positions arrive in original column order."""
        x = x.astype("f", copy=False)
        i, j = np.nonzero(x)
        z, score = self._word_scores(x[i, j], j)
        a, b = self.ratio.numerator, self.ratio.denominator
        sizes = np.bincount(i, minlength=len(x))
        limits = np.minimum(caps, (sizes * a + b - 1) // b)
        # Stable per-row ordering including tied scores. No sort on absent words.
        order = np.lexsort((-score, i))
        rank = np.arange(len(i)) - np.repeat(sizes.cumsum() - sizes, sizes)
        take = order[(rank < limits[i]) & (score[order] >= 0.5)]
        h = np.zeros(x.shape, dtype="u1")
        selected = np.zeros(x.shape, dtype="f")
        idx = i[take], j[take]
        h[idx] = 1
        selected[idx] = z[take]
        return selected, h

    @torch.inference_mode()
    def predict_with_masks(self, x, *, row_caps=None, chunk=128):
        x = np.asarray(x)
        if (
            x.ndim != 2
            or len(x) == 0
            or x.shape[1] != self.table.dimension
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Expected nonempty finite matrix in the original feature order"
            )
        if (self.text or self.table.name == "tox") and (x < 0).any():
            raise ValueError("Expected nonnegative inputs")
        if not isinstance(chunk, int) or chunk <= 0:
            raise ValueError("chunk must be positive")
        if row_caps is None:
            caps = np.full(len(x), self.k, dtype=int)
        else:
            caps = np.asarray(row_caps)
            if (
                caps.shape != (len(x),)
                or caps.dtype.kind not in "iu"
                or (caps < 0).any()
            ):
                raise ValueError("Need one nonnegative integer cap per row")
            caps = np.minimum(caps, self.k)
        if len(x) == 1:
            p, h = self._single(x[0], int(caps[0]))
            return p[None], h[None]
        project = self._words if self.text else self._numbers
        logits = []
        masks = np.empty(x.shape, dtype="u1")
        for start in range(0, len(x), chunk):
            part = slice(start, start + chunk)
            values, masks[part] = project(x[part], caps[part])
            logits.append(self._head(torch.from_numpy(values)))
        output = logits[0] if len(logits) == 1 else torch.cat(logits)
        return output.softmax(1).numpy(), masks

    @torch.inference_mode()
    def predict_one(self, row, *, row_cap=None):
        row = np.asarray(row)
        if row.shape != (self.table.dimension,) or not np.isfinite(row).all():
            raise ValueError("Provide one complete finite row")
        if (self.text or self.table.name == "tox") and (row < 0).any():
            raise ValueError("Expected nonnegative inputs")
        if row_cap is not None and (
            isinstance(row_cap, (bool, np.bool_))
            or not isinstance(row_cap, (int, np.integer))
            or row_cap < 0
        ):
            raise ValueError("Expected a nonnegative integer")
        k = self.k if row_cap is None else min(self.k, int(row_cap))
        return self._single(row, k)

    def _single(self, row, k):
        if self.text:
            row = row.astype("f", copy=False)
            cols = np.flatnonzero(row)
            z, score = self._word_scores(row[cols], cols)
            a, b = self.ratio.numerator, self.ratio.denominator
            k = min(k, (len(cols) * a + b - 1) // b)
        else:
            cols = self.cols
            z, score = self._numeric_scores(row)
        keep = stable_mask(score, k, True)
        h = np.zeros(len(row), dtype="u1")
        h[cols] = keep
        values = np.zeros(len(row), dtype="f")
        values[cols] = z * keep
        return self._head(torch.from_numpy(values)[None]).softmax(1)[0].numpy(), h
