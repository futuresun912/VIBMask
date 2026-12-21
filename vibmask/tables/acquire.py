"""Optional lazy numerical feature access for the monotone pointwise models."""

import numpy as np
import torch

from ..optimized import LocalVIB, vote_median
from .deploy import check_local
from .fast import _FrozenHead, _magnitude, _median, stable_mask, upper_bound
from .highdim import WideVIB
from .tabular import BIO


class NumericReader:
    """One row at a time. The oracle receives sorted-by-priority original indices.

    The stopping rule compares the worst possible score of any unread feature
    against the current kth score. The learned bounds use only training statistics.
    This reduces measurements in suitable settings, not necessarily wall time.
    """

    def __init__(self, table, block=32):
        if not isinstance(block, int) or isinstance(block, bool) or block < 1:
            raise ValueError("Expected a positive integer block size")
        if table.name not in BIO | {"mfeat"} or table.cfg.text_fraction:
            raise ValueError("No input-dependent budgets in this reader")
        check_local(table)
        if (
            table.model.training
            or type(table.model) not in (WideVIB, LocalVIB)
            or table.model.gate_type != "gaussian_clip"
            or not 1 <= table.cfg.budget <= table.dimension
            or table.model.local.device.type != "cpu"
        ):
            raise ValueError("Expected a frozen numeric profile")
        # Take an immutable-by-convention snapshot; further edits require a new reader.
        import copy

        self.table = copy.deepcopy(table)
        self.n = table.dimension
        self.block = block
        self.k = table.cfg.budget
        self.mean, self.sd, self.gain = [
            table.prep[k].numpy().copy() for k in ("mean", "sd", "gain")
        ]
        if not (
            np.isfinite([self.mean, self.sd, self.gain]).all()
            and np.all(self.sd > 0)
            and np.all(self.gain > 0)
        ):
            raise ValueError("Nonfinite or invalid preprocessor")
        net = self.table.model
        self.offset = torch.stack([g.bias.detach() for g in net.selectors])
        self.slopes = net.local[:, 0].detach()
        self._head = _FrozenHead(net)
        self._intercepts = vote_median(self.offset).numpy()
        self.bound = upper_bound(net, self.gain)
        self.priority = np.argsort(-self.bound, kind="stable")
        self.neg_bound = -self.bound[self.priority]
        self.initial = min(self.k, self.neg_bound.searchsorted(-0.5, side="right"))
        # Keep parameters contiguous in query order for incremental evaluation.
        self._scale = net.scale.numpy()[self.priority]
        self._bias = self.offset.numpy()[:, self.priority].copy()
        self._slope = self.slopes.numpy()[:, self.priority].copy()

    def scores(self, x):
        net = self.table.model
        mag = (x[0] / net.scale).abs()
        if isinstance(net, WideVIB):
            mag = mag.log1p()
            if net.saturation:
                mag = mag / (1 + net.saturation * mag)
        votes = self.offset + self.slopes * mag
        return vote_median(votes).numpy()

    @torch.inference_mode()
    def predict_one(self, read):
        """Call read(index_vector) on disjoint sets. Return p, mask, accessed indices."""
        raw = np.zeros(self.n, dtype="f")
        z = torch.from_numpy(raw[None])
        scores = self._intercepts.copy()
        start, end = 0, self.initial
        mask = np.zeros(self.n, dtype=bool)
        while start < end:
            cols = self.priority[start:end]
            values = np.asarray(read(cols.copy()), dtype=float)
            if values.shape != cols.shape or not np.isfinite(values).all():
                raise ValueError("One finite scalar required per queried feature")
            if self.table.name == "tox":
                if (values < 0).any():
                    raise ValueError("TOX requires nonnegative values")
                values = np.log1p(values)
            raw[cols] = ((values - self.mean[cols]) / self.sd[cols]).clip(
                -4.0, 4.0
            ) * self.gain[cols]
            # Each coordinate uses its own value only. Update new columns
            # once and preserve original column order for boundary ties.
            block = slice(start, end)
            mag = _magnitude(self.table.model, raw[cols], self._scale[block])
            scores[cols] = _median(self._bias[:, block] + self._slope[:, block] * mag)
            start = end
            # Unread values are zero in transformed space. Monotone gates have
            # their minimum there, so the kth score can only rise as we read.
            cutoff = max(0.5, np.partition(scores, -self.k)[-self.k])
            # Include exact ties. A shorter final block avoids paying to acquire
            # columns that cannot reach even the current lower bound.
            limit = self.neg_bound.searchsorted(-cutoff, side="right")
            if limit <= end:
                mask = stable_mask(scores, self.k, True)
                assert not mask[self.priority[end:]].any()
                break
            end = min(end + self.block, limit)
        p = self._head(z * torch.from_numpy(mask)).softmax(1)
        return p[0].numpy(), mask.astype("u1"), self.priority[:start].copy()
