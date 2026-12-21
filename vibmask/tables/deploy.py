"""Training and inference for sparse tables with full input coordinates."""

from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..optimized import LocalVIB, Settings, predict
from .highdim import Plan
from .tabular import BIO, TEXT
from .words import WordVIB, count_transform


def preprocessing(raw, name, pool, plan):
    raw = np.asarray(raw)
    if name in TEXT:
        return {}
    if name == "mfeat":
        mean = raw.mean(0, dtype=float)
        sd = raw.std(0, dtype=float).clip(min=1.0e-5)
        gain = (sd / sd.mean()) ** 0.75
    else:
        x = raw.astype(float)
        if name == "tox":
            x = np.log1p(x)
        mean = x.mean(0)
        sd = x.std(0)
        sd = sd.clip(min=0.05 * np.median(sd) + 1e-5)
        if not plan.standard:
            sd = np.full_like(sd, np.median(sd))
        gain = np.ones_like(sd)
    return {
        k: torch.from_numpy(v[pool].copy())
        for k, v in [("mean", mean), ("sd", sd), ("gain", gain)]
    }


@dataclass
class SparseTable:
    name: str
    dimension: int
    classes: int
    cfg: Settings
    pool: np.ndarray
    model: LocalVIB
    prep: dict
    plan: dict
    version: int = 7

    def transform(self, x):
        x = np.asarray(x)
        if (
            x.ndim != 2
            or x.shape[0] == 0
            or x.shape[1] != self.dimension
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Expected nonempty finite matrix in the original feature order"
            )
        if (self.name in TEXT or self.name == "tox") and (x < 0).any():
            raise ValueError("Expected nonnegative inputs")
        if len(self.pool) != self.dimension or not np.array_equal(
            self.pool, np.arange(self.dimension)
        ):
            x = x[:, self.pool]
        if self.name in TEXT:
            return count_transform(x.astype("f", copy=False))
        x = x.astype(float, copy=False)
        if self.name == "tox":
            x = np.log1p(x)
        p = {k: v.numpy() for k, v in self.prep.items()}
        return np.ascontiguousarray(
            ((x - p["mean"]) / p["sd"]).clip(-4.0, 4.0) * p["gain"], dtype="f"
        )

    def predict_with_masks(self, x, *, row_caps=None, chunk=128):
        if chunk <= 0:
            raise ValueError("chunk must be positive")
        z = self.transform(x)
        p, mask = predict(self.model, z, self.cfg, chunk=chunk, row_caps=row_caps)
        if np.array_equal(self.pool, np.arange(self.dimension)):
            return p, mask
        m = np.zeros((len(p), self.dimension), dtype="u1")
        m[:, self.pool] = mask
        return p, m

    def save(self, path):
        torch.save(
            dict(
                version=self.version,
                name=self.name,
                dimension=int(self.dimension),
                classes=int(self.classes),
                pool=torch.as_tensor(self.pool, dtype=torch.int64),
                prep=self.prep,
                plan=self.plan,
                config=asdict(self.cfg),
                weights={
                    k: v.detach().cpu() for k, v in self.model.state_dict().items()
                },
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        a = torch.load(path, map_location="cpu", weights_only=True)
        if a["version"] != 7:
            raise ValueError("Expected a V7 checkpoint")
        name = a["name"]
        d = int(a["dimension"])
        pool = a["pool"].numpy()
        if not np.array_equal(pool, np.arange(d)):
            raise ValueError("Expected the complete input schema")
        cfg = Settings(**a["config"])
        cfg.device = "cpu"
        if cfg.budget < 0 or cfg.budget > min(len(pool), int(0.3867 * a["dimension"])):
            raise ValueError("Invalid saved feature limit")
        with torch.random.fork_rng(devices=[]):
            from .highdim import WideVIB
            from .radial import RadialHead
            from .tabular import set_local

            c = a["classes"]
            k = len(a["weights"]["local"])
            if name in BIO:
                model = WideVIB(d, c, Plan(**a["plan"]))
            elif name in TEXT:
                model = WordVIB(d, c)
            elif name == "mfeat":
                model = LocalVIB(d, c, sel=(16,), pred=(64,), sigma=0.21)
                model.predictor = RadialHead(
                    d, len(a["weights"]["predictor.centers"]), c
                )
            else:
                raise ValueError("Unknown profile")
            set_local(model, np.zeros((k, d)), np.zeros(k))
        model.load_state_dict(a["weights"], strict=True)
        table = cls(
            name,
            a["dimension"],
            a["classes"],
            cfg,
            pool,
            model.eval(),
            a["prep"],
            a["plan"],
            a["version"],
        )
        check_local(table)
        return table


def from_fit(raw, name, model, cfg, pool, history, classes):
    plan = history[0].get("plan", {})
    prep = preprocessing(raw, name, pool, Plan(**plan) if plan else None)
    return SparseTable(
        name, raw.shape[1], int(classes), cfg, pool, model.eval(), prep, plan
    )


def _checked(x, y, x_val, y_val, name):
    x, x_val = np.asarray(x, dtype="f"), np.asarray(x_val, dtype="f")
    y, y_val = np.asarray(y), np.asarray(y_val)
    if name not in BIO | TEXT | {"mfeat"}:
        raise ValueError("Unknown preprocessing profile")
    if (
        x.ndim != 2
        or x_val.ndim != 2
        or x.shape[1] != x_val.shape[1]
        or not len(x)
        or not len(x_val)
        or not np.isfinite(x).all()
        or not np.isfinite(x_val).all()
    ):
        raise ValueError("Expected compatible finite matrices")
    if (name in TEXT or name == "tox") and (x.min() < 0 or x_val.min() < 0):
        raise ValueError("Expected nonnegative inputs")
    if (
        y.shape != (len(x),)
        or y_val.shape != (len(x_val),)
        or y.dtype.kind not in "iu"
        or y_val.dtype.kind not in "iu"
    ):
        raise ValueError("Expected one integer label per row")
    cls = len(np.unique(y))
    if (
        cls < 2
        or not np.array_equal(np.unique(y), np.arange(cls))
        or not np.isin(y_val, np.arange(cls)).all()
    ):
        raise ValueError(
            "Labels must be contiguous from zero, with no unseen validation classes"
        )
    return x, y, x_val, y_val, cls


def check_local(table):
    from .tabular import Offset

    net = table.model
    if (
        not all(type(g) is Offset for g in net.selectors)
        or not np.array_equal(table.pool, np.arange(table.dimension))
        or not 1 <= len(net.selectors) <= 5
        or net.gate_type != "gaussian_clip"
        or torch.any(net._selector_prior != 0)
        or not table.cfg.stable_ties
        or not torch.isfinite(net.scale).all()
        or torch.any(net.scale <= 0)
        or not all(torch.isfinite(p).all() for p in net.parameters())
        or torch.any(net.local < 0)
        or getattr(net, "saturation", 0) < 0
    ):
        raise ValueError("A monotone coordinatewise model is required")


def fit_table(
    x,
    y,
    x_val,
    y_val,
    name,
    seed=0,
    *,
    selectors=3,
    faith=0.5,
    gamma=None,
    bounded=True,
    exchange=None,
    variant=None,
):
    """Fit using only outer-training rows.

    The existing API defaults to V7. Set variant="v8" to use exchange-aware
    numeric gates, neighborhood gains on Mfeat and compact CNAE gates.
    V9 uses uniform initial response slopes on wide tables, count-aware
    CNAE gates and a smaller warm start for Mfeat.
    V10 adapts wide gates on training folds, regularizes the Mfeat kernel,
    and refits the text model using both supplied partitions.
    For wide numeric tables, exchange
    can also select the "slope" or "uniform" training ablations.
    """
    if variant is None:
        variant = "v8" if exchange is not None else "v7"
    if variant not in ("v7", "v8", "v9", "v10"):
        raise ValueError("Expected variant 'v7', 'v8', 'v9' or 'v10'")
    if variant != "v8" and exchange is not None:
        raise ValueError("Use variant='v8' for an exchange ablation")
    if name in BIO and exchange is None:
        exchange = {"v7": None, "v8": "paired", "v9": "uniform", "v10": "adaptive"}[
            variant
        ]
    if type(selectors) is not int or not 1 <= selectors <= 5:
        raise ValueError("Choose one through five selectors")
    if not np.isfinite(faith) or faith < 0:
        raise ValueError("The mask penalty must be finite and nonnegative")
    x, y, x_val, y_val, cls = _checked(x, y, x_val, y_val, name)
    if x.shape[1] < (14 if name in TEXT else 3) or (cls > 24 and name != "mfeat"):
        raise ValueError("Unsupported dimensions for the chosen profile")
    options = dict(selectors=selectors, faith=float(faith))
    if exchange is not None:
        if (
            name not in BIO
            or (variant == "v8" and exchange not in ("paired", "slope", "uniform"))
            or not bounded
        ):
            raise ValueError("Choose paired, slope, or uniform on a wide numeric table")
        options.update(exchange=exchange)
    if not bounded:
        if name not in BIO:
            raise ValueError("Only wide numeric profiles use saturation")
        options["bounded"] = False
    if gamma is not None:
        if name not in BIO or not np.isfinite(gamma) or gamma < 0:
            raise ValueError(
                "gamma override requires a numeric high-dimensional profile"
            )
        options.update(gamma=gamma)
    if name in BIO:
        from .numeric import fit_wide as train
    elif name in TEXT and variant == "v10":
        from .word_refit import fit_word_refit as train
    elif name == "mfeat" and variant == "v10":
        from .fourier import fit_fourier as train

        options.update(lite=True, shrink=True)
    elif name == "cnae" and variant == "v9":
        from .adaptive_words import fit_adaptive_words as train
    elif name == "cnae" and variant == "v8":
        from .compact import fit_compact as train
    elif name == "mfeat" and variant in ("v8", "v9"):
        from .fourier_gain import fit_fourier_gain as train

        if variant == "v9":
            options["lite"] = True
    elif name == "cnae":
        from .cnae import fit_cnae as train
    elif name == "mfeat":
        from .fourier import fit_fourier as train
    else:
        from .words import fit_binary as train
    net, cfg, transform, pool, log = train(
        x, y.astype("i8"), x_val, y_val.astype("i8"), name, int(seed), **options
    )
    with torch.no_grad():
        net.local.clamp_(min=0)
    refit = variant == "v10" or name not in ("pcmac", "relathe")
    raw = np.concatenate((x, x_val)) if refit else x
    table = from_fit(raw, name, net, cfg, pool, log["history"], cls)
    check_local(table)
    np.testing.assert_allclose(
        table.transform(x_val), transform(x_val), atol=1e-6, rtol=1e-6
    )
    log.update(profile=variant, refit=refit, selectors=selectors, faith=float(faith))
    if exchange is not None:
        log.update(exchange=exchange)
    return table, log
