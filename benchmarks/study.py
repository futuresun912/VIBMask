"""Matched V8, V9 and V10 table profiles on fresh repeated folds and A2-sized splits."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from train import PAPER, PROTOCOLS, VARIANTS, load, split
from vibmask import __version__, fit_table
from vibmask.tables.tabular import TEXT


@torch.inference_mode()
def static_order(model, z, h):
    """A fixed learned order, restricted to active terms in the document.

    Replace all positive counts by one while scoring. Keep exactly as many
    active terms as in the adaptive mask. Feed their original values to the
    same frozen classifier. This isolates changes in ranking due to counts.
    """
    weights = (
        model.selector_logits(torch.ones(1, z.shape[1])).median(0).values[0].numpy()
    )
    order = np.argsort(-weights, kind="stable")
    active = z[:, order] != 0
    static = np.zeros_like(h)
    static[:, order] = active & (active.cumsum(1) <= h.sum(1)[:, None])
    np.testing.assert_array_equal(static.sum(1), h.sum(1))
    assert not static[z == 0].any()
    pred = model.classify(torch.from_numpy(static * z)).argmax(1).numpy()
    return static, pred


def run(x, y, name, variant, root, protocol, r, f, *, warm=False):
    dest = root / variant / protocol / f"{name}_{r}_{f}.npz"
    if not warm and dest.exists():
        raise FileExistsError(dest)
    seed, a, b, t = split(name, y, r, f, protocol)
    parts = x[a], y[a], x[b], y[b]
    begin = time.perf_counter()
    cpu = time.process_time()
    model, info = fit_table(*parts, name, seed, variant=variant)
    cpu = time.process_time() - cpu
    wall = time.perf_counter() - begin
    if warm:
        return
    tr = np.r_[a, b] if info["refit"] else a
    p, h = model.predict_with_masks(x[t])
    _, m = model.predict_with_masks(x[tr])
    k = model.cfg.budget
    stats = {}
    if name in TEXT:
        assert not h[x[t] == 0].any()
        active = (x[t] > 0).sum(1)
        static, pred = static_order(model.model, model.transform(x[t]), h)
        stats.update(
            active=active,
            repeated=(x[t] > 1).any(1),
            static=pred,
            changed=(h != static).any(1),
        )
    elif variant == "v10":
        from controls import learn

        options = {"shrink": True} if name == "mfeat" else {}
        control = learn(
            name, x[tr], y[tr], x[t], m.astype("f"), h.astype("f"), k, seed, **options
        )
        np.testing.assert_array_equal(control["local"], p.argmax(1))
        stats.update(control)
        if name != "mfeat":
            fit = info["history"][0]
            stats.update(paired_weight=fit["paired_weight"], inner_nll=fit["inner_nll"])
    dest.parent.mkdir(exist_ok=True, parents=True)
    if r == 501 and f == 0 and protocol == "cv":
        model.save(dest.with_suffix(".pt"))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        release=__version__,
        variant=variant,
        cpu=cpu,
        wall=wall,
        seed=seed,
        d=x.shape[1],
        budget=k,
        train=tr,
        test=t,
        y=y[t],
        proba=p,
        train_packed=np.packbits(m, 1),
        packed=np.packbits(h, 1),
        **stats,
    )
    tmp.replace(dest)
    print(variant, protocol, name, r, f, round(cpu, 4), round(wall, 4), flush=True)


def jobs(args):
    protocols = {"appendix": (range(401, 406), [0])} if args.previous else PROTOCOLS
    for protocol, (repeats, folds) in protocols.items():
        for r in repeats:
            for f in folds:
                for name in args.names:
                    for variant in (args.variant,) if args.variant else VARIANTS:
                        yield name, variant, protocol, r, f


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("results/data"))
    cli.add_argument("--out", type=Path, default=Path("results/tables"))
    cli.add_argument("--variant", choices=VARIANTS)
    cli.add_argument(
        "--previous", action="store_true", help="Run the earlier five A2 splits only"
    )
    cli.add_argument("--names", nargs="+", choices=PAPER, default=list(PAPER))
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    args = cli.parse_args()
    if not 0 <= args.shard < args.shards:
        cli.error("Invalid shard")
    torch.set_num_threads(1)
    tables = {n: load(n, args.data) for n in args.names}
    for i, (n, variant, protocol, r, f) in enumerate(
        list(jobs(args))[args.shard :: args.shards]
    ):
        if not i:
            run(*tables[n], n, variant, args.out, protocol, r, f, warm=True)
        run(*tables[n], n, variant, args.out, protocol, r, f)
