"""Time fit_synthetic and matched CPU inference on fresh 5,000-row samples.

Run python3 benchmarks/synthetic.py from the project root.
Train time includes the validation and refit. Inference measures a complete
5,000-row request, including mask production and any callback indexing.
"""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from vibmask import fit_synthetic, generate_synthetic, read_selected
from vibmask.lowdim.api import certify
from vibmask.optimized import predict

from score import write

ALPHA = {f"syn{i}": v for i, v in enumerate([5, 2, 5, 3, 5, 5], 1)}
N = 5000

# Table 1 of https://ijcai.org/proceedings/2026/0542.pdf
PAPER = {
    "syn1": (80.9, 100.0, 0.0, None),
    "syn2": (90.3, 100.0, 0.0, None),
    "syn3": (95.0, 100.0, 0.0, None),
    "syn4": (83.1, 99.1, 4.5, 100.0),
    "syn5": (85.2, 91.6, 2.1, 91.3),
    "syn6": (95.1, 99.4, 15.0, 99.9),
}
METRICS = ("acc", "tpr", "fdr", "cfsr")


def features(gt, m):
    assert gt.shape == m.shape and np.isin(m, [0, 1]).all()
    k = m.sum(1)
    assert (k <= 5).all()
    tp = (gt * m).sum(1)
    return {
        "tpr": 100 * np.mean(tp / gt.sum(1)),
        "fdr": 100 * np.mean((k - tp) / k.clip(min=1)),
        "exact": 100 * np.mean((gt == m).all(1)),
        "mean_k": k.mean(),
    }


def timed(fn):
    wall, cpu = perf_counter(), process_time()
    result = fn()
    return result, process_time() - cpu, perf_counter() - wall


def benchmark(name, seed, passes):
    train = generate_synthetic(name, n=N, seed=seed, alpha=ALPHA[name])
    trained, cpu, wall = timed(
        lambda: fit_synthetic(train.X, train.y, seed=seed, selectors=3)
    )
    net, cfg, _, fit, val = trained
    assert (len(fit), len(val)) == (4500, 500)
    test = generate_synthetic(name, n=N, seed=seed + 100, alpha=ALPHA[name])
    x = test.X
    first = certify(net, cfg)
    calls = {
        "dense128": lambda: predict(net, x, cfg),
        "dense1024": lambda: predict(net, x, cfg, chunk=1024),
    }
    if first is not None:

        def read(i, j):
            return x[i, j]

        calls["read_full"] = lambda: read_selected(
            net, cfg, N, read, reuse_static=False
        )
        calls["read_cached"] = lambda: read_selected(net, cfg, N, read)

    p, h = calls["dense128"]()
    stats = dict(
        dataset=name,
        seed=seed,
        train_cpu_s=cpu,
        train_wall_s=wall,
        certificate="none" if first is None else "routed" if first else "static",
        acc=100 * np.mean(p.argmax(1) == test.y),
        **features(test.gt, h),
    )
    if PAPER[name][3] is not None:
        stats["cfsr"] = 100 * h[:, 10].mean()

    # Warm each path before measurement and verify against the default API.
    for key, call in calls.items():
        q, m = call()
        np.testing.assert_array_equal(m, h)
        np.testing.assert_array_equal(q.argmax(1), p.argmax(1))
        if key == "dense1024":
            stats["batch_max_error"] = abs(q - p).max()
        else:
            np.testing.assert_array_equal(q, p)
    measurements = []
    order = list(calls)
    for i in range(passes):
        for key in order:
            _, cpu, wall = timed(calls[key])
            measurements.append(
                {
                    "dataset": name,
                    "seed": seed,
                    "path": key,
                    "trial": i,
                    "n": N,
                    "cpu_s": cpu,
                    "wall_s": wall,
                }
            )
        order = order[1:] + order[:1]
    for key in calls:
        part = [r for r in measurements if r["path"] == key]
        for clock in ("cpu", "wall"):
            t = np.median([r[clock + "_s"] for r in part])
            stats[f"{key}_{clock}_ms"] = t * 1000
            stats[f"{key}_{clock}_rows_s"] = N / t
    return stats, measurements, {"proba": p, "mask": h, "y": test.y}


def check(root):
    """Recreate the test rows and check measurements without retraining."""
    import csv

    with (root / "efficiency.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    keys = {(r["dataset"], r["seed"]) for r in rows}
    assert {n for n, _ in keys} == set(ALPHA) and len(keys) == len(rows)
    for row in rows:
        name, seed = row["dataset"], int(row["seed"])
        test = generate_synthetic(name, n=N, seed=seed + 100, alpha=ALPHA[name])
        with np.load(root / f"{name}_{seed}.npz") as z:
            np.testing.assert_array_equal(test.y, z["y"])
            p, h = z["proba"], z["mask"]
            assert p.shape == (N, 2) and np.isfinite(p).all() and p.min() >= 0
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            expected = features(test.gt, h)
            expected["acc"] = 100 * (p.argmax(1) == test.y).mean()
            if PAPER[name][3] is not None:
                expected["cfsr"] = 100 * h[:, 10].mean()
            for k, v in expected.items():
                np.testing.assert_allclose(float(row[k]), v, atol=1e-7)
        for key in ("dense128", "dense1024", "read_full", "read_cached"):
            if not row.get(key + "_cpu_ms"):
                continue
            part = [
                v
                for v in trials
                if (v["dataset"], v["seed"], v["path"]) == (name, str(seed), key)
            ]
            assert (
                sorted(int(v["trial"]) for v in part) == list(range(len(part))) and part
            )
            for clock in ("cpu", "wall"):
                t = np.median([float(v[clock + "_s"]) for v in part])
                np.testing.assert_allclose(
                    float(row[f"{key}_{clock}_ms"]), t * 1000, rtol=1e-5
                )
    print("Verified", len(rows), "synthetic records and", len(trials), "timings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/synthetic"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[4201, 4202, 4203])
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify saved predictions and timing medians",
    )
    args = parser.parse_args()
    if args.check:
        return check(args.out)
    if args.passes < 1:
        parser.error("Need at least one timed pass.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Exclude the one-time optimizer imports from task-specific fit durations.
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
    args.out.mkdir(parents=True, exist_ok=True)
    rows, trials = [], []
    for seed in args.seeds:
        for name in ALPHA:
            row, measures, evidence = benchmark(name, seed, args.passes)
            np.savez_compressed(args.out / f"{name}_{seed}.npz", **evidence)
            rows.append(row)
            trials.extend(measures)
            print(name, seed, row["certificate"], row["train_cpu_s"], flush=True)
    write(args.out / "efficiency.csv", rows)
    write(args.out / "trials.csv", trials)


if __name__ == "__main__":
    main()
