"""Single-thread CPU replay and timing of identical saved table weights."""

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns
import numpy as np
import torch

from train import PAPER, load, split
from score import write
from vibmask import __version__, SparseTable, PointwiseCPU, NumericReader, fit_table
from vibmask.tables.tabular import TEXT


def measure(fn, rows, iterations, warm):
    wall = []
    cpu = []
    for i in range(iterations + warm):
        data = rows[i % len(rows)]
        t0 = perf_counter_ns()
        c0 = process_time_ns()
        fn(data)
        c1 = process_time_ns()
        t1 = perf_counter_ns()
        if i >= warm:
            wall.append((t1 - t0) * 1e-6)
            cpu.append((c1 - c0) * 1e-6)
    return dict(
        median_ms=np.median(wall),
        p95_ms=np.percentile(wall, 95),
        cpu_ms=np.median(cpu),
        mean_ms=np.mean(wall),
        trials=iterations,
    )


def benchmark(args, name):
    x, y = load(name, args.data)
    seed, a, b, t = split(name, y, 501, 0, "cv")
    ref = args.root / args.model / "cv" / f"{name}_501_0"
    path = ref.with_suffix(".pt")
    model = SparseTable.load(path)
    raw = x[t]
    with np.load(ref.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["test"], t)
        mask = np.unpackbits(z["packed"], axis=1, count=x.shape[1])
        prob = z["proba"]
    row = dict(
        engine=__version__,
        model=args.model,
        dataset=name,
        n=len(t),
        width=x.shape[1],
        checkpoint_bytes=path.stat().st_size,
        params=sum(p.numel() for p in model.model.parameters()),
        selected=mask.sum(1).mean(),
    )
    fast = PointwiseCPU(model)
    reader = NumericReader(model) if name not in TEXT else None
    batch = fast.predict_with_masks
    counts = []
    errors = []
    for predict in [model.predict_with_masks, batch]:
        p, h = predict(raw)
        np.testing.assert_array_equal(h, mask)
        np.testing.assert_array_equal(p.argmax(1), prob.argmax(1))
        np.testing.assert_allclose(p, prob, rtol=0, atol=1e-6)
    for sample, expected, support in zip(raw, prob, mask, strict=True):
        q, m = fast.predict_one(sample)
        np.testing.assert_array_equal(m, support)
        np.testing.assert_equal(q.argmax(), expected.argmax())
        errors.append(np.max(np.abs(q - expected)))
        if reader:
            p, h, c = reader.predict_one(sample.__getitem__)
            np.testing.assert_array_equal(h, support)
            np.testing.assert_allclose(p, q, rtol=0, atol=1e-6)
            assert len(np.unique(c)) == len(c) and m[c].sum() == m.sum()
            counts.append(len(c))
    row.update(
        max_prob_error=max(errors),
        mean_reads=np.mean(counts) if counts else "",
        read_pct=100 * np.mean(counts) / x.shape[1] if counts else "",
    )
    # Every request has the same shape, including on small test sets.
    packs = raw[np.arange(3 * 128).reshape(3, 128) % len(raw)]
    calls = [
        ("one", fast.predict_one, raw, args.single, 20),
        ("batch", batch, packs, args.batch, 4),
    ]
    if reader:
        calls.append(
            ("lazy", lambda x: reader.predict_one(x.__getitem__), raw, args.lazy, 10)
        )
    if args.fit:
        train_parts = x[a], y[a], x[b], y[b]

        def fit(parts):
            return fit_table(*parts, name, seed, variant=args.fit)

        calls.append(("fit", fit, [train_parts], 3, 1))
    for key, fn, inputs, trials, warm in calls:
        values = measure(fn, inputs, trials, warm)
        row.update({key + "_" + k: v for k, v in values.items()})
    row.update(rows_s=128000 / row["batch_median_ms"])
    print(
        name,
        *(
            round(row[k], 4)
            for k in ("one_median_ms", "one_p95_ms", "rows_s", "max_prob_error")
        ),
        flush=True,
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/data"))
    parser.add_argument("--root", type=Path, default=Path("results/tables"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["v8", "v9", "v10"], default="v10")
    parser.add_argument("--single", type=int, default=400)
    parser.add_argument("--batch", type=int, default=25)
    parser.add_argument("--lazy", type=int, default=100)
    parser.add_argument("--fit", choices=["v8", "v9", "v10"])
    parser.add_argument("--names", nargs="+", default=list(PAPER), choices=PAPER)
    args = parser.parse_args()
    if min(args.single, args.batch, args.lazy) < 1:
        parser.error("Positive trial counts required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = [benchmark(args, n) for n in args.names]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, result)
