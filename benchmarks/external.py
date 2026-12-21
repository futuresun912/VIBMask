"""Out-of-benchmark transfer of one frozen 64-feature profile, no dataset-specific tuning."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time
from urllib.request import urlopen

import numpy as np
import torch
from controls import learn
from scipy.io import loadmat
from score import bacc, corrected, position_score, write
from train import folds
from vibmask import fit_table

BASE = "https://jundongl.github.io/scikit-feature/files/datasets/"
SOURCES = {
    "GLIOMA": (
        (50, 4434),
        "c31cd32edd770c7a102729839e670e588bc959a591e0eae5a0676c9ca11d4c4f",
        "c9bc1e5325c7d86f232ff1613cc06ea0b9c78faeeb20596127052a8e55c17bee",
    ),
    "CLL_SUB_111": (
        (111, 11340),
        "2084fd7418479f70d8c3d9b46bd7e8525c6c1e46b78be7222e389b0c8cf9643f",
        "0c5060929c5e1b4b9e08fb4113efb52b2991ad9b6b5f028e391b1f11d7847d6c",
    ),
    "SMK_CAN_187": (
        (187, 19993),
        "96ff62a9dad001b4bb28a5c31f69e9c41fb1f42d02e4b39c31e4a57b46238aa7",
        "c0d813eae1f2bf00b50d146952ab65bf8efdef3389af7d63c42f6153ebdc27cb",
    ),
}
REPEATS = (501,)
ARMS = ("v8", "v9", "v10")
BUDGET = 64


def load(name, raw):
    shape, digest, _ = SOURCES[name]
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / (name + ".mat")
    if not path.exists():
        with urlopen(BASE + path.name, timeout=90) as resp:
            data = resp.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected download for " + name)
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected input for " + name)
    q = loadmat(path)
    x = np.ascontiguousarray(q["X"], dtype="<f4")
    assert x.shape == shape and np.isfinite(x).all()
    y = np.unique(q["Y"].ravel(), return_inverse=True)[1].astype("<i8")
    assert sha256(y.tobytes()).hexdigest() == SOURCES[name][2]
    return x, y


def train(name, root, raw):
    x, y = load(name, raw)
    root.mkdir(parents=True, exist_ok=True)
    for r in REPEATS:
        for f, (seed, a, b, t) in enumerate(folds(y, r)):
            dst = root / f"{name}_{r}_{f}.npz"
            if dst.exists():
                raise FileExistsError("Use a fresh directory for new model fits.")
            tr = np.r_[a, b]
            fields = dict(
                train=tr, test=t, y=y[t], seed=seed, d=x.shape[1], budget=BUDGET
            )
            for arm in ARMS:
                start = process_time()
                table, log = fit_table(
                    x[a], y[a], x[b], y[b], "colon", seed, variant=arm
                )
                fields[arm + "_seconds"] = process_time() - start
                p, h = table.predict_with_masks(x[t])
                _, m = table.predict_with_masks(x[tr])
                assert table.cfg.budget == BUDGET
                assert (m.sum(1) == BUDGET).all() and (h.sum(1) == BUDGET).all()
                fields[arm + "_train"] = np.packbits(m, 1)
                fields[arm + "_test"] = np.packbits(h, 1)
                fields[arm + "_prob"] = p
                if arm == "v10":
                    fields["paired_weight"] = log["history"][0]["paired_weight"]
                    fixed = learn(
                        "colon",
                        x[tr],
                        y[tr],
                        x[t],
                        m.astype("f"),
                        h.astype("f"),
                        BUDGET,
                        seed,
                    )
                    np.testing.assert_array_equal(p.argmax(1), fixed["local"])
                    fields.update(fixed)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **fields)
            tmp.replace(dst)
            print(
                name,
                r,
                f,
                *(round(fields[k + "_seconds"], 3) for k in ARMS),
                flush=True,
            )


def metrics(q, y, tr, t, arm, d):
    m, h = [
        np.unpackbits(q[arm + "_" + key], axis=1, count=d).astype("f")
        for key in ("train", "test")
    ]
    assert m.shape == (len(tr), d) and h.shape == (len(t), d)
    assert (m.sum(1) == BUDGET).all() and (h.sum(1) == BUDGET).all()
    p = q[arm + "_prob"]
    assert (
        p.shape == (len(t), len(np.unique(y)))
        and np.isfinite(p).all()
        and (p >= 0).all()
    )
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
    pred = p.argmax(1)
    freq = np.argsort(-m.sum(0), kind="stable")[:BUDGET]
    if arm == "v10":
        np.testing.assert_array_equal(pred, q["local"])
        np.testing.assert_array_equal(np.sort(freq), q["frequency_cols"])
    return {
        arm + "_" + k: v
        for k, v in {
            "bacc": bacc(y[t], pred),
            "acc": 100 * np.mean(pred == y[t]),
            "mask_bacc": position_score(m, y[tr], h, y[t]),
            "nll": -np.log(p[np.arange(len(t)), y[t]].astype(float).clip(1e-30)).mean(),
            "swaps": BUDGET - h[:, freq].sum(1).mean(),
            "fit_cpu_s": float(q[arm + "_seconds"]),
        }.items()
    }


def score(root, names):
    rows, summary = [], []
    for name in names:
        (n, d), _, digest = SOURCES[name]
        y = np.full(n, -1, dtype="<i8")
        for f in range(5):
            with np.load(root / f"{name}_{REPEATS[0]}_{f}.npz") as q:
                y[q["test"]] = q["y"]
        assert sha256(y.tobytes()).hexdigest() == digest
        task = []
        for r in REPEATS:
            for f, (seed, a, b, t) in enumerate(folds(y, r)):
                tr = np.r_[a, b]
                assert not np.intersect1d(tr, t).size
                with np.load(root / f"{name}_{r}_{f}.npz") as q:
                    np.testing.assert_array_equal(q["train"], tr)
                    np.testing.assert_array_equal(q["test"], t)
                    np.testing.assert_array_equal(q["y"], y[t])
                    assert q["seed"] == seed and q["d"] == d and q["budget"] == BUDGET
                    assert (
                        q["inner"].shape == (3, 4)
                        and q["choice"] == q["inner"].mean(0).argmax()
                    )
                    cols = q["global_cols"]
                    assert (
                        len(cols) == len(np.unique(cols)) == BUDGET
                        and 0 <= cols.min()
                        and cols.max() < d
                    )
                    row = dict(
                        dataset=name,
                        repeat=r,
                        fold=f,
                        paired_weight=float(q["paired_weight"]),
                        nested_bacc=bacc(y[t], q["nested"]),
                        frequency_bacc=bacc(y[t], q["frequency"]),
                    )
                    for arm in ARMS:
                        row.update(metrics(q, y, tr, t, arm, d))
                    for ref in ("v8", "v9"):
                        p = q["v10_prob"][np.arange(len(t)), y[t]].astype(float)
                        b0 = q[ref + "_prob"][np.arange(len(t)), y[t]].astype(float)
                        row["nll_win_vs_" + ref] = 100 * np.mean(
                            np.log(p.clip(1e-30)) - np.log(b0.clip(1e-30)) > 1e-6
                        )
                    task.append(row)
        avg = dict(
            dataset=name,
            folds=len(task),
            n=n,
            d=d,
            classes=len(np.unique(y)),
            k=BUDGET,
            retained_pct=100 * BUDGET / d,
        )
        for key in list(task[0])[3:]:
            avg[key] = np.mean([v[key] for v in task])
        for control in ("v8", "v9", "nested", "frequency"):
            delta = np.array([v["v10_bacc"] - v[control + "_bacc"] for v in task])
            key = "vs_" + control
            avg[key], avg[key + "_lo"], avg[key + "_hi"] = corrected(delta)
        rows.extend(task)
        summary.append(avg)
        print(
            name,
            {k: round(float(v), 4) for k, v in avg.items() if "bacc" in k},
            flush=True,
        )
    if set(names) == set(SOURCES):
        write(root / "folds.csv", rows)
        write(root / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/external"))
    parser.add_argument("--names", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.fit:
        for name in args.names:
            train(name, args.out, args.raw)
    score(args.out, args.names)
