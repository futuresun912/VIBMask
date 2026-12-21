"""Audit saved predictions, matched controls and duplicate sensitivity offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from score import bacc, corrected, labels, position_score, write
from train import DATA, PAPER, PROTOCOLS, VARIANTS, WIDTHS, split
from vibmask.tables.tabular import TEXT


def control_values(q, y, pred, frequent, d):
    np.testing.assert_array_equal(q["local"], pred)
    np.testing.assert_array_equal(np.sort(frequent), q["frequency_cols"])
    scores = q["inner"]
    assert scores.shape == (3, 4) and np.isfinite(scores).all()
    assert q["choice"] == scores.mean(0).argmax()
    cols = q["global_cols"]
    assert (
        len(cols) == len(np.unique(cols)) == len(frequent)
        and cols.min() >= 0
        and cols.max() < d
    )
    return {k: bacc(y, q[k]) for k in ("nested", "frequency")}


def unpack(z, key, n, d):
    bits = z[key]
    assert bits.shape == (n, (d + 7) // 8)
    mask = np.unpackbits(bits, axis=1, count=d)
    np.testing.assert_array_equal(bits, np.packbits(mask, axis=1))
    return mask


def collect(root, name, y, groups, protocol, r, f):
    seed, a, b, t = split(name, y, r, f, protocol)
    outer = np.r_[a, b]
    assert not np.intersect1d(t, outer).size
    # Exclude exact matches to either training partition for every profile,
    # even if a particular model used the second partition only for validation.
    novel = ~np.isin(groups[t], groups[outer])
    row = {
        "dataset": name,
        "protocol": protocol,
        "repeat": r,
        "fold": f,
        "n": len(t),
        "n_duplicate": int((~novel).sum()),
    }
    masks = {}
    losses = {}
    d = WIDTHS[name]
    for arm in VARIANTS:
        train = a if name in {"pcmac", "relathe"} and arm != "v10" else outer
        with np.load(root / arm / protocol / f"{name}_{r}_{f}.npz") as z:
            assert z["seed"] == seed and z["d"] == d and z["variant"] == arm
            for key, value in [("train", train), ("test", t), ("y", y[t])]:
                np.testing.assert_array_equal(z[key], value)
            p = z["proba"]
            assert (
                p.shape == (len(t), int(y.max()) + 1)
                and np.isfinite(p).all()
                and p.min() >= 0
            )
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            pred = p.argmax(1)
            losses[arm] = -np.log(p[np.arange(len(t)), y[t]].astype(float).clip(1e-30))
            k = int(z["budget"])
            assert 0 < k <= 0.3867 * d
            m = unpack(z, "train_packed", len(train), d)
            h = unpack(z, "packed", len(t), d)
            assert m.sum(1).max() <= k and h.sum(1).max() <= k
            masks[arm] = h
            vals = {
                "bacc": bacc(y[t], pred),
                "novel_bacc": bacc(y[t][novel], pred[novel]),
                "acc": 100 * np.mean(pred == y[t]),
                "nll": losses[arm].mean(),
                "mean_k": h.sum(1).mean(),
                "retained": 100 * h.mean(),
                "probe": position_score(m.astype("f"), y[train], h.astype("f"), y[t]),
                "cpu_s": float(z["cpu"]),
                "wall_s": float(z["wall"]),
            }
            if name in TEXT:
                active = z["active"]
                changed = z["changed"]
                assert (h.sum(1) <= active).all()
                np.testing.assert_array_equal(pred[~changed], z["static"][~changed])
                valid = active > 0
                vals.update(
                    static=bacc(y[t], z["static"]),
                    changed=100 * changed.mean(),
                    retained_active=100 * np.mean(h[valid].sum(1) / active[valid]),
                    n_repeated=z["repeated"].sum(),
                    n_changed=(changed & z["repeated"]).sum(),
                )
            else:
                assert (m.sum(1) == k).all() and (h.sum(1) == k).all()
                cols = np.argsort(-m.sum(0, dtype=float), kind="stable")[:k]
                swaps = k - h[:, cols].sum(1)
                vals.update(swaps=swaps.mean(), changed=100 * np.mean(swaps > 0))
                if arm == "v10":
                    row.update(control_values(z, y[t], pred, cols, d))
                    if name != "mfeat":
                        assert 0 <= z["paired_weight"] <= 1
                        assert (
                            z["inner_nll"].shape == (3,)
                            and np.isfinite(z["inner_nll"]).all()
                        )
                        vals["paired_weight"] = float(z["paired_weight"])
            row.update({arm + "_" + key: val for key, val in vals.items()})
    for arm in ("v8", "v9"):
        delta = losses["v10"] - losses[arm]
        row["nll_win_vs_" + arm] = 100 * np.mean(delta < -1e-6)
        row["nll_tie_vs_" + arm] = 100 * np.mean(abs(delta) <= 1e-6)
        row["mask_change_vs_" + arm] = 100 * np.mean(
            (masks["v10"] != masks[arm]).any(1)
        )
    return row


def summarize(name, protocol, rows):
    avg = {
        "dataset": name,
        "protocol": protocol,
        "folds": len(rows),
        "paper": PAPER[name],
    }
    for key in rows[0]:
        if key in ("dataset", "protocol", "repeat", "fold"):
            continue
        total = key in ("n", "n_duplicate") or key.endswith(
            ("_n_repeated", "_n_changed")
        )
        avg[key] = (sum if total else np.mean)([row[key] for row in rows])
    for arm in VARIANTS:
        avg[arm + "_sd"] = np.std([t[arm + "_bacc"] for t in rows], ddof=1)
        if name in TEXT:
            count = avg[arm + "_n_repeated"]
            avg[arm + "_conditional_change"] = (
                100 * avg[arm + "_n_changed"] / count if count else ""
            )
    avg["vs_paper"] = avg["v10_bacc"] - PAPER[name]
    for arm in ("v8", "v9"):
        avg["vs_" + arm] = avg["v10_bacc"] - avg[arm + "_bacc"]
    if protocol == "cv":
        for ref in ("v8_bacc", "v9_bacc", "nested", "frequency", "v10_static"):
            if ref in rows[0]:
                diff = np.array([q["v10_bacc"] - q[ref] for q in rows])
                _, avg[ref + "_delta_lo"], avg[ref + "_delta_hi"] = corrected(diff)
    return avg


def study(root, previous=False):
    folds, summary = [], []
    duplicates = json.loads((DATA / "duplicates.json").read_text())
    for name in PAPER:
        y = labels(root / "v8" / "cv", name)
        groups = np.arange(len(y))
        for ids in duplicates[name]:
            groups[ids] = ids[0]
        protocols = {"appendix": (range(401, 406), [0])} if previous else PROTOCOLS
        for protocol, (repeats, indices) in protocols.items():
            rows = [
                collect(root, name, y, groups, protocol, r, f)
                for r in repeats
                for f in indices
            ]
            folds.extend(rows)
            avg = summarize(name, protocol, rows)
            summary.append(avg)
            print(
                name,
                protocol,
                *(round(avg[v + "_bacc"], 3) for v in VARIANTS),
                flush=True,
            )
    prefix = "previous_" if previous else ""
    write(root / (prefix + "folds.csv"), folds)
    write(root / (prefix + "summary.csv"), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/tables"))
    parser.add_argument(
        "--previous",
        action="store_true",
        help="Score earlier A2 splits after the primary run",
    )
    args = parser.parse_args()
    study(args.root, args.previous)
