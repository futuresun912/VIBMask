"""Audit saved rows and masks, re-fit position probes, and compute paired results."""

import csv
import hashlib
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import t as student
from sklearn.linear_model import RidgeClassifier
from train import DATA


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)


def bacc(y, pred):
    assert (
        pred.shape == y.shape
        and pred.dtype.kind in "iu"
        and np.isin(pred, np.unique(y)).all()
    )
    return 100 * np.mean(np.bincount(y, weights=pred == y) / np.bincount(y))


def labels(folder, name):
    rec = []
    for f in range(5):
        with np.load(folder / f"{name}_501_{f}.npz") as z:
            rec.extend(zip(z["test"], z["y"]))
    rec.sort()
    assert [int(i) for i, _ in rec] == list(range(len(rec)))
    y = np.array([v for _, v in rec], dtype="<i8")
    assert (
        hashlib.sha256(y.tobytes()).hexdigest()
        == json.loads((DATA / "inputs.json").read_text())[name]["y"]
    )
    return y


def position_score(m, y, h, truth):
    sparse = m.shape[0] > 600 and m.shape[1] > 700
    x, t = (csr_matrix(m), csr_matrix(h)) if sparse else (m, h)
    probe = RidgeClassifier(
        alpha=5,
        class_weight="balanced",
        solver="lsqr" if sparse else "cholesky",
        max_iter=250,
    )
    return bacc(truth, probe.fit(x, y).predict(t))


def corrected(values):
    n = len(values)
    radius = student.ppf(0.975, n - 1) * np.std(values, ddof=1) * np.sqrt(1 / n + 0.25)
    return np.mean(values), np.mean(values) - radius, np.mean(values) + radius
