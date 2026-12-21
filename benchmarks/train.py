"""Load public tables and reconstruct matched outer training and evaluation splits."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from vibmask.tables.tabular import folds

HERE = Path(__file__).resolve().parent
DATA = HERE
PAPER = {
    "colon": 82.4,
    "lung": 95.34,
    "mfeat": 87.73,
    "cnae": 96.83,
    "prostate": 90.38,
    "relathe": 89.54,
    "tox": 91.63,
    "pcmac": 89.43,
}
A2 = dict(
    zip(
        PAPER,
        [
            (49, 13),
            (100, 97),
            (400, 1500),
            (280, 800),
            (70, 32),
            (271, 1084),
            (136, 35),
            (369, 1476),
        ],
    )
)
REPEATS = range(501, 504)
PROTOCOLS = {"cv": (REPEATS, range(5)), "appendix": (range(501, 506), range(1))}
VARIANTS = ("v8", "v9", "v10")
WIDTHS = {
    "colon": 2000,
    "lung": 3312,
    "mfeat": 76,
    "cnae": 856,
    "prostate": 5966,
    "relathe": 4322,
    "tox": 5748,
    "pcmac": 3289,
}


def load(name, folder):
    digests = json.loads((DATA / "inputs.json").read_text())[name]
    with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
        x, y = z["X"].astype("<f4"), z["y"].astype("<i8")
    for key, arr in (("X", x), ("y", y)):
        if hashlib.sha256(arr.tobytes()).hexdigest() != digests[key]:
            raise ValueError("Unexpected data or row order: " + name)
    return x, y


def split(name, y, r, f, protocol):
    if protocol == "cv":
        return list(folds(y, r))[f]
    assert protocol == "appendix" and f == 0
    n, m = A2[name]
    seed = 16200 + r
    fit, test = train_test_split(
        np.arange(len(y)), train_size=n, test_size=m, stratify=y, random_state=seed
    )
    a, b = train_test_split(fit, test_size=0.10, stratify=y[fit], random_state=seed)
    return seed, a, b, test
