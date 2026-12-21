"""Fetch six ASU scikit-feature datasets, verify their bytes and remap labels.

Run python fetch_scikit.py --out ./realdata
The optional --source-dir argument can point to existing .mat files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse import issparse

SOURCE = "https://jundongl.github.io/scikit-feature/datasets.html"
BASE = "https://jundongl.github.io/scikit-feature/files/datasets/"
DATA = {
    "colon": (
        "colon.mat",
        (62, 2000),
        [40, 22],
        "ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f",
    ),
    "prostate": (
        "Prostate_GE.mat",
        (102, 5966),
        [50, 52],
        "050b598534dbc662f23e30f39b41354b61d02ab8567837bcf9b1091c1c636ab4",
    ),
    "tox": (
        "TOX_171.mat",
        (171, 5748),
        [45, 45, 39, 42],
        "f52f57e61775b7830c84750456d7fadfd220d1cc8eed26419c3390eb9216cc84",
    ),
    "lung": (
        "lung.mat",
        (197, 3312),
        [139, 17, 21, 20],
        "ecd10b5edd8bd5c710ffb4c0c90c832d6279124331c16b8e71e82ba6f0db4f79",
    ),
    "relathe": (
        "RELATHE.mat",
        (1427, 4322),
        [779, 648],
        "1091fe26c721aa69ddc5ce3ebcef54e03565809cae07e1769cef45ad23ab28d0",
    ),
    "pcmac": (
        "PCMAC.mat",
        (1943, 3289),
        [982, 961],
        "9999dfccf97ab88f87127dd3457da436acb75cda9f0af4750e7cae5fe1a31b25",
    ),
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def acquire(path: Path, url: str, expected: str) -> None:
    if path.exists():
        if sha(path.read_bytes()) != expected:
            raise ValueError(f"Checksum mismatch for existing file {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if sha(raw) != expected:
        raise ValueError(f"Checksum mismatch for download {url}")
    path.write_bytes(raw)


def prepare(name: str, out: Path, source_dir: Path) -> dict:
    filename, shape, counts, checksum = DATA[name]
    path = source_dir / filename
    url = BASE + filename
    acquire(path, url, checksum)
    mat = loadmat(path)
    raw = mat["X"]
    x = np.array(raw.toarray() if issparse(raw) else raw, dtype="<f4", order="C")
    labels = np.asarray(mat["Y"]).ravel()
    raw_counts = np.unique(labels, return_counts=True)
    note = "All source rows and columns retained in original order."
    if name == "lung":
        # The supplement lists 197 subjects and four classes.
        keep = labels != 5
        x, labels = x[keep], labels[keep]
        note = (
            "Excluded the six rows of class 5 to reconstruct the 197-row, "
            "four-class version. The original row indices are not available."
        )
    elif name in ("pcmac", "relathe"):
        note = (
            "Used all source rows. The smaller subset specified in the "
            "technical appendix has no published row indices."
        )
    levels, encoded = np.unique(labels, return_inverse=True)
    y = encoded.astype("<i8")
    if (
        x.shape != shape
        or np.bincount(y).tolist() != counts
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Unexpected source data for {name}")
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{name}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as old:
            if (
                old["X"].dtype != x.dtype
                or old["y"].dtype != y.dtype
                or not np.array_equal(x, old["X"])
                or not np.array_equal(y, old["y"])
            ):
                raise ValueError(f"{target} has different contents")
    else:
        np.savez_compressed(target, X=x, y=y)
    return {
        "dataset": name,
        "source": url,
        "source_sha256": checksum,
        "source_shape": list(raw.shape),
        "source_labels": raw_counts[0].tolist(),
        "source_counts": raw_counts[1].tolist(),
        "prepared_shape": list(shape),
        "original_labels_in_encoded_order": levels.tolist(),
        "counts": counts,
        "X_le_float32_c_sha256": sha(x.tobytes()),
        "y_le_int64_c_sha256": sha(y.tobytes()),
        "notes": note,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/data"))
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    source = args.source_dir or args.out / "raw"
    records = []
    for name in DATA:
        records.append(prepare(name, args.out, source))
        print(f"Verified {name} {records[-1]['prepared_shape']}", flush=True)
    manifest = {"index": SOURCE, "datasets": records}
    (args.out / "scikit_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
