"""Rebuild the two UCI tables for the VIBMask experiment. Requires only NumPy."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

UCI = {
    "mfeat": {
        "source": "https://archive.ics.uci.edu/static/public/72/multiple+features.zip",
        "member": "mfeat-fou",
        "member_sha256": "d2bed48a4d302efe77bd80d52e16a211e99efe6fee9baf1c28dcc199c43c50ad",
        "shape": (2000, 76),
        "counts": [200] * 10,
        "source_page": "https://archive.ics.uci.edu/dataset/72/multiple+features",
        "credit": "R. Duin (1998). Multiple Features. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5HC70",
        "changes": "Only Fourier coefficients. Labels from the consecutive blocks of 200 rows as documented in mfeat.info. X float32, y int64.",
    },
    "cnae": {
        "source": "https://archive.ics.uci.edu/static/public/233/cnae+9.zip",
        "member": "CNAE-9.data",
        "member_sha256": "fec557bade36db8d35b29596d73eab7fd88c26f75f0ba07ee69636614c5d6055",
        "shape": (1080, 856),
        "counts": [120] * 9,
        "source_page": "https://archive.ics.uci.edu/dataset/233/cnae+9",
        "credit": "P. Ciarelli and E. Oliveira (2009). CNAE-9. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C51G7P",
        "changes": "Removed the category column from X. Labels shifted from 1-9 to 0-8 as documented in CNAE-9.names. X float32, y int64.",
    },
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(name: str, out: Path, archives: Path | None) -> dict:
    spec = UCI[name]
    local = spec["source"].split("/")[-2] + ".zip"
    if archives is None:
        with urlopen(spec["source"], timeout=90) as response:
            archive = response.read()
    else:
        archive = (archives / local).read_bytes()
    with ZipFile(io.BytesIO(archive)) as zf:
        payload = zf.read(spec["member"])
    if digest(payload) != spec["member_sha256"]:
        raise ValueError(f"{name}: source member checksum mismatch")
    if name == "mfeat":
        x = np.loadtxt(io.BytesIO(payload), dtype="<f4")
        y = np.repeat(np.arange(10, dtype="<i8"), 200)
    else:
        raw = np.loadtxt(io.BytesIO(payload), dtype="<f4", delimiter=",")
        x = raw[:, 1:].copy()
        y = raw[:, 0].astype("<i8") - 1
    if tuple(x.shape) != spec["shape"] or not np.isfinite(x).all():
        raise ValueError(f"{name}: invalid input feature matrix")
    if np.bincount(y).tolist() != spec["counts"]:
        raise ValueError(f"{name}: invalid class counts")
    dest = out / f"{name}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, X=x, y=y)
    with np.load(tmp, allow_pickle=False) as ds:
        if not (np.array_equal(ds["X"], x) and np.array_equal(ds["y"], y)):
            raise ValueError(f"{name}: NPZ verification failed")
    os.replace(tmp, dest)
    print(f"{name} {x.shape} {np.bincount(y).tolist()} -> {dest}")
    return {
        **spec,
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "archive_sha256": digest(archive),
        "npz_sha256": digest(dest.read_bytes()),
        "X_sha256_le_row_major": digest(x.tobytes()),
        "y_sha256_le_row_major": digest(y.tobytes()),
        "nonzero_entries": int(np.count_nonzero(x)),
        "n_unique_X": len(np.unique(x, axis=0)),
        "n_unique_X_y": len(np.unique(np.column_stack([x, y]), axis=0)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/data"))
    parser.add_argument(
        "--archives", type=Path, help="Offline folder with 72.zip and 233.zip"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = {n: build(n, args.out, args.archives) for n in UCI}
    (args.out / "uci_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
