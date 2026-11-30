"""Check that the normalisation constants in LogNNet.h are reproducible from the
algorithm: run the shipped reservoir on MNIST train, derive min/max/mean with the
integer scaling used by the firmware, and compare with the shipped arrays.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(HERE))

from common.mnist import load_mnist
from reference import parse_header, reservoir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10000)
    args = ap.parse_args()

    c = parse_header()
    images, _ = load_mnist(kind="train")
    images = images[:args.limit]

    Y = np.empty((len(images), c["S"] + 1), dtype=np.float32)
    Y[:, 0] = 255.0
    Y[:, 1:] = images.astype(np.float32)
    Sh = reservoir(Y, c["P"], c["A"], c["B"], c["r"])

    lo = np.rint(Sh[:, 1:].min(axis=0) * 100).astype(np.int32)
    hi = np.rint(Sh[:, 1:].max(axis=0) * 100).astype(np.int32)
    cen = (Sh[:, 1:] - lo / 100.0) / (hi / 100.0 - lo / 100.0) - 0.5
    mean = np.rint(cen.mean(axis=0) * 10000).astype(np.int32)

    def cmp(name, mine, shipped):
        d = np.abs(mine.astype(np.int64) - shipped.astype(np.int64))
        return {
            "shipped": shipped.tolist(),
            "derived": mine.tolist(),
            "mean_abs_diff": float(d.mean()),
            "max_abs_diff": int(d.max()),
            "units": name,
        }

    res = {
        "n_images": int(len(images)),
        "note": "meanH is the mean of the [0,1]-normalised, -0.5-centred reservoir "
                "output, scaled by 1e4; residual differences are consistent with a "
                "different training subset",
        "minH": cmp("x100", lo, c["minH"]),
        "maxH": cmp("x100", hi, c["maxH"]),
        "meanH": cmp("x10000", mean, c["meanH"]),
    }
    out = HERE / "results" / "phase1_constants.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    for k in ("minH", "maxH", "meanH"):
        r = res[k]
        print(f"{k}: mean|diff|={r['mean_abs_diff']:.2f} max|diff|={r['max_abs_diff']} "
              f"(shipped range {min(r['shipped'])}..{max(r['shipped'])})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
