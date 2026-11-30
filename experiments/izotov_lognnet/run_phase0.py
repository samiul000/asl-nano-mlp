"""Run the unmodified Izotov MNIST sketch on the board (Phase 0).

Sends 784 raw MNIST bytes per image and reads the single digit character the
sketch prints. The sketch is a byte-identical copy of the pinned upstream
(see PROVENANCE.md), built as-is.

    python run_phase0.py --port COM5 --n 100
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.bench import open_serial
from common.mnist import load_mnist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--deadline", type=float, default=10.0)
    args = ap.parse_args()

    images, labels = load_mnist(kind="test")
    images, labels = images[:args.n], labels[:args.n]

    ser, port = open_serial(args.port)
    print(f"connected {port}; {len(images)} MNIST test images")
    rows = []
    for i, (img, gt) in enumerate(zip(images, labels)):
        ser.write(img.tobytes())
        ser.flush()
        ser.timeout = args.deadline
        ch = ser.read(1)
        if not ch:
            print(f"timeout at image {i}", file=sys.stderr)
            break
        pred = ch.decode("ascii", errors="ignore")
        rows.append([i, int(gt), pred, int(pred) if pred.isdigit() else ""])
    ser.close()

    out = HERE / "results" / "phase0_device.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "gt", "pred_char", "pred"])
        w.writerows(rows)
    if not rows:
        sys.exit("no responses")
    ok = sum(1 for r in rows if r[1] == r[3])
    print(f"{ok}/{len(rows)} correct -> {out}")
    if len(rows) != len(images):
        sys.exit(f"incomplete run: {len(rows)}/{len(images)}")


if __name__ == "__main__":
    main()
