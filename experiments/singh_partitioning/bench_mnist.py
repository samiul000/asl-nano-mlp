"""Collect Singh MNIST partition runs from the board.

    python bench_mnist.py --port COM5 --config fp32_flash_b1 --pass accuracy
    python bench_mnist.py --port COM5 --config int8_ram_b3 --pass latency --n 300
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.bench import open_serial, parse_packet, write_rows

FIELDS = ["infer_us", "t1", "l0_us", "l1_us", "l2_us", "l3_us",
          "peak_stack", "free_ram", "heap_peak"]


def make_frame(images, batch):
    payload = b"".join(struct.pack("<16f", *map(float, img)) for img in images)
    return b"\xAA\x55" + bytes([batch]) + payload + bytes([sum(payload) & 0xFF])


def to_fields(r):
    raw = r["_raw"]
    vals = raw[3:3 + len(FIELDS)]
    return dict(zip(FIELDS, vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--config", required=True)
    ap.add_argument("--session", default="s1")
    ap.add_argument("--pass", dest="which", choices=["accuracy", "latency"], required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=10.0)
    args = ap.parse_args()

    d = np.load(REPO / "dataset" / "mnist_hog_pca16.npz")
    X, y = d["test"], d["test_y"]
    if args.limit:
        X, y = X[:args.limit], y[:args.limit]

    ser, port = open_serial(args.port)
    print(f"connected {port} -> {args.config} {args.session} {args.which}")
    out = HERE / "results" / "raw_mnist" / f"{args.config}_{args.session}_{args.which}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["session", "idx", "gt", "pred"] + FIELDS + ["rtt_us"]
    rows = []

    if args.which == "accuracy":
        n_batches = math.ceil(len(X) / args.batch)
        for bi in range(n_batches):
            start = bi * args.batch
            images = [X[min(start + k, len(X) - 1)] for k in range(args.batch)]
            t0 = time.perf_counter()
            ser.write(make_frame(images, args.batch))
            r = None
            end = time.time() + args.deadline
            while time.time() < end:
                r = parse_packet(ser.readline().decode("utf-8", errors="ignore"))
                if r:
                    break
            rtt = (time.perf_counter() - t0) * 1e6
            if not r:
                print(f"timeout at batch {bi}", file=sys.stderr)
                break
            f = to_fields(r)
            for k in range(args.batch):
                idx = start + k
                if idx >= len(X):
                    break
                pred = int(r["_raw"][k])
                rows.append([args.session, idx, int(y[idx]), pred,
                             f["infer_us"], f["t1"], f["l0_us"], f["l1_us"],
                             f["l2_us"], f["l3_us"], f["peak_stack"], f["free_ram"],
                             f["heap_peak"], round(rtt, 1)])
            if bi and bi % 500 == 0:
                print(f"  {bi}/{n_batches} batches", flush=True)
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        write_rows(out, header, rows)
        ok = sum(1 for r in rows if r[2] == r[3])
        print(f"{ok}/{len(rows)} correct -> {out}")
        if len(rows) != len(X):
            sys.exit(f"incomplete run: {len(rows)}/{len(X)}")
    else:
        for i in range(args.n):
            images = [X[(i * args.batch + k) % len(X)] for k in range(args.batch)]
            t0 = time.perf_counter()
            ser.write(make_frame(images, args.batch))
            r = None
            end = time.time() + args.deadline
            while time.time() < end:
                r = parse_packet(ser.readline().decode("utf-8", errors="ignore"))
                if r:
                    break
            rtt = (time.perf_counter() - t0) * 1e6
            if not r:
                break
            f = to_fields(r)
            rows.append([args.session, i, -1, int(r["_raw"][0]),
                         f["infer_us"], f["t1"], f["l0_us"], f["l1_us"], f["l2_us"],
                         f["l3_us"], f["peak_stack"], f["free_ram"], f["heap_peak"],
                         round(rtt, 1)])
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        write_rows(out, header, rows)
        print(f"{len(rows)} latency samples -> {out}")
        if len(rows) != args.n:
            sys.exit(f"incomplete run: {len(rows)}/{args.n}")


if __name__ == "__main__":
    main()
