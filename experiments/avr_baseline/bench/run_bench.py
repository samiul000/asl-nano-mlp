"""Collect one (variant, session, pass) run from the board.

  python bench/run_bench.py --variant k0 --session s1 --pass accuracy
  python bench/run_bench.py --variant k0 --session s1 --pass latency --n 300

Writes results/raw/<variant>_<session>_<pass>.csv. Exits non-zero if the board
does not answer; it never fills in missing rows.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.bench import (LABELS, load_asl_split, open_serial, send_ints,
                          write_rows)

FIELDS = ["sign", "infer_us", "total_us", "l0_us", "l1_us", "l2_us", "sm_us",
          "conf", "fps", "free_ram", "peak_stack", "copy_us",
          "t1_infer", "t1_l0", "t1_l1", "t1_l2", "t1_sm"]


def to_dict(r):
    d = {}
    for i, k in enumerate(FIELDS):
        d[k] = r["_raw"][i] if i < len(r["_raw"]) else ""
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--session", default="s1")
    ap.add_argument("--pass", dest="which", choices=["accuracy", "latency"], required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--deadline", type=float, default=3.0)
    ap.add_argument("--out", default=None,
                    help="write here instead of results/raw/ (used by the LogNNet runner)")
    args = ap.parse_args()

    ser, port = open_serial(args.port)
    print(f"connected {port} -> {args.variant} {args.session} {args.which}")
    out = (Path(args.out) if args.out else
           HERE / "results" / "raw" / f"{args.variant}_{args.session}_{args.which}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.which == "accuracy":
        X, y = load_asl_split(REPO / "dataset" / "test.csv")
        rows = []
        for i, (feat, gt) in enumerate(zip(X, y)):
            r = send_ints(ser, feat, deadline=args.deadline)
            if not r:
                print(f"timeout at sample {i}; wrote {len(rows)} rows", file=sys.stderr)
                break
            d = to_dict(r)
            rows.append([args.session, i, LABELS[gt], d["sign"], d["conf"],
                         d["infer_us"], d["t1_infer"]])
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        write_rows(out, ["session", "sample_idx", "gt", "pred", "conf",
                         "infer_us", "t1_infer"], rows)
        ok = sum(1 for row in rows if row[2] == row[3])
        print(f"{ok}/{len(rows)} correct -> {out}")
        if len(rows) != len(X):
            sys.exit(f"incomplete run: {len(rows)}/{len(X)}")
    else:
        feats = [500] * 42
        rows = []
        t_start = time.time()
        for _ in range(args.n):
            r = send_ints(ser, feats, deadline=args.deadline)
            if not r:
                print(f"timeout after {len(rows)} responses", file=sys.stderr)
                break
            d = to_dict(r)
            rows.append([d[k] for k in FIELDS])
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        write_rows(out, FIELDS, rows)
        print(f"{len(rows)} latency samples in {time.time() - t_start:.1f}s -> {out}")
        if len(rows) != args.n:
            sys.exit(f"incomplete run: {len(rows)}/{args.n}")


if __name__ == "__main__":
    main()
