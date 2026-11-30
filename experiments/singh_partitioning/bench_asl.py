"""Collect Singh ASL partition runs from the board."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.bench import LABELS, load_asl_split, open_serial, send_ints, write_rows

FIELDS = ["sign", "conf", "infer_us", "l0_us", "l1_us", "l2_us", "sm_us",
          "peak_stack", "free_ram", "t1_infer", "t1_sm"]


def to_dict(r):
    return {k: (r["_raw"][i] if i < len(r["_raw"]) else "") for i, k in enumerate(FIELDS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--config", required=True)
    ap.add_argument("--session", default="s1")
    ap.add_argument("--pass", dest="which", choices=["accuracy", "latency"], required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ser, port = open_serial(args.port)
    print(f"connected {port} -> {args.config} {args.session} {args.which}")
    out = HERE / "results" / "raw_asl" / f"{args.config}_{args.session}_{args.which}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.which == "accuracy":
        X, y = load_asl_split(REPO / "dataset" / "test.csv")
        if args.limit:
            X, y = X[:args.limit], y[:args.limit]
        rows = []
        for i, (feat, gt) in enumerate(zip(X, y)):
            r = send_ints(ser, feat, deadline=5.0)
            if not r:
                print(f"timeout at sample {i}", file=sys.stderr)
                break
            d = to_dict(r)
            rows.append([args.session, i, LABELS[gt], d["sign"], d["conf"],
                         d["infer_us"], d["t1_infer"]])
        ser.close()
        if not rows:
            sys.exit("no responses")
        write_rows(out, ["session", "idx", "gt", "pred", "conf", "infer_us", "t1_infer"], rows)
        ok = sum(1 for r in rows if r[2] == r[3])
        print(f"{ok}/{len(rows)} correct -> {out}")
        if len(rows) != len(X):
            sys.exit(f"incomplete run: {len(rows)}/{len(X)}")
    else:
        feats = [500] * 42
        rows = []
        for i in range(args.n):
            r = send_ints(ser, feats, deadline=5.0)
            if not r:
                break
            d = to_dict(r)
            rows.append([i] + [d[k] for k in FIELDS])
        ser.close()
        if not rows:
            sys.exit("no responses")
        write_rows(out, ["idx"] + FIELDS, rows)
        print(f"{len(rows)} latency samples -> {out}")
        if len(rows) != args.n:
            sys.exit(f"incomplete run: {len(rows)}/{args.n}")


if __name__ == "__main__":
    main()
