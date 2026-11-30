"""Collect one LogNNet (config, session, pass) run from the board."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.bench import LABELS, load_asl_split, open_serial, send_ints, write_rows

FIELDS = ["sign", "conf", "infer_us", "l0_us", "l1_us", "l2_us", "sm_us",
          "peak_stack", "free_ram", "t1_infer", "t1_l0", "t1_l1", "t1_l2"]


def to_dict(r):
    return {k: (r["_raw"][i] if i < len(r["_raw"]) else "") for i, k in enumerate(FIELDS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--session", default="s1")
    ap.add_argument("--pass", dest="which", choices=["accuracy", "latency"], required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--deadline", type=float, default=10.0,
                    help="L0/L1 at P=30 are slow; keep this generous")
    args = ap.parse_args()

    ser, port = open_serial(args.port)
    print(f"connected {port} -> {args.variant} {args.session} {args.which}")
    out = HERE / "results" / "raw" / f"{args.variant}_{args.session}_{args.which}.csv"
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
        if len({row[3] for row in rows}) == 1:
            print(f"WARNING: all {len(rows)} predictions are '{rows[0][3]}' "
                  f"- check the input mapping and PROGMEM casts", file=sys.stderr)
        if len(rows) != len(X):
            sys.exit(f"incomplete run: {len(rows)}/{len(X)}")
    else:
        feats = [500] * 42
        rows = []
        for _ in range(args.n):
            r = send_ints(ser, feats, deadline=args.deadline)
            if not r:
                break
            d = to_dict(r)
            rows.append([d[k] for k in FIELDS])
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        write_rows(out, FIELDS, rows)
        print(f"{len(rows)} latency samples -> {out}")
        if len(rows) != args.n:
            sys.exit(f"incomplete run: {len(rows)}/{args.n}")


if __name__ == "__main__":
    main()
