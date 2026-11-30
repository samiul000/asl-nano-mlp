"""Benchmark the direct-flash reference AND the block-buffered firmware over serial.

Both firmwares share one protocol, matching the TinyMaix probe:

  {sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,peak_stack}
  Baseline C appends: ,copy_us,block_k,alloc_bytes

  prep_us (preprocessing) is derivable as total_us - infer_us. The int16 models
  consume the parsed features directly, so prep_us is 0 for both; total_us equals
  infer_us. submit_us = total_us + sm_us is the end-to-end figure.

Two passes:
  accuracy : send every sample in the test split ONCE, record the predicted
             sign -> results/serial_logs/bb_accuracy_<label>.csv
  latency  : send one fixed vector N times, record timing fields
             -> results/serial_logs/bb_latency_<label>.csv

Requires the board attached. Nothing here invents numbers: if no port is found or
the firmware does not answer, it exits non-zero.

Usage:
    python bench/run_bench.py --pass accuracy --label reference
    python bench/run_bench.py --pass latency  --label reference --n 300
    python bench/run_bench.py --pass accuracy --label k1
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root (mlp_nano)
BB = Path(__file__).resolve().parents[1]            # block_buffer_baseline

LABELS = ["A", "B", "C", "D", "E"]


def find_arduino_port():
    """Local port finder so the bench does not need stream.py (and its cv2/mediapipe)."""
    import serial.tools.list_ports
    ports = serial.tools.list_ports.comports()
    for p in ports:
        name = p.description.lower()
        if any(k in name for k in ["arduino", "usbserial", "ch340", "cp210", "ftdi"]):
            return p.device
    return ports[0].device if ports else None


def parse_response(line):
    line = line.strip()
    if not (line.startswith("{") and line.endswith("}")):
        return None
    parts = line[1:-1].split(",")
    if len(parts) < 9 or parts[0] in ("boot", "init"):
        return None
    try:
        r = {"sign": parts[0], "infer_us": int(parts[1]), "total_us": int(parts[2]),
             "l0": int(parts[3]), "l1": int(parts[4]), "l2": int(parts[5]),
             "sm": int(parts[6]), "confidence": float(parts[7])}
        if len(parts) >= 10 and parts[9] != "":
            r["free_ram"] = int(parts[9])
        if len(parts) >= 11 and parts[10] != "":
            r["peak_stack"] = int(parts[10])
        if len(parts) >= 12 and parts[11] != "":
            r["copy_us"] = int(parts[11])
        if len(parts) >= 13 and parts[12] != "":
            r["block_k"] = int(parts[12])
        if len(parts) >= 14 and parts[13] != "":
            r["alloc_bytes"] = int(parts[13])
        return r
    except ValueError:
        return None


def load_test():
    X, y = [], []
    with open(ROOT / "dataset" / "test.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            X.append([int(round(float(v))) for v in row[:42]])
            y.append(LABELS.index(row[42].strip().upper()))
    return X, y


def roundtrip(ser, feats, deadline=2.0):
    cs = sum(feats) % 100
    ser.reset_input_buffer()
    ser.write(("<" + ",".join(map(str, feats)) + f",{cs}>\n").encode())
    end = time.time() + deadline
    while time.time() < end:
        r = parse_response(ser.readline().decode("utf-8", errors="ignore"))
        if r:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--pass", dest="which", choices=["accuracy", "latency"], required=True)
    ap.add_argument("--label", default="reference")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    from serial.tools import list_ports  # noqa: F401  (fail early if pyserial missing)
    port = args.port or find_arduino_port()
    if not port:
        sys.exit("no serial port found - attach the Nano and retry")
    import serial
    ser = serial.Serial(port, args.baud, timeout=2)
    print(f"connected {port}")
    time.sleep(2.0)

    outdir = BB / "results" / "serial_logs"
    outdir.mkdir(parents=True, exist_ok=True)

    if args.which == "accuracy":
        X, y = load_test()
        rows = []
        for i, (feat, gt) in enumerate(zip(X, y)):
            r = roundtrip(ser, feat)
            if not r:
                print(f"timeout at sample {i}")
                break
            rows.append((i, gt, r))
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        path = outdir / f"bb_accuracy_{args.label}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_idx", "ground_truth", "gt_label", "pred_label", "conf", "infer_us"])
            for i, gt, r in rows:
                w.writerow([i, gt, LABELS[gt], r["sign"], r["confidence"], r["infer_us"]])
        correct = sum(1 for _, gt, r in rows if r["sign"] == LABELS[gt])
        print(f"{correct}/{len(rows)} correct on {len(rows)} samples -> {path}")

    else:
        feats = [500] * 42
        rows = []
        for _ in range(args.n):
            r = roundtrip(ser, feats)
            if r:
                rows.append(r)
        ser.close()
        if not rows:
            sys.exit("no responses - firmware not running?")
        path = outdir / f"bb_latency_{args.label}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["infer_us", "total_us", "l0_us", "l1_us", "l2_us", "sm_us",
                        "confidence", "free_ram", "peak_stack", "copy_us", "block_k", "alloc_bytes"])
            for r in rows:
                w.writerow([r["infer_us"], r["total_us"], r["l0"], r["l1"], r["l2"], r["sm"],
                            r["confidence"], r.get("free_ram", ""), r.get("peak_stack", ""),
                            r.get("copy_us", ""), r.get("block_k", ""), r.get("alloc_bytes", "")])
        print(f"{len(rows)} latency samples -> {path}")


if __name__ == "__main__":
    main()
