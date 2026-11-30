"""Step 5 (real measurements) — replay packets to the timing-probe firmware
and record per-layer inference times.

Firmware: experiments/firmware/sign_language_nano_timing (INT16 model)
Response: {sign,infer_us,l0_us,l1_us,l2_us,sm_us,confidence,fps,free_ram}

Outputs:
    experiments/results/dataset_d_timing.csv   (overwritten with measurements)
    experiments/results/dataset_b_ablation.csv (streamed total refreshed)
    experiments/results/timing_probe_raw.csv   (per-sample log)
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stream import find_arduino_port

R = ROOT / "experiments" / "results"


def parse_response(line):
    line = line.strip()
    if not (line.startswith("{") and line.endswith("}")):
        return None
    if line == "{boot}":
        return None
    parts = line[1:-1].split(",")
    # {sign,infer,l0,l1,l2,sm,conf} | ...{,fps,ram} | ...{,fps,ram,stk}
    if len(parts) < 7:
        return None
    try:
        r = {"sign": parts[0], "infer_us": int(parts[1]), "l0": int(parts[2]),
             "l1": int(parts[3]), "l2": int(parts[4]), "sm": int(parts[5]),
             "confidence": float(parts[6])}
        if len(parts) >= 9:
            r["free_ram"] = int(parts[8])
        if len(parts) >= 10:
            r["peak_stack"] = int(parts[9])
        return r
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--label", default=None,
                    help="result label; writes dataset_d_timing_<label>.csv and raw log")
    args = ap.parse_args()

    port = args.port or find_arduino_port()
    assert port, "no serial port found"
    import serial
    ser = serial.Serial(port, args.baud, timeout=2)
    print(f"Connected to {port}")
    ser.reset_input_buffer()
    time.sleep(2.0)  # bootloader handoff / boot message

    # synthetic feature vector in the normal 0-1000 range
    feats = [500] * 42
    cs = sum(feats) % 100
    packet = "<" + ",".join(map(str, feats)) + f",{cs}>\n"

    rows, bad = [], 0
    for i in range(args.n):
        ser.reset_input_buffer()
        ser.write(packet.encode())
        deadline = time.time() + 2.0
        resp = None
        while time.time() < deadline:
            line = ser.readline().decode("utf-8", errors="ignore")
            resp = parse_response(line)
            if resp:
                break
        if not resp:
            bad += 1
            if bad >= 20:
                print("aborting: 20 consecutive timeouts — wrong firmware or port?")
                break
            continue
        rows.append(resp)

    ser.close()
    print(f"collected {len(rows)} samples ({bad} timeouts)")
    if not rows:
        print("NO RESPONSES - firmware did not run (crash/hang?). "
              "Reflash a working sketch before probing again.")
        sys.exit(2)

    def med(key):
        return statistics.median(r[key] for r in rows)

    l0, l1, l2, sm = med("l0"), med("l1"), med("l2"), med("sm")
    total = med("infer_us")
    R.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.label}" if args.label else ""
    with open(R / f"timing_probe_raw{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["infer_us", "l0_us", "l1_us", "l2_us", "sm_us", "confidence",
                    "free_ram", "peak_stack"])
        for r in rows:
            w.writerow([r["infer_us"], r["l0"], r["l1"], r["l2"], r["sm"],
                        r["confidence"], r.get("free_ram", ""), r.get("peak_stack", "")])

    d_path = R / (f"dataset_d_timing{suffix}.csv" if args.label else "dataset_d_timing.csv")
    with open(d_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "time_us", "source"])
        w.writerow(["Layer 1", f"{l0:.1f}", "measured (timing firmware, median of n=%d)" % len(rows)])
        w.writerow(["Layer 2", f"{l1:.1f}", "measured"])
        w.writerow(["Output", f"{l2:.1f}", "measured"])
        w.writerow(["Softmax", f"{sm:.1f}", "measured"])
        w.writerow(["Total", f"{total:.1f}", "measured"])
    print(f"Saved {d_path}")
    print(f"  Layer1={l0:.0f}us Layer2={l1:.0f}us Output={l2:.0f}us Softmax={sm:.0f}us Total={total:.0f}us")
    if rows and "free_ram" in rows[-1]:
        fr = statistics.median(r["free_ram"] for r in rows if "free_ram" in r)
        ps = max(r["peak_stack"] for r in rows if "peak_stack" in r)
        print(f"  free_ram={fr:.0f}B peak_stack={ps}B")
    else:
        fr = ps = None

    # refresh streamed total in the ablation table only for the base INT16 probe
    b_path = R / "dataset_b_ablation.csv"
    if not args.label and b_path.exists():
        with open(b_path, newline="") as f:
            data = list(csv.reader(f))
        for row in data[1:]:
            if row and row[0].startswith("streamed"):
                row[1] = f"{total:.2f}"
                row[4] = "measured (timing firmware)"
        with open(b_path, "w", newline="") as f:
            csv.writer(f).writerows(data)
        print(f"Updated {b_path}")


if __name__ == "__main__":
    main()
