"""Step 5 — Datasets B & D: timing estimates via ATmega328P cycle model.

No board required: the per-layer split is a proportional cycle model
calibrated against the measured median `infer_us` in results/stream_log.csv
(INT16 firmware, 16 MHz).

Model:  cycles(layer) = macs * C_MAC + n_out * C_EPI
C_EPI (soft-float scale+bias epilogue per neuron) fixed at 150 cycles,
C_MAC solved so the predicted total matches the measurement.
Softmax budgeted at 5 exp() calls * ~300 cycles.

Dataset B additionally estimates a "conventional" (weights resident in SRAM,
no LPM) variant: ~4 cycles/weight faster, but flagged where the weight matrix
exceeds the Nano's 2048 B SRAM.

Outputs:
    experiments/results/dataset_d_timing.csv     (per-layer, current arch)
    experiments/results/dataset_b_ablation.csv   (conventional vs streamed)
    updates infer_us column of experiments/results/dataset_c_scaling.csv
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLK = 16_000_000
TOTAL_SRAM = 2048

LAYERS = [("Layer 1", 42 * 32, 32), ("Layer 2", 32 * 16, 16),
          ("Output", 16 * 5, 5)]
SOFTMAX_CYCLES = 5 * 300
C_EPI = 150
LPM_SAVING = 4  # cycles saved per weight if resident in SRAM


def median(vals):
    v = sorted(vals)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def measured_infer_us(log_path):
    vals = []
    with open(log_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                vals.append(int(row["infer_us"]))
            except (ValueError, KeyError):
                continue
    return median(vals) if vals else None


def layer_cycles(macs, n_out, c_mac):
    return macs * c_mac + n_out * C_EPI


def main():
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    meas_us = measured_infer_us(ROOT / "output" / "stream_log.csv")
    assert meas_us, "no stream_log.csv found"
    total_cycles = meas_us * 1e-6 * CLK - SOFTMAX_CYCLES
    sum_macs = sum(m for _, m, _ in LAYERS)
    sum_nout = sum(n for _, _, n in LAYERS)
    c_mac = (total_cycles - sum_nout * C_EPI) / sum_macs
    print(f"calibrated: measured={meas_us} us  C_MAC={c_mac:.1f} cyc")

    # Dataset D — per-layer timing (streamed, as deployed)
    rows = []
    remaining = meas_us
    for name, macs, n_out in LAYERS:
        us = layer_cycles(macs, n_out, c_mac) / CLK * 1e6
        rows.append([name, f"{us:.2f}", "estimated (cycle model)"])
        remaining -= us
    rows.append(["Softmax", f"{SOFTMAX_CYCLES / CLK * 1e6:.2f}", "estimated (cycle model)"])
    rows.append(["Total", f"{meas_us:.2f}", "measured (median infer_us, stream_log.csv)"])

    d_path = out_dir / "dataset_d_timing.csv"
    with open(d_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "time_us", "source"])
        w.writerows(rows)
    print(f"Saved {d_path}")

    # Dataset B — conventional (weights in SRAM) vs streamed (deployed)
    b_path = out_dir / "dataset_b_ablation.csv"
    with open(b_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "total_infer_us", "weight_sram_needed_bytes", "feasible_on_nano", "source"])
        conv_us = sum(layer_cycles(m, n, max(c_mac - LPM_SAVING, 1)) for _, m, n in LAYERS) \
            / CLK * 1e6 + SOFTMAX_CYCLES / CLK * 1e6
        # largest layer weight matrix must fit in SRAM alongside ~600 B runtime usage
        w0_bytes = 42 * 32 * 2
        feasible = "no" if w0_bytes > TOTAL_SRAM - 800 else "yes"
        w.writerow(["conventional (weights in SRAM)", f"{conv_us:.2f}", w0_bytes,
                    f"{feasible} - W0 alone is {w0_bytes} B vs {TOTAL_SRAM} B total",
                    "estimated (cycle model)"])
        w.writerow(["streamed (PROGMEM, deployed)", f"{meas_us:.2f}", 0, "yes",
                    "measured (median infer_us)"])
    print(f"Saved {b_path}")

    # Dataset C — fill infer_us estimates for scaled archs
    c_path = out_dir / "dataset_c_scaling.csv"
    if c_path.exists():
        with open(c_path, newline="") as f:
            data = list(csv.reader(f))
        header, body = data[0], data[1:]
        i_macs, i_inf = header.index("macs"), header.index("infer_us")
        # recompute properly (shape column has neuron counts)
        i_shape = header.index("shape")
        for row in body:
            dims = [int(x) for x in row[i_shape].split("x")]
            n_out = sum(dims[1:-1])
            row[i_inf] = f"{(int(row[i_macs]) * c_mac + n_out * C_EPI + SOFTMAX_CYCLES) / CLK * 1e6:.2f}"
        with open(c_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(body)
        print(f"Updated {c_path}")


if __name__ == "__main__":
    main()
