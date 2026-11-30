"""Step 7 — Dataset J: Pareto analysis across variants.

One row per model variant, all numbers measured:
  accuracy        — test.csv evaluation (C csv / model_comparison_all.csv)
  latency_ms      — timing-probe medians on the Nano (dataset_d_timing*.csv)
  flash_sketch    — full sketch bytes from arduino-cli compile (E csv)
  flash_model     — quantized weight+bias bytes from generated headers (C csv)
  static_sram     — compiler global-variable total (E csv)
  free_sram_min   — runtime free_ram minimum over stream logs (deployed only)
  peak_sram_used  — 2048 - free_sram_min (deployed only)
  confidence_mean — streaming confidence mean (deployed only)

"int16" is the current deployed architecture (42-32-16-5); float32 and int8
rows are the same architecture in different precisions.

Outputs:
    experiments/results/dataset_j_pareto.csv
    experiments/results/dataset_j_pareto.png
"""
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "experiments" / "results"

LOGS = {"float32": "stream_log_float.csv", "int16": "stream_log.csv",
        "int8": "stream_log_int8.csv"}
D_FILES = {  # probe timing CSVs for non-int16 precisions of the current arch
    "float32": "dataset_d_timing_current_float_timing.csv",
    "int8": "dataset_d_timing_current_int8_timing.csv",
}
# E-csv names for each pareto variant (deployed firmware where it exists)
E_NAME = {"small1": "small1", "small2": "small2", "large1": "large1",
          "large2": "large2", "float32": "float", "int16": "int16", "int8": "int8"}


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    pareto = {}

    # accuracy + latency + model-flash for scaled archs and current int16
    c_path = R / "dataset_c_scaling.csv"
    if c_path.exists():
        for row in read_csv_rows(c_path):
            name = "int16" if row["arch"] == "current" else row["arch"]
            d = pareto.setdefault(name, {})
            d["accuracy"] = float(row["test_accuracy"])
            d["latency_ms"] = round(float(row["infer_us"]) / 1000.0, 2)
            if row.get("flash_bytes"):
                d["flash_model"] = int(row["flash_bytes"].split()[0])

    # float32/int8: accuracy from comparison table, latency from their probes
    comp_path = ROOT / "output" / "model_comparison_all.csv"
    if comp_path.exists():
        for row in read_csv_rows(comp_path):
            try:
                acc = float(row["accuracy"])
            except ValueError:  # second (per-class) table shares column names
                continue
            if row.get("model") == "float":
                pareto.setdefault("float32", {})["accuracy"] = acc
            elif row.get("model") == "int8":
                pareto.setdefault("int8", {})["accuracy"] = acc
    for name, fname in D_FILES.items():
        p = R / fname
        if p.exists():
            total = next(float(r["time_us"]) for r in read_csv_rows(p)
                         if r["stage"] == "Total")
            pareto.setdefault(name, {})["latency_ms"] = round(total / 1000.0, 2)

    # memory (compile) + runtime stats per variant
    e_path = R / "dataset_e_memory.csv"
    if e_path.exists():
        for row in read_csv_rows(e_path):
            d = pareto.get({v: k for k, v in E_NAME.items()}.get(row["variant"], row["variant"]))
            if d is None:
                continue
            m, b = row["metric"], int(row["bytes"])
            if m == "flash_total":
                d["flash_sketch"] = b
            elif m == "global_sram_total":
                d["static_sram"] = b
            elif m == "free_sram":
                d["free_sram_min"] = b
            elif m == "peak_sram_used":
                d["peak_sram_used"] = b
    # probe-only variants: report free SRAM as the mirror of measured peak usage
    for d in pareto.values():
        if "peak_sram_used" in d and "free_sram_min" not in d:
            d["free_sram_min"] = 2048 - d["peak_sram_used"]

    # float32/int8 model bytes parsed from generated probe headers
    sys.path.insert(0, str(ROOT / "experiments" / "scripts"))
    from mem_report import model_flash_bytes
    for name, hdr in [("float32", ROOT / "experiments" / "firmware" / "current_float_timing" / "model.h"),
                      ("int8", ROOT / "experiments" / "firmware" / "current_int8_timing" / "model.h")]:
        if name in pareto and hdr.exists():
            pareto[name]["flash_model"] = model_flash_bytes(hdr)

    # streaming confidence means (deployed sessions)
    for name, log in LOGS.items():
        p = ROOT / "output" / log
        if not p.exists() or name not in pareto:
            continue
        conf = [float(r["confidence"]) for r in read_csv_rows(p)]
        if conf:
            pareto[name]["confidence_mean_pct"] = round(statistics.mean(conf), 2)

    cols = ["accuracy", "latency_ms", "flash_sketch", "flash_model",
            "static_sram", "free_sram_min", "peak_sram_used", "confidence_mean_pct"]
    out_path = R / "dataset_j_pareto.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant"] + cols)
        for name in ["small1", "small2", "int16", "large1", "large2", "float32", "int8"]:
            d = pareto.get(name, {})
            w.writerow([name] + [d.get(c, "") for c in cols])
    print(f"Saved {out_path}")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, d in sorted(pareto.items()):
        if "accuracy" not in d or "latency_ms" not in d:
            continue
        ax.scatter(d["latency_ms"], d["accuracy"] * 100, s=80)
        ax.annotate(name, (d["latency_ms"], d["accuracy"] * 100),
                    textcoords="offset points", xytext=(6, 4))
    ax.set(xlabel="Inference latency (ms, measured on Nano)",
           ylabel="Test accuracy (%)", title="Accuracy vs Latency Pareto",
           xlim=(0, 60))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = R / "dataset_j_pareto.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
