"""Aggregate multi-seed results: per-topology mean +/- SD, collapse stats.

Reads:
    experiments/results/dataset_c_multiseed.csv   (arch, seed, val_acc, test_acc)
Extends (adds columns, keeps point columns for traceability):
    experiments/results/dataset_c_scaling.csv     (+ accuracy_mean/sd/min/max, n_collapsed)
    experiments/results/dataset_j_pareto.csv      (+ accuracy_mean/sd)
"""
import csv
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COLLAPSE_THR = 0.5  # test_acc below this = collapsed run (near chance)


def main():
    ms_path = ROOT / "experiments" / "results" / "dataset_c_multiseed.csv"
    rows = list(csv.DictReader(open(ms_path, newline="")))
    by_arch = {}
    for r in rows:
        by_arch.setdefault(r["arch"], []).append(float(r["test_acc"]))

    stats = {}
    print(f"{'arch':<8} {'n':>2} {'mean':>7} {'sd':>7} {'min':>7} {'max':>7} "
          f"{'collapsed':>9} {'conv_mean':>9} {'binom_SE':>8}")
    for arch in ["small1", "small2", "current", "large1", "large2"]:
        accs = by_arch[arch]
        mean = statistics.mean(accs)
        sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
        conv = [a for a in accs if a >= COLLAPSE_THR]
        conv_mean = statistics.mean(conv) if conv else 0.0
        conv_sd = statistics.stdev(conv) if len(conv) > 1 else 0.0
        n_col = sum(1 for a in accs if a < COLLAPSE_THR)
        # binomial SE of the mean accuracy on n=1507 test samples
        se = math.sqrt(mean * (1 - mean) / 1507)
        stats[arch] = dict(mean=mean, sd=sd, min=min(accs), max=max(accs),
                           n_collapsed=n_col, conv_mean=conv_mean, conv_sd=conv_sd)
        print(f"{arch:<8} {len(accs):>2} {mean:>7.4f} {sd:>7.4f} {min(accs):>7.4f} "
              f"{max(accs):>7.4f} {n_col:>9} {conv_mean:>9.4f} {se:>8.4f}")

    # --- extend dataset_c_scaling.csv ---
    sc_path = ROOT / "experiments" / "results" / "dataset_c_scaling.csv"
    sc_rows = list(csv.DictReader(open(sc_path, newline="")))
    with open(sc_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "shape", "params", "macs", "test_accuracy",
                    "infer_us", "flash_bytes",
                    "accuracy_mean", "accuracy_sd", "accuracy_min",
                    "accuracy_max", "n_collapsed"])
        for r in sc_rows:
            s = stats[r["arch"]]
            w.writerow([r["arch"], r["shape"], r["params"], r["macs"],
                        r["test_accuracy"], r["infer_us"], r["flash_bytes"],
                        f"{s['mean']:.4f}", f"{s['sd']:.4f}",
                        f"{s['min']:.4f}", f"{s['max']:.4f}", s["n_collapsed"]])
    print(f"Extended {sc_path}")

    # --- extend dataset_j_pareto.csv (arch rows only; precision rows untouched) ---
    pj_path = ROOT / "experiments" / "results" / "dataset_j_pareto.csv"
    pj_rows = list(csv.DictReader(open(pj_path, newline="")))
    arch_of = {"small1": "small1", "small2": "small2", "int16": "current",
               "large1": "large1", "large2": "large2"}
    with open(pj_path, "w", newline="") as f:
        fieldnames = list(pj_rows[0].keys())
        if "accuracy_mean" not in fieldnames:
            fieldnames += ["accuracy_mean", "accuracy_sd"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in pj_rows:
            if r["variant"] in arch_of:
                s = stats[arch_of[r["variant"]]]
                r["accuracy_mean"] = f"{s['mean']:.4f}"
                r["accuracy_sd"] = f"{s['sd']:.4f}"
            else:
                r.setdefault("accuracy_mean", "")
                r.setdefault("accuracy_sd", "")
            w.writerow(r)
    print(f"Extended {pj_path}")


if __name__ == "__main__":
    main()
