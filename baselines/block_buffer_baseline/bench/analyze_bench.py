"""Build the Baseline C benchmark CSV from build logs, serial logs, and the
host validation result.

Reports static SRAM, loop-sampled peak SRAM, and the stack-paint high-water mark
as three separate quantities. Leaves any measurement with no backing log blank.
Never invents numbers.

Usage:
    python bench/analyze_bench.py
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

BB = Path(__file__).resolve().parents[1]
RES = BB / "results"
LOGS = RES / "build_logs"
SER = RES / "serial_logs"

TOPOLOGY = "42-32-16-5"
PRECISION = "int16"
MODEL_FLASH_BYTES = 4296          # published int16 weight+scale+bias bytes (results/model_comparison_all.csv)

FIELDS = ["runtime", "block_neurons", "buffer_bytes", "topology", "precision", "build_id",
          "flash_bytes", "model_flash_bytes", "static_sram_bytes", "peak_sram_bytes",
          "stack_high_water_bytes",
          "inference_mean_us", "inference_median_us", "inference_std_us",
          "inference_min_us", "inference_max_us", "test_accuracy", "prediction_agreement",
          "prep_mean_us", "end_to_end_mean_us",
          "copy_time_included", "softmax_included", "build_success", "runtime_success", "notes"]


def parse_compile(logname):
    p = LOGS / logname
    if not p.exists():
        return {}, ""
    t = p.read_text()
    flash = re.search(r"Sketch uses (\d+) bytes", t)
    sram = re.search(r"Global variables use (\d+) bytes", t)
    warn = "low memory" if "Low memory" in t else ""
    out = {}
    if flash:
        out["flash_bytes"] = int(flash.group(1))
    if sram:
        out["static_sram_bytes"] = int(sram.group(1))
    return out, warn


def latency_stats(label):
    p = SER / f"bb_latency_{label}.csv"
    if not p.exists():
        return {}
    infer, total, sm, free, stack, copy = [], [], [], [], [], []
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            infer.append(int(r["infer_us"]))
            total.append(int(r["total_us"]))
            sm.append(int(r["sm_us"]))
            fr = int(r["free_ram"] or 0)
            if fr > 0:                      # 0 is the pre-first-report default
                free.append(fr)
            if r.get("peak_stack"):
                stack.append(int(r["peak_stack"]))
            if r.get("copy_us"):
                copy.append(int(r["copy_us"]))
    if not infer:
        return {}
    out = {"inference_mean_us": round(statistics.mean(infer), 2),
           "inference_median_us": round(statistics.median(infer), 2),
           "inference_std_us": round(statistics.pstdev(infer), 2),
           "inference_min_us": min(infer), "inference_max_us": max(infer),
           "prep_mean_us": round(statistics.mean(t - i for t, i in zip(total, infer)), 2),
           "end_to_end_mean_us": round(statistics.mean(t + s for t, s in zip(total, sm)), 2),
           "peak_sram_bytes": (2048 - min(free)) if free else ""}
    if stack:
        out["stack_high_water_bytes"] = max(stack)
    if copy:
        out["_copy_mean"] = round(statistics.mean(copy), 1)
    if sm:
        out["_sm_mean"] = round(statistics.mean(sm), 1)
    return out


def read_preds(label):
    p = SER / f"bb_accuracy_{label}.csv"
    if not p.exists():
        return None
    preds = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            preds[int(r["sample_idx"])] = r["pred_label"]
    return preds


def accuracy(label):
    p = SER / f"bb_accuracy_{label}.csv"
    if not p.exists():
        return None
    n = ok = 0
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            n += 1
            ok += int(r["pred_label"] == r["gt_label"])
    return round(ok / n, 4) if n else None


def agreement(label, ref_label):
    a, b = read_preds(label), read_preds(ref_label)
    if not a or not b:
        return None
    common = sorted(set(a) & set(b))
    if not common:
        return None
    return round(sum(a[i] == b[i] for i in common) / len(common), 4)


def main():
    rows = []

    # --- reference (direct flash) ---
    comp, warn = parse_compile("reference_compile.txt")
    ref = {"runtime": "direct_flash", "block_neurons": "", "buffer_bytes": 0,
           "topology": TOPOLOGY, "precision": PRECISION, "build_id": "reference_instrumented",
           "model_flash_bytes": MODEL_FLASH_BYTES,
           "copy_time_included": 0, "softmax_included": 0,
           "build_success": 1 if comp.get("flash_bytes") else 0, "runtime_success": ""}
    ref.update(comp)
    lat = latency_stats("reference")
    if lat:
        ref.update({k: v for k, v in lat.items() if not k.startswith("_")})
        ref["runtime_success"] = 1
    acc = accuracy("reference")
    if acc is not None:
        ref["test_accuracy"] = acc
        ref["prediction_agreement"] = 1.0
    ref["notes"] = ("direct-flash int16 reference + same instrumentation as TinyMaix; "
                    "prep_us=0 (parsed features consumed directly); boundary mlp_infer()")
    if ref.get("static_sram_bytes") and ref.get("stack_high_water_bytes"):
        ref["notes"] += f"; static_plus_stack={ref['static_sram_bytes'] + ref['stack_high_water_bytes']}"
    rows.append(ref)

    # --- block-buffered K = 1, 2, 4, 8 ---
    for k in (1, 2, 4, 8):
        comp, warn = parse_compile(f"k{k}_compile.txt")
        row = {"runtime": "block_buffered", "block_neurons": k, "buffer_bytes": k * 42 * 2,
               "topology": TOPOLOGY, "precision": PRECISION, "build_id": f"block_k{k}",
               "model_flash_bytes": MODEL_FLASH_BYTES,
               "copy_time_included": 1, "softmax_included": 0,
               "build_success": 1 if comp.get("flash_bytes") else 0, "runtime_success": ""}
        row.update(comp)
        label = f"k{k}"
        lat = latency_stats(label)
        if lat:
            row.update({kk: vv for kk, vv in lat.items() if not kk.startswith("_")})
            row["runtime_success"] = 1
        acc = accuracy(label)
        if acc is not None:
            row["test_accuracy"] = acc
        agree = agreement(label, "reference")
        if agree is not None:
            row["prediction_agreement"] = agree

        notes = ["block-buffered, copy inside boundary"]
        if warn:
            notes.append("low-memory warning at build")
        if lat.get("_copy_mean") is not None:
            notes.append(f"copy_mean_us={lat['_copy_mean']}")
        if row.get("static_sram_bytes") and row.get("stack_high_water_bytes"):
            notes.append(f"static_plus_stack={row['static_sram_bytes'] + row['stack_high_water_bytes']}")
        if not lat:
            notes.append("timing/peak blank: board not attached")
        row["notes"] = "; ".join(notes)
        rows.append(row)

    out = RES / "block_buffer_benchmark.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {out}")
    print(f"  {'runtime':15s} {'K':>2s} {'buf':>3s} {'flash':>5s} {'static':>6s} "
          f"{'peak':>4s} {'stack':>5s} {'infer':>8s} {'e2e':>8s} {'acc':>6s}")
    for r in rows:
        print(f"  {r['runtime']:15s} {str(r['block_neurons']):>2s} {str(r['buffer_bytes']):>3s} "
              f"{str(r.get('flash_bytes','')):>5s} {str(r.get('static_sram_bytes','')):>6s} "
              f"{str(r.get('peak_sram_bytes','')):>4s} {str(r.get('stack_high_water_bytes','')):>5s} "
              f"{str(r.get('inference_mean_us','')):>8s} {str(r.get('end_to_end_mean_us','')):>8s} "
              f"{str(r.get('test_accuracy','')):>6s}")


if __name__ == "__main__":
    main()
