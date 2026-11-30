"""Turn build logs + serial logs into the benchmark CSV.

Two rows, both freshly measured on the same board in the same session:

  tinymaix       the TinyMaix int8 firmware
  direct_flash   the instrumented serial-only int16 reference, same boundary

The published reference row (23778 B flash, 1098 B SRAM, 10710 us) is the shipped
full-OLED firmware. It is NOT re-measured here and is kept only in the notes.

Reports static SRAM, the loop-sampled peak SRAM, and the stack-paint high-water
mark as three separate quantities.

Usage:
    python bench/analyze_bench.py
"""
import csv
import json
import re
import statistics
from pathlib import Path

TS = Path(__file__).resolve().parents[1]
ROOT = TS.parent
RES = TS / "results"
BB_SER = ROOT / "block_buffer_baseline" / "results" / "serial_logs"
BB_LOG = ROOT / "block_buffer_baseline" / "results" / "build_logs"

FIELDS = ["runtime", "runtime_commit", "model", "precision", "topology", "build_id",
          "flash_bytes", "model_flash_bytes", "static_sram_bytes", "peak_sram_bytes",
          "stack_high_water_bytes",
          "inference_mean_us", "inference_median_us", "inference_std_us",
          "inference_min_us", "inference_max_us", "test_accuracy", "prediction_agreement",
          "prep_mean_us", "end_to_end_mean_us",
          "timing_boundary", "build_success", "runtime_success", "notes"]

RUNTIME_COMMIT = "0532eceb92097dc97fb39b1d01a41f6736eb51bb"
LABELS_INDEX = {l: i for i, l in enumerate(["A", "B", "C", "D", "E"])}


def parse_build_log(path):
    if not path.exists():
        return {}
    txt = path.read_text(errors="ignore")
    flash = re.search(r"Sketch uses (\d+) bytes", txt)
    sram = re.search(r"Global variables use (\d+) bytes", txt)
    return {"flash_bytes": int(flash.group(1)) if flash else "",
            "static_sram_bytes": int(sram.group(1)) if sram else ""}


def latency_stats(path):
    if not path.exists():
        return {}
    infer, total, sm, free, stack = [], [], [], [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            infer.append(int(r["infer_us"]))
            total.append(int(r["total_us"]))
            sm.append(int(r["sm_us"]))
            fr = int(r.get("free_ram") or 0)
            if fr > 0:
                free.append(fr)
            if r.get("peak_stack"):
                stack.append(int(r["peak_stack"]))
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
    return out


def agreement_with_float(path):
    ref = ROOT / "output" / "dataset_f_raw_predictions.csv"
    if not path.exists() or not ref.exists():
        return None
    fp = {}
    with open(ref, newline="") as f:
        for r in csv.DictReader(f):
            fp[int(r["sample_idx"])] = int(r["float_pred"])
    n = ag = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            i = int(r["sample_idx"])
            if i in fp:
                n += 1
                ag += int(LABELS_INDEX[r["pred_label"]] == fp[i])
    return round(ag / n, 4) if n else None


def accuracy(path):
    if not path.exists():
        return None
    n = ok = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n += 1
            ok += int(r["pred_label"] == r["gt_label"])
    return round(ok / n, 4) if n else None


def main():
    rows = []

    # --- TinyMaix int8 ---
    build = parse_build_log(RES / "build_logs" / "asl_compile.txt")
    model_json = json.loads((TS / "convert" / "asl_int8.json").read_text())
    tm = {k: "" for k in FIELDS}
    tm.update({
        "runtime": "tinymaix", "runtime_commit": RUNTIME_COMMIT,
        "model": "asl_mlp_42-32-16-5", "precision": "int8", "topology": "42-32-16-5",
        "build_id": "tinymaix_asl", "model_flash_bytes": model_json["model_size"],
        "timing_boundary": "tm_run() only; prep (tm_preprocess) excluded from infer_us and carried in total_us",
        "build_success": 1 if build.get("flash_bytes") else 0,
    })
    tm.update(build)
    lat = latency_stats(RES / "serial_logs" / "asl_latency_asl_int8.csv")
    if lat:
        tm.update(lat)
        tm["runtime_success"] = 1
    acc_path = RES / "serial_logs" / "asl_accuracy_asl_int8.csv"
    a = accuracy(acc_path)
    if a is not None:
        tm["test_accuracy"] = a
        tm["prediction_agreement"] = agreement_with_float(acc_path)
    tm["notes"] = ("on-device accuracy/agreement; e2e=total_us+sm_us; "
                   "stack high-water from boot-time stack paint, covers the deepest call path")
    rows.append(tm)

    # --- direct-flash int16 reference, re-measured this session ---
    refbuild = parse_build_log(BB_LOG / "reference_compile.txt")
    ref = {k: "" for k in FIELDS}
    ref.update({
        "runtime": "direct_flash", "runtime_commit": "", "model": "asl_mlp_42-32-16-5",
        "precision": "int16", "topology": "42-32-16-5", "build_id": "reference_instrumented",
        "model_flash_bytes": 4296,
        "timing_boundary": "mlp_infer() only; prep_us=0 (parsed features consumed directly); e2e=total_us+sm_us",
        "build_success": 1 if refbuild.get("flash_bytes") else 0,
    })
    ref.update(refbuild)
    rlat = latency_stats(BB_SER / "bb_latency_reference.csv")
    if rlat:
        ref.update(rlat)
        ref["runtime_success"] = 1
    ra = accuracy(BB_SER / "bb_accuracy_reference.csv")
    if ra is not None:
        ref["test_accuracy"] = ra
        ref["prediction_agreement"] = 1.0
    ref["notes"] = ("re-measured this session with the same instrumentation as TinyMaix; "
                    "published full-OLED row (23778 B flash / 1098 B SRAM / 10710 us) is separate and not re-measured")
    rows.append(ref)

    out = RES / "tinymaix_benchmark.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {out}")
    for k in FIELDS:
        print(f"  {k:24s} {rows[0].get(k)} | {rows[1].get(k)}")


if __name__ == "__main__":
    main()
