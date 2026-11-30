"""Summarise Singh ASL partition runs."""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RAW = RESULTS / "raw_asl"
SESSIONS = ("s1", "s2", "s3")
TICK_US = 0.5
CLOCK_MHZ = 16.0

HOST_KEY = {
    "fp32_flash": "fp32", "fp32_ram": "fp32",
    "int16_pn_flash": "int16_perneuron", "int16_pl_flash": "int16_perlayer",
    "int16_pl_ram": "int16_perlayer", "int8_pn_flash": "int8_perneuron",
    "int8_pl_flash": "int8_perlayer", "int8_pl_ram": "int8_perlayer",
}


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def med(v):
    return st.median(v) if v else None


def main():
    builds = json.loads((RESULTS / "builds_asl.json").read_text())
    host = json.loads((RESULTS / "asl_quantisation.json").read_text())["variants"]
    rows = []
    preds = {}
    for b in builds:
        vid = b["id"]
        accs, t1s, per_layer, sm = [], [], {f"l{i}_us": [] for i in range(3)}, []
        peaks, frees = [], []
        per_session = {}
        for s in SESSIONS:
            pa = RAW / f"{vid}_{s}_accuracy.csv"
            pl = RAW / f"{vid}_{s}_latency.csv"
            if pa.exists():
                a = read_csv(pa)
                accs.append(sum(r["gt"] == r["pred"] for r in a) / len(a))
                per_session[s] = {int(r["idx"]): r["pred"] for r in a}
            if pl.exists():
                l = read_csv(pl)
                t1s += [int(r["t1_infer"]) * TICK_US for r in l]
                sm += [int(r["t1_sm"]) * TICK_US for r in l]
                for i in range(3):
                    per_layer[f"l{i}_us"] += [int(r[f"l{i}_us"]) for r in l]
                peaks += [int(r["peak_stack"]) for r in l if r.get("peak_stack", "") != ""]
                frees += [int(r["free_ram"]) for r in l if r.get("free_ram", "") != ""]
        preds[vid] = per_session
        h = host.get(HOST_KEY.get(vid, ""), {})
        meds = []
        for s in SESSIONS:
            pl = RAW / f"{vid}_{s}_latency.csv"
            if pl.exists():
                meds.append(st.median([int(r["t1_infer"]) * TICK_US for r in read_csv(pl)]))
        rows.append({
            "id": vid, "precision": b["precision"], "perlayer": b["perlayer"],
            "stage": b["stage"], "flash_b": b["flash_b"],
            "static_sram_b": b["static_sram_b"], "fits_sram": b["fits_sram"],
            "accuracy_mean": round(st.mean(accs), 6) if accs else None,
            "accuracy_min": round(min(accs), 6) if accs else None,
            "accuracy_max": round(max(accs), 6) if accs else None,
            "infer_med_us": round(med(t1s), 2) if t1s else None,
            "infer_iqr_us": (round(st.quantiles(t1s, n=4)[2] - st.quantiles(t1s, n=4)[0], 2)
                             if len(t1s) >= 4 else None),
            "cycles_med": round(med(t1s) * CLOCK_MHZ, 1) if t1s else None,
            "peak_stack_b": max(peaks) if peaks else None,
            "free_ram_min_b": min(frees) if frees else None,
            "total_peak_sram_b": (2048 - min(frees)) if frees else None,
            "heap_peak_b": 0,  # the flash engine makes no heap allocation
            "session_spread_us": (round(max(meds) - min(meds), 2) if len(meds) >= 2 else None),
            "l0_us": round(med(per_layer["l0_us"]), 2) if per_layer["l0_us"] else None,
            "l1_us": round(med(per_layer["l1_us"]), 2) if per_layer["l1_us"] else None,
            "l2_us": round(med(per_layer["l2_us"]), 2) if per_layer["l2_us"] else None,
            "softmax_us": round(med(sm), 2) if sm else None,
            "host_accuracy": h.get("test_accuracy"),
            "host_agreement": h.get("agreement_vs_fp32"),
        })

    ref_file = RESULTS / "build_reference.json"
    if ref_file.exists():
        for rb in json.loads(ref_file.read_text()):
            vid = rb["id"]
            accs, t1s, per_layer = [], [], {f"l{i}_us": [] for i in range(3)}
            peaks, frees = [], []
            per_session = {}
            for s in SESSIONS:
                pa = RAW / f"{vid}_{s}_accuracy.csv"
                pl = RAW / f"{vid}_{s}_latency.csv"
                if pa.exists():
                    a = read_csv(pa)
                    accs.append(sum(r["gt"] == r["pred"] for r in a) / len(a))
                    per_session[s] = {int(r["sample_idx"]): r["pred"] for r in a}
                if pl.exists():
                    l = read_csv(pl)
                    t1s += [int(r["t1_infer"]) * TICK_US for r in l if r["t1_infer"] != ""]
                    peaks += [int(r["peak_stack"]) for r in l if r.get("peak_stack", "") != ""]
                    frees += [int(r["free_ram"]) for r in l if r.get("free_ram", "") != ""]
                    for i in range(3):
                        per_layer[f"l{i}_us"] += [int(r[f"l{i}_us"]) for r in l
                                                  if r.get(f"l{i}_us", "") != ""]
            preds[vid] = per_session
            rows.append({
                "id": vid, "precision": "int16", "perlayer": False,
                "stage": "flash (direct)", "flash_b": rb["flash_b"],
                "static_sram_b": rb["static_sram_b"], "fits_sram": True,
                "accuracy_mean": round(st.mean(accs), 6) if accs else None,
                "accuracy_min": round(min(accs), 6) if accs else None,
                "accuracy_max": round(max(accs), 6) if accs else None,
                "infer_med_us": round(med(t1s), 2) if t1s else None,
                "infer_iqr_us": (round(st.quantiles(t1s, n=4)[2] - st.quantiles(t1s, n=4)[0], 2)
                                 if len(t1s) >= 4 else None),
                "cycles_med": round(med(t1s) * CLOCK_MHZ, 1) if t1s else None,
                "peak_stack_b": max(peaks) if peaks else None,
                "free_ram_min_b": min(frees) if frees else None,
                "total_peak_sram_b": (2048 - min(frees)) if frees else None,
                "heap_peak_b": 0,
                "session_spread_us": None,
                "l0_us": round(med(per_layer["l0_us"]), 2) if per_layer["l0_us"] else None,
                "l1_us": round(med(per_layer["l1_us"]), 2) if per_layer["l1_us"] else None,
                "l2_us": round(med(per_layer["l2_us"]), 2) if per_layer["l2_us"] else None,
                "softmax_us": None,
                "host_accuracy": None,
                "host_agreement": None,
            })

    ref = preds.get("fp32_flash", {})
    for row in rows:
        p = preds.get(row["id"], {})
        a, b = ref.get("s1", {}), p.get("s1", {})
        common = sorted(set(a) & set(b))
        row["agreement_vs_fp32"] = (round(sum(a[i] == b[i] for i in common) / len(common), 6)
                                    if common else None)

    header = list(rows[0]) if rows else []
    with open(RESULTS / "summary_asl.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    lines = ["# Singh partitioning on the ASL task", "",
             "Model: the deployed 42-32-16-5 int16 network, dequantised to FP32 and "
             "re-quantised with Singh's per-layer scheme. RAM staging loads the active "
             "layer as FP32 (the library's definition), so the 42x32 layer needs "
             "5,376 B and cannot fit on the ATmega328P. `reference_int16` and "
             "`optimised_int16` are the direct-flash int16 rows measured in the same "
             "session; they are not Singh-style and have no heap allocation.", "",
             "| config | flash B | SRAM B | runnable | accuracy | agreement | median µs | "
             "IQR µs | spread µs | peak stack B | total peak SRAM B | heap B | "
             "L0 µs | L1 µs | L2 µs | softmax µs |",
             "|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|"
             "---:|---:|---:|---:|"]
    for r in rows:
        def g(v, d=2):
            return "" if v is None else f"{v:.{d}f}"
        lines.append(f"| {r['id']} | {r['flash_b']} | {r['static_sram_b']} | "
                     f"{'yes' if r['fits_sram'] else 'NO'} | {g(r['accuracy_mean'], 4)} | "
                     f"{g(r['agreement_vs_fp32'], 4)} | {g(r['infer_med_us'])} | "
                     f"{g(r['infer_iqr_us'])} | {g(r['session_spread_us'])} | "
                     f"{r['peak_stack_b'] if r['peak_stack_b'] is not None else ''} | "
                     f"{r['total_peak_sram_b'] if r['total_peak_sram_b'] is not None else ''} | "
                     f"{r['heap_peak_b'] if r['heap_peak_b'] is not None else ''} | "
                     f"{g(r['l0_us'])} | {g(r['l1_us'])} | "
                     f"{g(r['l2_us'])} | {g(r['softmax_us'])} |")
    lines += ["", "Empty cells mean the run is missing. Flashed-but-not-fitting rows are "
                  "marked NO and were not run. Total peak SRAM is 2,048 - min(free_ram) "
                  "and therefore counts static data plus heap plus stack together.", ""]
    (RESULTS / "summary_asl.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [r"\begin{tabular}{lrrrrr}", r"\toprule",
           r"Config & Flash (B) & SRAM (B) & Accuracy & Median $\mu$s & L0 $\mu$s \\",
           r"\midrule"]
    for r in rows:
        def g(v, d=4):
            return "--" if v is None else f"{v:.{d}f}"
        tex.append(f"{r['id']} & {r['flash_b']} & {r['static_sram_b']} & "
                   f"{g(r['accuracy_mean'])} & {g(r['infer_med_us'], 2)} & {g(r['l0_us'], 2)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "summary_asl.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {RESULTS / 'summary_asl.csv'} ({len(rows)} configs)")


if __name__ == "__main__":
    main()
