"""Summarise avr_baseline raw runs into summary.csv / summary.md / LaTeX.

Everything is derived from results/raw/*.csv and results/builds.json; missing
runs are reported as missing, never filled in.
"""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RAW = RESULTS / "raw"

MAC_LAYERS = (42 * 32, 32 * 16, 16 * 5)
MACS = sum(MAC_LAYERS)   # 1,936
SESSIONS = ("s1", "s2", "s3")
TICK_US = 0.5
CLOCK_MHZ = 16.0
STAGES = ("l0_us", "l1_us", "l2_us", "sm_us")


def read_csv(p: Path):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def iqr(vals):
    if len(vals) < 4:
        return None
    s = sorted(vals)
    return st.quantiles(s, n=4)[2] - st.quantiles(s, n=4)[0]


def med(vals):
    return st.median(vals) if vals else None


def summarise_variant(build, by_session):
    accs, lat = [], []
    preds_by_session = {}
    stage = {k: [] for k in STAGES}
    peaks, copies = [], []

    for sess, passes in by_session.items():
        acc = passes.get("accuracy")
        lat_rows = passes.get("latency")
        if acc:
            accs.append(sum(1 for r in acc if r["gt"] == r["pred"]) / len(acc))
            preds_by_session[sess] = {int(r["sample_idx"]): r["pred"] for r in acc}
        if lat_rows:
            lat.append([int(r["t1_infer"]) for r in lat_rows if r["t1_infer"] not in ("", None)])
            for r in lat_rows:
                for k in STAGES:
                    if r.get(k, "") != "":
                        stage[k].append(int(r[k]))
                if r.get("peak_stack", "") != "":
                    peaks.append(int(r["peak_stack"]))
                if r.get("copy_us", "") != "":
                    copies.append(int(r["copy_us"]))

    all_lat = [v for chunk in lat for v in chunk]
    med_us = med([t * TICK_US for t in all_lat])
    row = {
        "id": build["id"],
        "flags": build.get("defines", ""),
        "flash_b": build["flash_b"],
        "static_sram_b": build["static_sram_b"],
        "peak_stack_b": max(peaks) if peaks else None,
        "accuracy_mean": round(st.mean(accs), 6) if accs else None,
        "accuracy_min": round(min(accs), 6) if accs else None,
        "accuracy_max": round(max(accs), 6) if accs else None,
        "infer_med_us": round(med_us, 2) if med_us is not None else None,
        "infer_min_us": round(min(all_lat) * TICK_US, 2) if all_lat else None,
        "infer_max_us": round(max(all_lat) * TICK_US, 2) if all_lat else None,
        "infer_iqr_us": round(iqr([t * TICK_US for t in all_lat]), 2) if iqr([t * TICK_US for t in all_lat]) is not None else None,
        "cycles_med": round(med_us * CLOCK_MHZ, 1) if med_us is not None else None,
        "cyc_per_mac": round(med_us * CLOCK_MHZ / MACS, 3) if med_us is not None else None,
        "session_spread_us": None,
    }
    for (k, n) in zip(STAGES, MAC_LAYERS + (None,)):
        m = med(stage[k])
        row[f"{k}_med"] = round(m, 2) if m is not None else None
        row[f"cyc_per_mac_{k}"] = (round(m * CLOCK_MHZ / n, 3)
                                   if m is not None and n else None)
    row["copy_us_med"] = round(med(copies), 2) if copies else None

    session_med = [st.median([t * TICK_US for t in chunk]) for chunk in lat if chunk]
    if len(session_med) >= 2:
        row["session_spread_us"] = round(max(session_med) - min(session_med), 2)
    return row, preds_by_session


def main():
    builds = {b["id"]: b for b in json.loads((RESULTS / "builds.json").read_text())}
    data = {}
    for vid in builds:
        data[vid] = {}
        for sess in SESSIONS:
            data[vid][sess] = {}
            for kind in ("accuracy", "latency"):
                p = RAW / f"{vid}_{sess}_{kind}.csv"
                if p.exists():
                    data[vid][sess][kind] = read_csv(p)

    rows = []
    preds = {}
    for vid, build in builds.items():
        row, preds[vid] = summarise_variant(build, data[vid])
        rows.append(row)

    ref = preds.get("k0", {})
    for row in rows:
        p = preds.get(row["id"], {})
        common = sorted(set(ref) & set(p))
        row["agreement_k0"] = (round(sum(ref[i] == p[i] for i in common) / len(common), 6)
                               if common else None)

    header = ["id", "flags", "flash_b", "static_sram_b", "peak_stack_b",
              "accuracy_mean", "accuracy_min", "accuracy_max", "agreement_k0",
              "infer_med_us", "infer_min_us", "infer_max_us", "infer_iqr_us",
              "cycles_med", "cyc_per_mac", "session_spread_us",
              "l0_us_med", "l1_us_med", "l2_us_med", "sm_us_med",
              "cyc_per_mac_l0_us", "cyc_per_mac_l1_us", "cyc_per_mac_l2_us",
              "cyc_per_mac_sm_us", "copy_us_med"]
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lines = ["# avr_baseline summary", "",
             "Measured on the board only. Empty cells mean the run is missing. "
             "`flags` is the extra compile-flags string (it includes the -I paths).",
             "",
             "| variant | flash B | static SRAM B | peak stack B | accuracy | agreement vs k0 | "
             "median μs | min μs | max μs | IQR μs | spread μs | cycles/MAC | "
             "L0 μs | L1 μs | L2 μs | softmax μs | copy μs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
             "---:|---:|---:|---:|---:|"]
    for r in rows:
        def f(v, d=2):
            return "" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))
        lines.append(
            f"| {r['id']} | {r['flash_b']} | {r['static_sram_b']} | {f(r['peak_stack_b'], 0)} | "
            f"{f(r['accuracy_mean'], 4)} | {f(r['agreement_k0'], 4)} | {f(r['infer_med_us'])} | "
            f"{f(r['infer_min_us'])} | {f(r['infer_max_us'])} | {f(r['infer_iqr_us'])} | "
            f"{f(r['session_spread_us'])} | {f(r['cyc_per_mac'], 3)} | {f(r['l0_us_med'])} | "
            f"{f(r['l1_us_med'])} | {f(r['l2_us_med'])} | {f(r['sm_us_med'])} | {f(r['copy_us_med'])} |")
    lines += ["", f"Multiply-accumulates per inference: {MACS} "
                  f"({MAC_LAYERS[0]} / {MAC_LAYERS[1]} / {MAC_LAYERS[2]}). "
                  "Stage times are Timer1 ticks x 0.5 us (16 MHz); cycles are that times 16 MHz. "
                  "The int32 accumulators are not exposed over serial, so `agreement vs k0` is the "
                  "argmax agreement, not the accumulator comparison the plan asked for.", ""]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
           r"Variant & Flash (B) & SRAM (B) & Peak stack (B) & Accuracy & Median $\mu$s & IQR $\mu$s & cyc/MAC \\",
           r"\midrule"]
    for r in rows:
        def g(v, d=2):
            return "--" if v is None else f"{v:.{d}f}"
        tex.append(f"{r['id']} & {r['flash_b']} & {r['static_sram_b']} & "
                   f"{r['peak_stack_b'] if r['peak_stack_b'] is not None else '--'} & "
                   f"{g(r['accuracy_mean'], 4)} & {g(r['infer_med_us'])} & "
                   f"{g(r['infer_iqr_us'])} & {g(r['cyc_per_mac'], 3)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "summary_table.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {RESULTS / 'summary.csv'} ({len(rows)} variants)")


if __name__ == "__main__":
    main()
