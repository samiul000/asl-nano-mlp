"""Summarise Singh MNIST partition runs. Missing runs stay blank."""
from __future__ import annotations

import csv
import json
import re
import statistics as st
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
RAW = RESULTS / "raw_mnist"
SESSIONS = ("s1", "s2", "s3")
TICK_US = 0.5
CLOCK_MHZ = 16.0
SHAPES = [(16, 16), (16, 12), (12, 12), (12, 10)]


def host_predictions():
    """Test-split argmax of the exported FP32 model, rebuilt from its header."""
    src = (HERE / "firmware" / "common_mnist" / "model_fp32.h").read_text(encoding="utf-8")

    def arr(name):
        m = re.search(rf"{name}\[\]\s*PROGMEM\s*=\s*\{{([^}}]*)\}}", src)
        return [x.strip() for x in m.group(1).split(",") if x.strip()]

    W, B = [], []
    for i, (nin, nout) in enumerate(SHAPES):
        w = np.array([float(x.rstrip("f")) for x in arr(f"WGT{i}")],
                     dtype=np.float32).reshape(nout, nin)
        b = np.array([float(x.rstrip("f")) for x in arr(f"BIAS{i}")], dtype=np.float32)
        W.append(w)
        B.append(b)
    d = np.load(REPO / "dataset" / "mnist_hog_pca16.npz")
    X, y = d["test"], d["test_y"]
    out = []
    for x in X:
        for i, (w, b) in enumerate(zip(W, B)):
            z = w @ x + b[0]
            x = np.where(z > 0, z, np.exp(z) - 1) if i < 3 else 1 / (1 + np.exp(-z))
        out.append(int(np.argmax(x)))
    pred = np.array(out)
    return dict(enumerate(out)), float((pred == y).mean())


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def med(vals):
    return st.median(vals) if vals else None


def main():
    builds = json.loads((RESULTS / "builds_mnist.json").read_text())
    phase1 = json.loads((RESULTS / "phase1_mnist.json").read_text())
    rows = []
    preds = {}
    for b in builds:
        vid = b["id"]
        accs, t1s, rtts, per_layer = [], [], [], {f"l{i}_us": [] for i in range(4)}
        peaks, heaps, frees = [], [], []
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
                t1s += [int(r["t1"]) * TICK_US for r in l]
                rtts += [float(r["rtt_us"]) for r in l]
                for i in range(4):
                    per_layer[f"l{i}_us"] += [int(r[f"l{i}_us"]) for r in l]
                peaks += [int(r["peak_stack"]) for r in l if r.get("peak_stack", "") != ""]
                heaps += [int(r["heap_peak"]) for r in l if r.get("heap_peak", "") != ""]
                frees += [int(r["free_ram"]) for r in l if r.get("free_ram", "") != ""]
        preds[vid] = per_session
        meds = []
        for s in SESSIONS:
            pl = RAW / f"{vid}_{s}_latency.csv"
            if pl.exists():
                meds.append(st.median([int(r["t1"]) * TICK_US for r in read_csv(pl)]))
        rows.append({
            "id": vid, "precision": b["precision"], "stage": b["stage"], "batch": b["batch"],
            "flash_b": b["flash_b"], "static_sram_b": b["static_sram_b"],
            "accuracy_mean": round(st.mean(accs), 6) if accs else None,
            "accuracy_min": round(min(accs), 6) if accs else None,
            "accuracy_max": round(max(accs), 6) if accs else None,
            "infer_med_us": round(med(t1s), 2) if t1s else None,
            "infer_iqr_us": (round(st.quantiles(t1s, n=4)[2] - st.quantiles(t1s, n=4)[0], 2)
                             if len(t1s) >= 4 else None),
            "cycles_med": round(med(t1s) * CLOCK_MHZ, 1) if t1s else None,
            "rtt_med_us": round(med(rtts), 1) if rtts else None,
            "peak_stack_b": max(peaks) if peaks else None,
            "heap_peak_b": max(heaps) if heaps else None,
            "free_ram_min_b": min(frees) if frees else None,
            "total_peak_sram_b": (2048 - min(frees)) if frees else None,
            "session_spread_us": (round(max(meds) - min(meds), 2) if len(meds) >= 2 else None),
            "l0_us": round(med(per_layer["l0_us"]), 2) if per_layer["l0_us"] else None,
            "l1_us": round(med(per_layer["l1_us"]), 2) if per_layer["l1_us"] else None,
            "l2_us": round(med(per_layer["l2_us"]), 2) if per_layer["l2_us"] else None,
            "l3_us": round(med(per_layer["l3_us"]), 2) if per_layer["l3_us"] else None,
        })

    host_pred, host_acc = host_predictions()
    ref = preds.get("fp32_flash_b1", {})
    for row in rows:
        p = preds.get(row["id"], {})
        a, b = ref.get("s1", {}), p.get("s1", {})
        common = sorted(set(a) & set(b))
        row["agreement_vs_fp32"] = (round(sum(a[i] == b[i] for i in common) / len(common), 6)
                                    if common else None)
        hb = p.get("s1", {})
        hcommon = sorted(set(hb) & set(host_pred))
        row["host_accuracy"] = round(host_acc, 6)
        row["host_agreement"] = (round(sum(int(hb[i]) == host_pred[i] for i in hcommon) /
                                       len(hcommon), 6) if hcommon else None)

    header = list(rows[0]) if rows else []
    with open(RESULTS / "summary_mnist.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    m = phase1
    lines = ["# Singh replication on MNIST (board measurements)", "",
             f"Software model: {m['model']}; {m['split']['train']} train / {m['split']['val']} val / "
             f"{m['split']['test']} test.", "",
             f"Mean test accuracy over {len(m['seeds'])} seeds: {m['mean_test_acc']:.4f}; "
             f"median {m['median_test_acc']:.4f}. Paper: {m['paper']['test_acc']:.4f}.", "",
             "| config | flash B | SRAM B | accuracy | vs fp32 | vs host | median µs | "
             "IQR µs | spread µs | RTT µs | peak stack B | heap B | total peak SRAM B | "
             "L0 µs | L1 µs | L2 µs | L3 µs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
             "---:|---:|---:|---:|"]
    for r in rows:
        def g(v, d=2):
            return "" if v is None else f"{v:.{d}f}"
        lines.append(f"| {r['id']} | {r['flash_b']} | {r['static_sram_b']} | "
                     f"{g(r['accuracy_mean'], 4)} | {g(r['agreement_vs_fp32'], 4)} | "
                     f"{g(r['host_agreement'], 4)} | "
                     f"{g(r['infer_med_us'])} | {g(r['infer_iqr_us'])} | "
                     f"{g(r['session_spread_us'])} | {g(r['rtt_med_us'], 1)} | "
                     f"{r['peak_stack_b'] if r['peak_stack_b'] is not None else ''} | "
                     f"{r['heap_peak_b'] if r['heap_peak_b'] is not None else ''} | "
                     f"{r['total_peak_sram_b'] if r['total_peak_sram_b'] is not None else ''} | "
                     f"{g(r['l0_us'])} | {g(r['l1_us'])} | {g(r['l2_us'])} | {g(r['l3_us'])} |")
    lines += ["", "Empty cells mean the run is missing. Inference time is Timer1 (0.5 µs ticks); "
                  "RTT is host-measured and includes USB-serial latency. Total peak SRAM is "
                  "2,048 - min(free_ram), counting static data plus heap plus stack.", ""]
    (RESULTS / "summary_mnist.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"Config & Flash (B) & SRAM (B) & Accuracy & Median $\mu$s & RTT $\mu$s & L0 $\mu$s \\",
           r"\midrule"]
    for r in rows:
        def g(v, d=4):
            return "--" if v is None else f"{v:.{d}f}"
        tex.append(f"{r['id']} & {r['flash_b']} & {r['static_sram_b']} & "
                   f"{g(r['accuracy_mean'])} & {g(r['infer_med_us'], 2)} & "
                   f"{g(r['rtt_med_us'], 1)} & {g(r['l0_us'], 2)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "summary_mnist.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {RESULTS / 'summary_mnist.csv'} ({len(rows)} configs)")


if __name__ == "__main__":
    main()
