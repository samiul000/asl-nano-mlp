"""Summarise LogNNet raw runs. Nothing is inferred: missing runs stay blank."""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
RAW = RESULTS / "raw"
SESSIONS = ("s1", "s2", "s3")
TICK_US = 0.5
CLOCK_MHZ = 16.0
S_INPUTS = 42

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments"))
from reference import normalise, output_layer, reservoir  # noqa: E402
from common.bench import LABELS, load_asl_split  # noqa: E402


def read_csv(p: Path):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def iqr(vals):
    if len(vals) < 4:
        return None
    q = st.quantiles(sorted(vals), n=4)
    return q[2] - q[0]


def med(vals):
    return st.median(vals) if vals else None


def parse_generated(path: Path):
    """Read the constants back from a generated LogNNet header."""
    src = path.read_text(encoding="utf-8")

    def scalar(name):
        m = re.search(rf"#define\s+{name}\s+([0-9.eE+-]+)f?", src)
        return float(m.group(1))

    def arr(name):
        m = re.search(rf"{name}\[[^\]]*\]\s*PROGMEM\s*=\s*\{{(.*?)\}};", src, re.S)
        return np.array([int(x) for x in re.findall(r"-?\d+", m.group(1))], dtype=np.int32)

    def mat(name):
        m = re.search(rf"{name}\[[^\]]*\]\[[^\]]*\]\s*PROGMEM\s*=\s*\{{(.*?)\}};", src, re.S)
        rows = re.findall(r"\{([^{}]*)\}", m.group(1))
        return np.array([[int(x) for x in re.findall(r"-?\d+", r)] for r in rows],
                        dtype=np.int32)

    return {
        "P": int(scalar("LOGNNET_P")),
        "A": scalar("LOGNNET_A"), "B": scalar("LOGNNET_B"), "r": scalar("LOGNNET_R"),
        "minH": arr("LOGNNET_MINH"), "maxH": arr("LOGNNET_MAXH"),
        "meanH": arr("LOGNNET_MEANH"), "W2": mat("LOGNNET_W2"),
    }


def host_predictions(p_val: int):
    """Test-split argmax for the int-W2 host path, rebuilt from the header.

    Rebuilding from the header (rather than rerunning training) makes the
    device-vs-host agreement check reproducible without the torch training.
    Returns (predictions by sample index, accuracy on the fixed test split).
    """
    c = parse_generated(HERE / "firmware" / "common" / f"lognnet_P{p_val}.h")
    X, y = load_asl_split(REPO / "dataset" / "test.csv")
    X = np.asarray(X, dtype=np.int32)
    B = np.clip(np.rint(X.astype(np.float32) * np.float32(255.0 / 1000.0)),
                0, 255).astype(np.uint8)
    Y = np.empty((len(B), 43), dtype=np.float32)
    Y[:, 0] = 255.0
    Y[:, 1:] = B.astype(np.float32)
    Sh = reservoir(Y, c["P"], c["A"], c["B"], c["r"])
    N = normalise(Sh, c["minH"], c["maxH"], c["meanH"])
    prob = output_layer(N, c["W2"].astype(np.float32) / np.float32(100.0), 5)
    pred = prob.argmax(axis=1)
    acc = float((pred == np.asarray(y)).mean())
    return {i: LABELS[int(k)] for i, k in enumerate(pred)}, acc


def collect(vid, flash_b, sram_b, p_val, variant, metrics=None):
    """Read one configuration's raw CSVs and build a summary row."""
    if isinstance(variant, int):
        variant = f"L{variant}"
    accs, lat = [], []
    per_session = {}
    per_layer = {k: [] for k in ("l0_us", "l1_us", "l2_us", "sm_us")}
    peaks, frees = [], []
    for sess in SESSIONS:
        pa = RAW / f"{vid}_{sess}_accuracy.csv"
        pl = RAW / f"{vid}_{sess}_latency.csv"
        if pa.exists():
            acc = read_csv(pa)
            accs.append(sum(r["gt"] == r["pred"] for r in acc) / len(acc))
            per_session[sess] = {int(r["sample_idx"]): r["pred"] for r in acc}
        if pl.exists():
            rows = read_csv(pl)
            lat.append([int(r["t1_infer"]) for r in rows if r["t1_infer"] != ""])
            for r in rows:
                for k in per_layer:
                    if r.get(k, "") != "":
                        per_layer[k].append(int(r[k]))
                if r.get("peak_stack", "") != "":
                    peaks.append(int(r["peak_stack"]))
                if r.get("free_ram", "") != "":
                    frees.append(int(r["free_ram"]))

    flat = [v * TICK_US for chunk in lat for v in chunk]
    # L0 recomputes sin per (input, neuron); L1 hoists it per input; L2 uses a
    # table; L3 stores the generated matrix. map_steps is the recurrence
    # w = 1 - r*w*w applied per neuron after the first.
    n_in = S_INPUTS + 1
    if variant == "L0":
        calls = n_in * p_val
    elif variant == "L1":
        calls = n_in
    else:
        calls = 0
    calls = calls if p_val else None
    steps = (n_in * p_val * (p_val - 1) // 2) if (p_val and variant != "L3") else (
        0 if p_val else None)
    row = {
        "id": vid, "P": p_val, "variant": variant,
        "flash_b": flash_b, "static_sram_b": sram_b,
        "accuracy_mean": round(st.mean(accs), 6) if accs else None,
        "accuracy_min": round(min(accs), 6) if accs else None,
        "accuracy_max": round(max(accs), 6) if accs else None,
        "float_test_accuracy": (metrics or {}).get("test_accuracy_float"),
        "int_test_accuracy": (metrics or {}).get("test_accuracy_int_w2"),
        "infer_med_us": round(med(flat), 2) if flat else None,
        "infer_min_us": round(min(flat), 2) if flat else None,
        "infer_max_us": round(max(flat), 2) if flat else None,
        "infer_iqr_us": round(iqr(flat), 2) if iqr(flat) is not None else None,
        "cycles_med": round(med(flat) * CLOCK_MHZ, 1) if flat else None,
        "l0_med_us": round(med([v * TICK_US for v in per_layer["l0_us"]]), 2) if per_layer["l0_us"] else None,
        "l1_med_us": round(med([v * TICK_US for v in per_layer["l1_us"]]), 2) if per_layer["l1_us"] else None,
        "l2_med_us": round(med([v * TICK_US for v in per_layer["l2_us"]]), 2) if per_layer["l2_us"] else None,
        "sm_med_us": round(med(per_layer["sm_us"]), 2) if per_layer["sm_us"] else None,
        "peak_stack_b": max(peaks) if peaks else None,
        "free_ram_b": min(frees) if frees else None,
        "sin_calls": calls,
        "map_steps": steps,
        "session_spread_us": (round(max(st.median([v * TICK_US for v in c]) for c in lat)
                                    - min(st.median([v * TICK_US for v in c]) for c in lat), 2)
                              if len(lat) >= 2 else None),
        "agreement_l1_vs_l0": None,
        "agreement_vs_host": None,
    }
    return row, per_session


def main():
    builds = json.loads((RESULTS / "builds.json").read_text())
    metrics = {m["P"]: m for m in json.loads((RESULTS / "adapt_metrics.json").read_text())}

    rows, preds = [], {}
    for b in builds:
        row, per_session = collect(b["id"], b["flash_b"], b["static_sram_b"],
                                   b["p"], b["variant"], metrics.get(b["p"]))
        rows.append(row)
        preds[b["id"]] = per_session

    primary_file = RESULTS / "build_primary.json"
    if primary_file.exists():
        pb = json.loads(primary_file.read_text())
        row, per_session = collect("primary_int16", pb["flash_b"], pb["static_sram_b"],
                                   0, "primary_int16", None)
        rows.append(row)
        preds["primary_int16"] = per_session

    ref = preds.get("p20_l0", {})
    for row in rows:
        p = preds.get(row["id"], {})
        a = ref.get("s1", {})
        b = p.get("s1", {})
        common = sorted(set(a) & set(b))
        row["agreement_vs_p20_l0"] = (round(sum(a[i] == b[i] for i in common) / len(common), 6)
                                      if common else None)

    # L1 vs L0 at each P. The Phase 1 gate is argmax identity, not bit identity.
    for p_val in (10, 20, 30):
        l0 = preds.get(f"p{p_val}_l0", {}).get("s1", {})
        l1 = preds.get(f"p{p_val}_l1", {}).get("s1", {})
        common = sorted(set(l0) & set(l1))
        if not common:
            continue
        agree = round(sum(l0[i] == l1[i] for i in common) / len(common), 6)
        for row in rows:
            if row["P"] == p_val:
                row["agreement_l1_vs_l0"] = agree

    # Device vs the int-W2 host path rebuilt from the generated header.
    for p_val in (10, 20, 30):
        hp, hacc = host_predictions(p_val)
        stored = metrics[p_val]["test_accuracy_int_w2"]
        if abs(hacc - float(stored)) > 1e-9:
            print(f"warning: host reconstruction P={p_val}: {hacc:.6f} != {stored:.6f}")
        for row in rows:
            if row["P"] != p_val:
                continue
            dev = preds.get(row["id"], {}).get("s1", {})
            common = sorted(set(dev) & set(hp))
            if common:
                row["agreement_vs_host"] = round(
                    sum(dev[i] == hp[i] for i in common) / len(common), 6)

    header = ["id", "P", "variant", "flash_b", "static_sram_b", "accuracy_mean",
              "accuracy_min", "accuracy_max", "agreement_vs_p20_l0",
              "agreement_l1_vs_l0", "agreement_vs_host",
              "float_test_accuracy", "int_test_accuracy",
              "infer_med_us", "infer_min_us", "infer_max_us", "infer_iqr_us",
              "cycles_med", "l0_med_us", "l1_med_us", "l2_med_us", "sm_med_us",
              "peak_stack_b", "free_ram_b", "sin_calls", "map_steps",
              "session_spread_us"]
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    lines = ["# LogNNet adaptation summary", "",
             "Board measurements only; empty cells mean the run is missing. "
             "Stage times are Timer1 medians (0.5 us ticks); `sm` is always 0 "
             "because LogNNet has no softmax.", "",
             "| config | P | flash B | SRAM B | accuracy | L1 vs L0 | vs host | vs L0/P20 | "
             "float / int (host) | median µs | IQR µs | reservoir µs | norm µs | out µs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        def g(v, d=2):
            return "" if v is None else f"{v:.{d}f}"
        host = (f"{g(r['float_test_accuracy'], 4)} / {g(r['int_test_accuracy'], 4)}"
                if r["float_test_accuracy"] is not None else "")
        lines.append(f"| {r['id']} | {r['P']} | {r['flash_b']} | {r['static_sram_b']} | "
                     f"{g(r['accuracy_mean'], 4)} | {g(r['agreement_l1_vs_l0'], 6)} | "
                     f"{g(r['agreement_vs_host'], 6)} | {g(r['agreement_vs_p20_l0'], 4)} | "
                     f"{host} | {g(r['infer_med_us'])} | {g(r['infer_iqr_us'])} | "
                     f"{g(r['l0_med_us'])} | {g(r['l1_med_us'])} | {g(r['l2_med_us'])} |")
    lines += ["", "L0 faithful, L1 restructured, L2 sine table, L3 stored int16 reservoir. "
                  "`primary_int16` is the 42-32-16-5 int16 model measured in the same session.", ""]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [r"\begin{tabular}{lrrrrr}", r"\toprule",
           r"Config & Flash (B) & SRAM (B) & Accuracy & Median $\mu$s & IQR $\mu$s \\",
           r"\midrule"]
    for r in rows:
        def g(v, d=4):
            return "--" if v is None else f"{v:.{d}f}"
        tex.append(f"{r['id']} & {r['flash_b']} & {r['static_sram_b']} & "
                   f"{g(r['accuracy_mean'])} & {g(r['infer_med_us'], 2)} & "
                   f"{g(r['infer_iqr_us'], 2)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "summary_table.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {RESULTS / 'summary.csv'} ({len(rows)} configs)")


if __name__ == "__main__":
    main()
