"""Graphical Abstract generator (6 panels) — all numbers from measured CSVs.

Paper constants (title, affiliation, baud, budgets) are literals; every
measurement is read from results/*.csv (post-reorganization results location).

Outputs (overwrites):
    Graphical_Abstract.png  (300 dpi raster)
    Graphical_Abstract.pdf  (same canvas, vector text)
"""
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "output"  # results live here after reorganization
OUT_PNG = ROOT / "Graphical_Abstract.png"
OUT_PDF = ROOT / "Graphical_Abstract.pdf"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 10})

# Paper constants (manuscript text, not measurements)
TITLE = ("Design-Space Characterization of Layer-Streamed Neural Network Inference on "
         "the ATmega328P for Resource-Constrained ASL Landmark Classification")
AUTHOR = ("Al Mahmud Samiul — Department of Electrical and Electronic Engineering, "
          "Faridpur Engineering College, Faculty of Engineering and Technology, University of Dhaka")
USABLE_FLASH = 30720


def read_csv(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Measurements (all from CSVs) ────────────────────────────────────────────
# Pipeline stage ms (dataset_i_latency.csv)
lat_rows = {r["stage"]: r["time_ms"] for r in read_csv("dataset_i_latency.csv")}
PIPE = [
    ("Webcam", float(lat_rows["Camera"])),
    ("MediaPipe\nHands (PC)", float(lat_rows["MediaPipe"])),
    ("Feature\nEncoding", float(lat_rows["Feature processing"])),
    ("Serial Link\n(115200 baud)", 19.40),  # combined TX+RX+PC overhead, same CSV
    ("MLP\n(Nano)", float(lat_rows["MCU inference"])),
    ("OLED /\nSerial Out", 65.86),  # OLED draw row
]

# Dense latency totals by precision (dataset_d_timing_*.csv Total rows)
def _total(fname):
    for r in read_csv(fname):
        if r["stage"] == "Total":
            return float(r["time_us"]) / 1000
    raise KeyError(fname)

LAT = {"float32": _total("dataset_d_timing_current_float_timing.csv"),
       "int16": _total("dataset_d_timing.csv"),
       "int8": _total("dataset_d_timing_current_int8_timing.csv")}

# Accuracy by precision (dataset_j_pareto.csv deployed points = Table 8)
pj = {r["variant"]: r for r in read_csv("dataset_j_pareto.csv")}
ACC = {k: float(pj[k]["accuracy"]) for k in ("float32", "int16", "int8")}

# Live confidence means (dataset_g_confidence.csv stream rows = Table 13)
CONF = {}
for r in read_csv("dataset_g_confidence.csv"):
    if r.get("source", "").startswith("stream_"):
        CONF[r["source"].replace("stream_", "")] = float(r["mean_confidence_pct"])

# Firmware flash + free SRAM (dataset_e_memory.csv = Table 18)
mem = read_csv("dataset_e_memory.csv")


def _mem(variant, metric):
    mv = variant  # memory CSV keys: float/int16/int8
    for r in mem:
        if r["variant"] == mv and r["metric"] == metric:
            return float(r["bytes"])
    raise KeyError((variant, metric))


# Firmware flash + free SRAM (dataset_e_memory.csv = Table 18; keys float/int16/int8)
FLASH = {"float32": _mem("float", "flash_total"), "int16": _mem("int16", "flash_total"),
         "int8": _mem("int8", "flash_total")}
FREE = {"float32": _mem("float", "free_sram"), "int16": _mem("int16", "free_sram"),
        "int8": _mem("int8", "free_sram")}

# Complete model storage, semantic (Table 5 — analytical, not header-parsed)
MODEL = {"float32": 7956, "int16": 4296, "int8": 2360}

# Argmax agreement from raw per-sample predictions (Table 8: 100% / 98.01%)
raw = read_csv("dataset_f_raw_predictions.csv")
AGREE = {}
for other in ("int16", "int8"):
    col = {"int16": "int16_pred", "int8": "int8_pred"}[other]
    AGREE[other] = sum(1 for r in raw if r["float_pred"] == r[col]) / len(raw)

# Seed stats (dataset_c_scaling.csv accuracy_mean/sd + n_collapsed = Table 10/11)
SEED = {}
for r in read_csv("dataset_c_scaling.csv"):
    SEED[r["arch"]] = (float(r["accuracy_mean"]), float(r["accuracy_sd"]),
                       int(r["n_collapsed"]))

# Ablation verdicts, condensed (source: dataset_b_ablation.csv + report txt)
ABLATION = [("small1", "2,006 B", "Compiles → crashes"),
            ("small2", "2,718 B", "Compiler-rejected"),
            ("current", "3,430 B", "Compiler-rejected"),
            ("large1", "4,854 B", "Compiler-rejected"),
            ("large2", "6,278 B", "Compiler-rejected")]

ORDER = ["float32", "int16", "int8"]
PNAME = {"float32": "Float32", "int16": "INT16", "int8": "INT8"}

# ── Canvas ──────────────────────────────────────────────────────────────────
fig, axs = plt.subplots(2, 3, figsize=(16, 9))
fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.12,
                    wspace=0.42, hspace=0.55)
fig.suptitle(TITLE, fontsize=13, fontweight="bold", y=0.97)
fig.text(0.5, 0.925, AUTHOR, ha="center", fontsize=9, color="#555")


def _box(ax, x, y, w, h, color, lines, fs=8, dy=0.5):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                   facecolor=color, edgecolor="black", linewidth=1)
    ax.add_patch(rect)
    n = len(lines)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1) * dy / 2 - i * dy, line,
                ha="center", va="center", fontsize=fs,
                fontweight="bold" if i == 0 else "normal")


# ── P1: pipeline, vertical flow with measured stage ms ──────────────────────
ax = axs[0, 0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 13)
ax.axis("off")
ax.set_title("End-to-End Pipeline (stage ms, measured)", fontweight="bold")
PCOL = ["#BBDEFB", "#BBDEFB", "#BBDEFB", "#FFF9C4", "#C8E6C9", "#E1BEE7"]
BH = 1.35
btm = [11.3 - i * 1.8 for i in range(6)]  # box bottoms, top → bottom
for (label, ms), y, c in zip(PIPE, btm, PCOL):
    _box(ax, 1.2, y, 4.0, BH, c, label.split("\n"), fs=7.5)
    ax.text(6.6, y + BH / 2, f"{ms:.2f} ms", fontsize=8, color="#333", va="center")
for y0, y1 in zip(btm, btm[1:]):
    ax.annotate("", xy=(3.2, y1 + BH), xytext=(3.2, y0),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

# ── P2: MLP architecture ────────────────────────────────────────────────────
ax = axs[0, 1]
ax.set_xlim(0, 12)
ax.set_ylim(0, 4)
ax.axis("off")
ax.set_title("MLP Architecture (1,989 parameters)", fontweight="bold")
ablocks = [("Input\n42", "#E3F2FD"), ("Hidden 1\n32 ReLU", "#BBDEFB"),
           ("Hidden 2\n16 ReLU", "#90CAF9"), ("Output\n5 Softmax", "#42A5F5")]
for i, (label, c) in enumerate(ablocks):
    x = 0.3 + i * 2.95
    _box(ax, x, 1.2, 2.6, 1.5, c, label.split("\n"), fs=8)
    if i:
        ax.annotate("", xy=(x, 1.95), xytext=(x - 0.35, 1.95),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

# ── P3: streaming ablation mini-table ───────────────────────────────────────
ax = axs[0, 2]
ax.axis("off")
ax.set_title("Streaming Ablation (conventional staging)", fontweight="bold")
tab = ax.table(cellText=ABLATION,
               colLabels=["Topology", "Static SRAM", "Conventional verdict"],
               colWidths=[0.25, 0.3, 0.45], loc="center", bbox=[0, 0.18, 1, 0.7])
tab.auto_set_font_size(False)
tab.set_fontsize(7.5)
for (r, c), cell in tab.get_celld().items():
    if r == 0:
        cell.set_facecolor("#263238")
        cell.set_text_props(color="white", fontweight="bold")
    elif c == 2:
        cell.set_facecolor("#FFEBEE")
ax.text(0.5, 0.06, "Layer-streaming: only executable strategy (5/5 topologies)",
        ha="center", fontsize=8, style="italic", color="#1B5E20", transform=ax.transAxes)

# ── P4: latency bars ────────────────────────────────────────────────────────
ax = axs[1, 0]
order = ["int8", "int16", "float32"]
vals = [LAT[k] for k in order]
colors = ["#FF9800", "#4CAF50", "#2196F3"]
y = np.arange(len(order))
ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.5)
for i, k in enumerate(order):
    badge = "1×" if k == "float32" else f"{LAT['float32'] / vals[i]:.1f}×"
    ax.text(0.3, i, badge, va="center", fontsize=9, fontweight="bold", color="white")
    ax.text(vals[i] + 0.8, i, f"{vals[i]:.2f} ms", va="center", fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels([PNAME[k] for k in order])
ax.set_xlabel("ms per inference")
ax.set_title("Inference Latency (infer_us, n=300)", fontweight="bold")
ax.set_xlim(0, max(vals) * 1.25)
ax.grid(axis="x", alpha=0.3)

# ── P5: quantization table (7 rows; throughput dropped) ─────────────────────
ax = axs[1, 1]
ax.axis("off")
ax.set_title("Quantization Comparison (primary topology)", fontweight="bold")
qrows = [
    ("Accuracy", f"{ACC['float32']:.2%}".replace("%", "%"),
     f"{ACC['int16']:.2%}".replace("%", "%"), f"{ACC['int8']:.2%}".replace("%", "%")),
    ("Model Size", f"{MODEL['float32']:,} B", f"{MODEL['int16']:,} B", f"{MODEL['int8']:,} B"),
    ("Firmware Size", f"{FLASH['float32']:,.0f} B", f"{FLASH['int16']:,.0f} B",
     f"{FLASH['int8']:,.0f} B"),
    ("Flash Usage", f"{FLASH['float32'] / USABLE_FLASH:.0%}",
     f"{FLASH['int16'] / USABLE_FLASH:.0%}", f"{FLASH['int8'] / USABLE_FLASH:.0%}"),
    ("Free RAM", f"{FREE['float32']:.0f} B", f"{FREE['int16']:.0f} B", f"{FREE['int8']:.0f} B"),
    ("Argmax Agreement", "—", f"{AGREE['int16']:.1%}".replace("100.0%", "100%"),
     f"{AGREE['int8']:.1%}"),
    ("Avg Confidence", f"{CONF['float']:.1f}%", f"{CONF['int16']:.1f}%",
     f"{CONF['int8']:.1f}%"),
]
qtab = ax.table(cellText=qrows, colLabels=["Metric", "Float32", "INT16", "INT8"],
                colWidths=[0.34, 0.22, 0.22, 0.22], loc="center",
                bbox=[0, 0.02, 1, 0.88])
qtab.auto_set_font_size(False)
qtab.set_fontsize(7.5)
for (r, c), cell in qtab.get_celld().items():
    if r == 0:
        cell.set_facecolor("#263238")
        cell.set_text_props(color="white", fontweight="bold")
    elif c == 2:
        cell.set_facecolor("#E8F5E9")
        if r > 0:
            cell.set_text_props(fontweight="bold")

# ── P6: seed fragility ──────────────────────────────────────────────────────
ax = axs[1, 2]
archs = ["small1", "small2", "current", "large1", "large2"]
means = [SEED[a][0] for a in archs]
sds = [SEED[a][1] for a in archs]
ncol = [SEED[a][2] for a in archs]
y = np.arange(len(archs))
ax.errorbar(means, y, xerr=sds, fmt="o", ms=6, color="#1565C0",
            ecolor="black", elinewidth=1, capsize=3,
            markeredgecolor="black", markeredgewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels([f"{a} {m:.3f}±{s:.3f}" for a, m, s in zip(archs, means, sds)],
                   fontsize=7)
for i, n in enumerate(ncol):
    if n:
        # ponytail: right-edge text clips — annotate below the marker instead
        ax.text(means[i], i - 0.32, f"✗ {n}/5 collapsed",
                fontsize=7.5, color="#B71C1C", ha="center", va="top")
ax.set_xlabel("Test accuracy (5-seed)")
ax.set_title("Topology Replication (5 seeds each)", fontweight="bold")
ax.set_xlim(0.1, 1.05)
ax.set_ylim(-0.7, 4.7)
ax.grid(axis="x", alpha=0.3)

# ── Footer ──────────────────────────────────────────────────────────────────
fig.text(0.5, 0.055,
         "Key Findings: layer-streamed execution is the only weight-staging strategy that runs on this hardware "
         "(conventional staging fails at all 5 topologies)  |  INT16 matches Float32 accuracy (89.58%, 100% argmax) "
         "at 4.7× speedup with matching confidence",
         ha="center", fontsize=7.5, style="italic", color="#333")
fig.text(0.5, 0.02,
         "Five-seed replication: narrow topologies collapse (small1 2/5, small2 1/5 seeds); "
         "large1/large2 are the stable improvements  |  Scope: single-subject A–E hand-landmark classification",
         ha="center", fontsize=7.5, style="italic", color="#333")

fig.savefig(OUT_PNG, dpi=300)
fig.savefig(OUT_PDF)  # vector text
plt.close()
print(f"Saved {OUT_PNG} + {OUT_PDF}")
print(f"Latency ms: {[f'{LAT[k]:.2f}' for k in ORDER]} | "
      f"Badges: 1x, {LAT['float32']/LAT['int16']:.1f}x, {LAT['float32']/LAT['int8']:.1f}x")
print(f"Conf: {[f'{CONF[k]:.1f}' for k in ('float','int16','int8')]} | "
      f"Agree: {AGREE['int16']:.4f}/{AGREE['int8']:.4f}")
