"""Generate the weight-staging and external-runtime comparison figures.

Reads the machine-readable benchmark CSVs produced by the block-buffer and
TinyMaix experiments and writes two figures into article/:

  fig_blockbuffer.png  block-buffered sweep (K = 1,2,4,8 vs the direct-flash reference)
  fig_runtime.png      three-arrangement latency breakdown and footprint comparison

Every plotted value comes from the CSVs; nothing is reconstructed by hand.
Run from the repository root:

    python experiments/scripts/generate_baseline_figures.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTICLE = os.path.join(ROOT, "article")
BB_CSV = os.path.join(ROOT, "block_buffer_baseline", "results", "block_buffer_benchmark.csv")
TM_CSV = os.path.join(ROOT, "tinymaix_baseline", "results", "tinymaix_benchmark.csv")

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


bb = read_csv(BB_CSV)
tm = read_csv(TM_CSV)

ref = next(r for r in bb if r["runtime"] == "direct_flash")
blocks = sorted((r for r in bb if r["runtime"] == "block_buffered"),
                key=lambda r: int(r["block_neurons"]))
tmx = next(r for r in tm if r["runtime"] == "tinymaix")

ref_us = float(ref["inference_mean_us"])
ref_sram = float(ref["static_sram_bytes"])
ref_stack = float(ref["stack_high_water_bytes"])
ceiling = 2048

ks = [int(r["block_neurons"]) for r in blocks]
buf_b = [int(r["buffer_bytes"]) for r in blocks]
lat_us = [float(r["inference_mean_us"]) for r in blocks]
sram_b = [float(r["static_sram_bytes"]) for r in blocks]
stack_b = [float(r["stack_high_water_bytes"]) for r in blocks]

# ── Figure 12: block-buffer sweep ────────────────────────────────────────────
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.8))

# Left: inference latency vs K
x = np.arange(len(ks) + 1)
lat_plot = [ref_us] + lat_us
axL.plot(x, lat_plot, "o-", color="#1565C0", linewidth=1.8, markersize=7,
         markeredgecolor="black", markeredgewidth=0.5, label="Mean inference")
axL.axhline(ref_us, color="#B71C1C", linestyle="--", linewidth=1.2,
            label=f"Direct-flash reference ({ref_us/1000:.2f} ms)")
for xi, us in zip(x[1:], lat_us):
    axL.annotate(f"+{(us/ref_us-1)*100:.1f}%", (xi, us), textcoords="offset points",
                 xytext=(0, 8), ha="center", fontsize=8, color="#B71C1C")
axL.set_xticks(x)
axL.set_xticklabels(["ref"] + [f"K={k}" for k in ks])
axL.set_ylabel("Mean inference latency (us)")
axL.set_title("Block-buffer latency vs block size")
axL.set_ylim(10000, max(lat_plot) * 1.05)
axL.legend(loc="lower right")
axL.grid(alpha=0.3)

# Right: static SRAM (+ stack high-water) vs K, against the 2,048 B ceiling
xr = np.arange(len(ks))
axR.bar(xr, sram_b, 0.55, color="#1565C0", edgecolor="black", linewidth=0.5,
        label="Static SRAM")
axR.bar(xr, stack_b, 0.55, bottom=sram_b, color="#90CAF9", edgecolor="black",
        linewidth=0.5, label="Stack high-water")
axR.axhline(ceiling, color="#B71C1C", linestyle="--", linewidth=1.5,
            label="2,048 B SRAM ceiling")
for xi, s, st in zip(xr, sram_b, stack_b):
    axR.text(xi, s + st + 20, f"{int(s + st)} B", ha="center", fontsize=8)
axR.set_xticks(xr)
axR.set_xticklabels([f"K={k}" for k in ks])
axR.set_ylabel("SRAM (B)")
axR.set_title("Block-buffer memory vs block size")
axR.set_ylim(0, ceiling * 1.08)
axR.legend(loc="lower right", fontsize=7)
axR.grid(axis="y", alpha=0.3)

fig.suptitle("Block-buffered weight staging: copy overhead vs SRAM saving", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(ARTICLE, "fig_blockbuffer.png"), dpi=300)
plt.close(fig)
print("fig_blockbuffer.png written")

# ── Figure 13: three-arrangement latency breakdown + footprint ───────────────
# Direct-flash and block-buffered rows carry prep=0; TinyMaix prep is separate.
labels = ["Direct-flash\nint16 (ref)", "Block-buffered\nint16 (K=8)", "TinyMaix\nint8"]

def parts(row, prep):
    inf = float(row["inference_mean_us"]) / 1000.0
    sm = float(row["end_to_end_mean_us"]) / 1000.0 - inf - prep
    return prep, inf, sm

ref_prep, ref_inf, ref_sm = parts(ref, 0.0)
b8 = next(r for r in blocks if int(r["block_neurons"]) == 8)
b8_prep, b8_inf, b8_sm = parts(b8, 0.0)
tm_prep = float(tmx["prep_mean_us"]) / 1000.0
tm_inf = float(tmx["inference_mean_us"]) / 1000.0
tm_sm = float(tmx["end_to_end_mean_us"]) / 1000.0 - tm_prep - tm_inf

prep = np.array([ref_prep, b8_prep, tm_prep])
inf = np.array([ref_inf, b8_inf, tm_inf])
sm = np.array([ref_sm, b8_sm, tm_sm])
totals = prep + inf + sm

fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.8))

xb = np.arange(len(labels))
axL.bar(xb, prep, 0.55, color="#FF9800", edgecolor="black", linewidth=0.5,
        label="On-device preprocessing")
axL.bar(xb, inf, 0.55, bottom=prep, color="#1565C0", edgecolor="black", linewidth=0.5,
        label="Inference call")
axL.bar(xb, sm, 0.55, bottom=prep + inf, color="#90CAF9", edgecolor="black",
        linewidth=0.5, label="Softmax")
for xi, t in zip(xb, totals):
    axL.text(xi, t + 0.3, f"{t:.2f} ms", ha="center", fontsize=8, fontweight="bold")
axL.set_xticks(xb)
axL.set_xticklabels(labels)
axL.set_ylabel("Latency (ms)")
axL.set_title("End-to-end latency breakdown")
axL.set_ylim(0, max(totals) * 1.18)
axL.legend(loc="upper left", fontsize=7)
axL.grid(axis="y", alpha=0.3)

# Right: firmware flash and model-data flash, with accuracy annotated
fw = [float(ref["flash_bytes"]) / 1024, float(b8["flash_bytes"]) / 1024,
      float(tmx["flash_bytes"]) / 1024]
model = [float(ref["model_flash_bytes"]) / 1024, float(b8["model_flash_bytes"]) / 1024,
         float(tmx["model_flash_bytes"]) / 1024]
w = 0.35
axR.bar(xb - w / 2, fw, w, color="#455A64", edgecolor="black", linewidth=0.5,
        label="Firmware flash")
axR.bar(xb + w / 2, model, w, color="#A5D6A7", edgecolor="black", linewidth=0.5,
        label="Model data flash")
accs = [float(ref["test_accuracy"]), float(b8["test_accuracy"]),
        float(tmx["test_accuracy"])]
for xi, (f, m, a) in enumerate(zip(fw, model, accs)):
    axR.text(xi, max(f, m) + 0.4, f"acc {a:.4f}", ha="center", fontsize=8)
axR.set_xticks(xb)
axR.set_xticklabels(labels)
axR.set_ylabel("Flash (KB)")
axR.set_title("Firmware and model flash")
axR.set_ylim(0, max(fw) * 1.25)
axR.legend(loc="upper right", fontsize=7)
axR.grid(axis="y", alpha=0.3)

fig.suptitle("Weight-staging and external-runtime comparison on the same board, checkpoint, and split", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(ARTICLE, "fig_runtime.png"), dpi=300)
plt.close(fig)
print("fig_runtime.png written")
