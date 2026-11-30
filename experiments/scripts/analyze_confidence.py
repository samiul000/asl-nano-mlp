"""Dataset G — confidence standard deviation + confidence vs correctness.

Inputs:
    results/stream_log*.csv          (streaming confidence samples)
    dataset/test.csv + model.pt     (correctness pairing)

Outputs:
    experiments/results/dataset_g_confidence.csv
    experiments/results/dataset_g_reliability.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from compare_models import LABELS, MLP, load_split

BUCKETS = [0, 20, 40, 60, 80, 90, 95, 100]


def stream_stats():
    logs = {
        "float": ROOT / "output" / "stream_log_float.csv",
        "int16": ROOT / "output" / "stream_log.csv",
        "int8": ROOT / "output" / "stream_log_int8.csv",
    }
    rows = []
    for name, path in logs.items():
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        confs = []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    confs.append(float(row["confidence"]))
                except (ValueError, KeyError):
                    continue
        confs = np.array(confs)
        rows.append((name, len(confs), confs.mean(), confs.std()))
        print(f"{name}: n={len(confs)} mean={confs.mean():.2f}% std={confs.std():.2f}")
    return rows


def correctness_curve():
    X, y = load_split(ROOT / "dataset" / "test.csv")
    model = MLP()
    model.load_state_dict(torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X)), dim=1).numpy()
    conf = probs.max(axis=1) * 100.0
    correct = (probs.argmax(axis=1) == y)

    rows = []
    edges = list(BUCKETS)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi) if hi < 100 else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        acc = float(correct[m].mean()) if n else float("nan")
        rows.append((f"{lo}-{hi}", n, f"{acc:.4f}" if n else ""))
        print(f"bucket {lo}-{hi}: n={n} accuracy={acc:.3f}")
    return conf, correct, rows


def main():
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # std across streaming logs
    stream_rows = stream_stats()

    conf, correct, bucket_rows = correctness_curve()
    overall_std = conf.std()

    out_path = out_dir / "dataset_g_confidence.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "n", "mean_confidence_pct", "std_confidence_pct"])
        for name, n, mean, std in stream_rows:
            w.writerow([f"stream_{name}", n, f"{mean:.2f}", f"{std:.2f}"])
        w.writerow(["test_set_float", len(conf), f"{conf.mean():.2f}", f"{overall_std:.2f}"])
        w.writerow([])
        w.writerow(["confidence_bucket_pct", "n", "accuracy"])
        for r in bucket_rows:
            w.writerow(r)
    print(f"Saved {out_path}")

    # reliability plot
    centers = [(a + b) / 2 for a, b in zip(BUCKETS[:-1], BUCKETS[1:])]
    accs = []
    for a, b in zip(BUCKETS[:-1], BUCKETS[1:]):
        m = (conf >= a) & (conf < b) if b < 100 else (conf >= a) & (conf <= b)
        accs.append(correct[m].mean() * 100 if m.sum() else np.nan)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(centers, accs, "o-", label="Model")
    ax.plot([0, 100], [0, 100], "--", color="gray", label="Perfect calibration")
    ax.set(xlabel="Confidence (%)", ylabel="Accuracy (%)",
           title="Confidence vs Correctness")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "dataset_g_reliability.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
