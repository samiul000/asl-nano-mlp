"""Compare float, INT16, and INT8 models side-by-side.

Generates:
    results/model_comparison_all.csv  — full comparison table
    results/int8_confusion_matrix.png — INT8 confusion matrix heatmap
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
)

LABELS = ["A", "B", "C", "D", "E"]
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(42, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 5),
        )

    def forward(self, x):
        return self.net(x)


def load_split(path):
    X, y = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            X.append([float(v) for v in row[:42]])
            y.append(LABEL2IDX[row[42].strip().upper()])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def quantize_int16(weight_np, bias_np):
    row_max = np.abs(weight_np).max(axis=1, keepdims=True)
    scales = np.where(row_max > 1e-10, row_max / 32767.0, 1.0)
    w_q = np.clip(np.round(weight_np / scales), -32768, 32767).astype(np.int16)
    return w_q, scales.flatten().astype(np.float32), bias_np.astype(np.float32)


def quantize_int8(weight_np, bias_np):
    row_max = np.abs(weight_np).max(axis=1, keepdims=True)
    scales = np.where(row_max > 1e-10, row_max / 127.0, 1.0)
    w_q = np.clip(np.round(weight_np / scales), -128, 127).astype(np.int8)
    return w_q, scales.flatten().astype(np.float32), bias_np.astype(np.float32)


def inference(x, layers, dtype):
    act = x
    for k, (w, scales, bias) in enumerate(layers):
        w_f = w.astype(np.float32) * scales[:, None]
        act = act @ w_f.T + bias
        if k < len(layers) - 1:
            act = np.clip(act, 0, 32767)
    return act


def plot_confusion_matrix(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(LABELS)),
           yticks=np.arange(len(LABELS)),
           xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="True",
           title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    X_test, y_test = load_split(Path("dataset/test.csv"))
    print(f"Test samples: {len(X_test)}")

    # load model
    state = torch.load("model.pt", map_location="cpu", weights_only=True)
    model = MLP()
    model.load_state_dict(state)
    model.eval()

    layers_raw = []
    for i in [0, 2, 4]:
        w = model.net[i].weight.detach().numpy()
        b = model.net[i].bias.detach().numpy()
        layers_raw.append((w, b))

    # quantize
    layers_int16 = [quantize_int16(w, b) for w, b in layers_raw]
    layers_int8 = [quantize_int8(w, b) for w, b in layers_raw]

    # inference
    float_logits = X_test.copy()
    for k, (w, b) in enumerate(layers_raw):
        float_logits = float_logits @ w.T + b
        if k < len(layers_raw) - 1:
            float_logits = np.clip(float_logits, 0, 32767)

    int16_logits = inference(X_test, layers_int16, np.float32)
    int8_logits = inference(X_test, layers_int8, np.float32)

    float_pred = np.argmax(float_logits, axis=1)
    int16_pred = np.argmax(int16_logits, axis=1)
    int8_pred = np.argmax(int8_logits, axis=1)

    # per-class metrics
    float_report = classification_report(y_test, float_pred, target_names=LABELS, output_dict=True)
    int16_report = classification_report(y_test, int16_pred, target_names=LABELS, output_dict=True)
    int8_report = classification_report(y_test, int8_pred, target_names=LABELS, output_dict=True)

    float_cm = confusion_matrix(y_test, float_pred)
    int16_cm = confusion_matrix(y_test, int16_pred)
    int8_cm = confusion_matrix(y_test, int8_pred)

    # print comparison
    print(f"\n{'Model':<12} {'Accuracy':>10} {'Macro P':>10} {'Macro R':>10} {'Macro F1':>10} {'Agreement':>10}")
    print("-" * 65)
    for name, pred, report in [("Float", float_pred, float_report),
                                ("INT16", int16_pred, int16_report),
                                ("INT8", int8_pred, int8_report)]:
        acc = accuracy_score(y_test, pred)
        p = report["macro avg"]["precision"]
        r = report["macro avg"]["recall"]
        f1 = report["macro avg"]["f1-score"]
        agree = np.mean(float_pred == pred) if name != "Float" else 1.0
        print(f"{name:<12} {acc:>10.4f} {p:>10.4f} {r:>10.4f} {f1:>10.4f} {agree:>10.4f}")

    # write CSV
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / "model_comparison_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "accuracy", "precision", "recall", "f1", "agreement", "weight_bytes", "flash_pct"])
        w.writerow(["float", f"{accuracy_score(y_test, float_pred):.4f}",
                     f"{float_report['macro avg']['precision']:.4f}",
                     f"{float_report['macro avg']['recall']:.4f}",
                     f"{float_report['macro avg']['f1-score']:.4f}",
                     "1.0000", "7744", "0%"])
        w.writerow(["int16", f"{accuracy_score(y_test, int16_pred):.4f}",
                     f"{int16_report['macro avg']['precision']:.4f}",
                     f"{int16_report['macro avg']['recall']:.4f}",
                     f"{int16_report['macro avg']['f1-score']:.4f}",
                     f"{np.mean(float_pred == int16_pred):.4f}",
                     "3872", "57%"])
        w.writerow(["int8", f"{accuracy_score(y_test, int8_pred):.4f}",
                     f"{int8_report['macro avg']['precision']:.4f}",
                     f"{int8_report['macro avg']['recall']:.4f}",
                     f"{int8_report['macro avg']['f1-score']:.4f}",
                     f"{np.mean(float_pred == int8_pred):.4f}",
                     "1936", "TBD"])

        w.writerow([])
        w.writerow(["model", "class", "precision", "recall", "f1", "support"])
        for name, report in [("float", float_report), ("int16", int16_report), ("int8", int8_report)]:
            for lbl in LABELS:
                r = report[lbl]
                w.writerow([name, lbl, f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                            f"{r['f1-score']:.4f}", int(r['support'])])

    print(f"\nSaved results/model_comparison_all.csv")

    # INT8 confusion matrix
    plot_confusion_matrix(int8_cm, "Confusion Matrix", out_dir / "int8_confusion_matrix.png")

    # INT16 confusion matrix (for reference)
    plot_confusion_matrix(int16_cm, "Confusion Matrix", out_dir / "int16_confusion_matrix.png")

    # Float confusion matrix
    plot_confusion_matrix(float_cm, "Confusion Matrix", out_dir / "confusion_matrix.png")


if __name__ == "__main__":
    main()
