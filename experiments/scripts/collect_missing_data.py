"""Collect missing data: confusion matrices + hidden-layer representations.

Outputs:
    experiments/results/dataset_f_raw_predictions.csv   — per-sample predictions
    experiments/results/dataset_h_hidden_activations.csv — hidden-layer activations
"""
import csv, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from compare_models import LABELS, MLP, inference, load_split, quantize_int16, quantize_int8

import torch


def main():
    X_test, y_test = load_split(ROOT / "dataset" / "test.csv")

    state = torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True)
    model = MLP()
    model.load_state_dict(state)
    model.eval()

    layers_raw = [(model.net[i].weight.detach().numpy(), model.net[i].bias.detach().numpy())
                  for i in [0, 2, 4]]
    layers_int16 = [quantize_int16(w, b) for w, b in layers_raw]
    layers_int8 = [quantize_int8(w, b) for w, b in layers_raw]

    def float_logits(x):
        act = x
        for k, (w, b) in enumerate(layers_raw):
            act = act @ w.T + b
            if k < len(layers_raw) - 1:
                act = np.clip(act, 0, 32767)
        return act

    def float_hidden(x):
        """Return hidden layer activations (after first hidden layer)."""
        act = x @ layers_raw[0][0].T + layers_raw[0][1]
        act = np.clip(act, 0, 32767)
        return act

    def float_all_layers(x):
        """Return activations at each layer."""
        acts = [x]
        act = x
        for k, (w, b) in enumerate(layers_raw):
            act = act @ w.T + b
            if k < len(layers_raw) - 1:
                act = np.clip(act, 0, 32767)
            acts.append(act)
        return acts

    preds = {
        "float": float_logits(X_test),
        "int16": inference(X_test, layers_int16, np.float32),
        "int8": inference(X_test, layers_int8, np.float32),
    }

    # ── 1. Raw predictions for confusion matrices ────────────────────────────
    out_dir = ROOT / "experiments" / "results"
    raw_path = out_dir / "dataset_f_raw_predictions.csv"

    with open(raw_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_idx", "ground_truth", "gt_label",
                     "float_pred", "float_conf", "int16_pred", "int16_conf",
                     "int8_pred", "int8_conf",
                     "float_correct", "int16_correct", "int8_correct"])
        for i in range(len(y_test)):
            gt = int(y_test[i])
            row = [i, gt, LABELS[gt]]
            for name in ["float", "int16", "int8"]:
                logits = preds[name][i]
                probs = np.exp(logits) / np.exp(logits).sum()
                pred = int(np.argmax(probs))
                conf = float(probs[pred])
                row.extend([pred, f"{conf:.6f}"])
            # Correctness flags
            for name in ["float", "int16", "int8"]:
                pred = int(np.argmax(preds[name][i]))
                row.append(1 if pred == gt else 0)
            w.writerow(row)

    print(f"Saved {raw_path} ({len(y_test)} samples)")

    # ── 2. Confusion matrices from raw predictions ───────────────────────────
    for name in ["float", "int16", "int8"]:
        y_pred = np.argmax(preds[name], axis=1)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(LABELS))))
        cm_path = out_dir / f"dataset_f_confusion_{name}.csv"
        with open(cm_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([""] + LABELS)
            for j, lbl in enumerate(LABELS):
                w.writerow([lbl] + list(cm[j]))
        print(f"Saved {cm_path}")

    # ── 3. Hidden-layer activations for representation analysis ──────────────
    hidden = float_hidden(X_test)  # (N, 32) — first hidden layer output
    all_acts = float_all_layers(X_test)

    hidden_path = out_dir / "dataset_h_hidden_activations.csv"
    with open(hidden_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["sample_idx", "ground_truth", "gt_label"]
        header += [f"h1_{j}" for j in range(hidden.shape[1])]
        header += [f"h2_{j}" for j in range(all_acts[2].shape[1])]
        w.writerow(header)
        for i in range(len(y_test)):
            gt = int(y_test[i])
            row = [i, gt, LABELS[gt]]
            row += [f"{v:.6f}" for v in hidden[i]]
            row += [f"{v:.6f}" for v in all_acts[2][i]]
            w.writerow(row)

    print(f"Saved {hidden_path} ({len(y_test)} samples, {hidden.shape[1]}+{all_acts[2].shape[1]} dims)")

    # ── 4. Per-class summary from confusion matrices ─────────────────────────
    for name in ["float", "int16", "int8"]:
        y_pred = np.argmax(preds[name], axis=1)
        report = classification_report(y_test, y_pred, target_names=LABELS,
                                       output_dict=True, zero_division=0)
        print(f"\n{name.upper()}:")
        for lbl in LABELS:
            r = report[lbl]
            print(f"  {lbl}: P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1-score']:.3f}")
        print(f"  Overall accuracy: {report['accuracy']:.4f}")


if __name__ == "__main__":
    main()
