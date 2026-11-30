"""Dataset F — per-class precision/recall/F1 for float, INT16, INT8.

Output:
    experiments/results/dataset_f_perclass.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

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

    preds = {
        "float": np.argmax(float_logits(X_test), axis=1),
        "int16": np.argmax(inference(X_test, layers_int16, np.float32), axis=1),
        "int8": np.argmax(inference(X_test, layers_int8, np.float32), axis=1),
    }

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dataset_f_perclass.csv"

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "class", "precision", "recall", "f1", "support"])
        for name, pred in preds.items():
            report = classification_report(y_test, pred, target_names=LABELS,
                                           output_dict=True, zero_division=0)
            for lbl in LABELS:
                r = report[lbl]
                w.writerow([name, lbl, f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                            f"{r['f1-score']:.4f}", int(r["support"])])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
