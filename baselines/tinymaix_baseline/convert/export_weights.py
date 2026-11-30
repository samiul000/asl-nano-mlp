"""Export the trained INT16 reference checkpoint to numpy for TinyMaix conversion.

Reads the *existing* checkpoint (default model.pt, the one behind the published
INT16 numbers) and writes weights.npz + weights.json. No retraining, no changes
to the reference artifacts.

Also re-derives the float32 baseline accuracy on dataset/test.csv as a sanity
gate: if this does not reproduce the published 89.58%, the checkpoint/data pair
being converted is not the one the paper measured.

Usage:
    python convert/export_weights.py --model model.pt --data dataset --out convert
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LABELS = ["A", "B", "C", "D", "E"]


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
            y.append(LABELS.index(row[42].strip().upper()))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.pt")
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="convert")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model = MLP()
    model.load_state_dict(state)
    model.eval()

    arrays, info = {}, {"source_ckpt": str(args.model), "layers": []}
    for k, i in enumerate([0, 2, 4]):
        w = model.net[i].weight.detach().numpy().astype(np.float32)  # [out, in] == tmdl layout
        b = model.net[i].bias.detach().numpy().astype(np.float32)
        arrays[f"w{k}"], arrays[f"b{k}"] = w, b
        info["layers"].append({"index": k, "in": int(w.shape[1]), "out": int(w.shape[0]),
                               "relu": k < 2})

    np.savez(out / "weights.npz", **arrays)

    # Sanity gate: reproduce the published float32 baseline on the identical test split.
    X, y = load_split(Path(args.data) / "test.csv")
    with torch.no_grad():
        logits = model(torch.from_numpy(X)).numpy()
    acc = float((logits.argmax(1) == y).mean())
    info["test_samples"] = int(len(y))
    info["float_test_accuracy"] = acc
    info["expected_float_accuracy"] = 0.8958
    info["matches_reference"] = abs(acc - 0.8958) < 1e-4

    (out / "weights.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    if not info["matches_reference"]:
        raise SystemExit("float accuracy does not reproduce the published baseline - wrong ckpt/data?")
    print(f"OK: wrote {out/'weights.npz'}")


if __name__ == "__main__":
    main()
