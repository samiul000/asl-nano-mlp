"""Step 3 — Dataset C: architecture scaling (training half).

Trains Small1/Small2/Large1/Large2 variants with the same recipe as
train.py (Adam lr=1e-3, bs=32, 100 epochs) and evaluates on test.csv.

Outputs:
    experiments/models/<name>.pt
    experiments/results/dataset_c_scaling.csv   (accuracy + param count;
                                                 latency/flash filled by later steps)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from train import MLP, load_split

# name -> hidden layer widths (42 inputs, 5 classes fixed)
ARCHS = {
    "small1": [16, 8],
    "small2": [24, 12],
    "current": [32, 16],
    "large1": [48, 24],
    "large2": [64, 32],
}


class ScaledMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        layers, prev = [], 42
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 5))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_arch(name, hidden, X_train, y_train, X_val, y_val, X_test, y_test,
               epochs=100, batch=32, seed=42):
    torch.manual_seed(seed)
    model = ScaledMLP(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    X_t, y_t = torch.tensor(X_train), torch.tensor(y_train)
    X_v = torch.tensor(X_val)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        test_acc = accuracy_score(y_test, model(torch.tensor(X_test)).argmax(1).numpy())
        val_acc = accuracy_score(y_val, model(X_v).argmax(1).numpy())
    return model, val_acc, test_acc


def main():
    data = ROOT / "dataset"
    X_train, y_train = load_split(data / "train.csv")
    X_val, y_val = load_split(data / "val.csv")
    X_test, y_test = load_split(data / "test.csv")
    print(f"Train {len(X_train)}  Val {len(X_val)}  Test {len(X_test)}")

    models_dir = ROOT / "experiments" / "models"
    results_dir = ROOT / "experiments" / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # reuse existing current model instead of retraining
    current_state = torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True)

    rows = []
    for name, hidden in ARCHS.items():
        if name == "current":
            model = ScaledMLP(hidden)
            model.load_state_dict(current_state)
            model.eval()
            with torch.no_grad():
                test_acc = accuracy_score(y_test, model(torch.tensor(X_test)).argmax(1).numpy())
                val_acc = accuracy_score(y_val, model(torch.tensor(X_val)).argmax(1).numpy())
        else:
            print(f"Training {name} (hidden={hidden})...")
            model, val_acc, test_acc = train_arch(name, hidden, X_train, y_train,
                                                  X_val, y_val, X_test, y_test)
        torch.save(model.state_dict(), models_dir / f"{name}.pt")
        params = count_params(model)
        macs = 42 * hidden[0] + hidden[0] * hidden[1] + hidden[1] * 5
        print(f"{name}: val_acc={val_acc:.4f} test_acc={test_acc:.4f} params={params} MACs={macs}")
        rows.append([name, "x".join(map(str, [42] + hidden + [5])), params, macs,
                     f"{test_acc:.4f}", "", ""])

    out_path = results_dir / "dataset_c_scaling.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arch", "shape", "params", "macs", "test_accuracy",
                    "infer_us", "flash_bytes"])
        w.writerows(rows)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
