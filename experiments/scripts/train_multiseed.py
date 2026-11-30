"""Multi-seed training variance study: 5 seeds x 5 topologies.

Frozen-deployment protocol: existing best checkpoints
(experiments/models/<arch>.pt, root model.pt) and ALL firmware/headers are
untouched. Per-seed checkpoints -> <arch>_s<seed>.pt; per-seed accuracies ->
experiments/results/dataset_c_multiseed.csv (resumable: skips existing .pt).

Output:
    experiments/models/<arch>_s<seed>.pt   (25 files)
    experiments/results/dataset_c_multiseed.csv
"""
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "scripts"))

from train import load_split
from train_scaling import ARCHS, train_arch

SEEDS = [42, 123, 0, 1, 2]


def main():
    data = ROOT / "dataset"
    X_train, y_train = load_split(data / "train.csv")
    X_val, y_val = load_split(data / "val.csv")
    X_test, y_test = load_split(data / "test.csv")
    print(f"Train {len(X_train)}  Val {len(X_val)}  Test {len(X_test)}", flush=True)

    models_dir = ROOT / "experiments" / "models"
    results_dir = ROOT / "experiments" / "results"
    models_dir.mkdir(parents=True, exist_ok=True)

    out_path = results_dir / "dataset_c_multiseed.csv"
    only = set(sys.argv[1:]) or None  # optional arch filter, e.g. small1 small2
    # Resumable: preload existing rows so a rerun only trains what's missing.
    done = set()
    if out_path.exists():
        with open(out_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["arch"], int(r["seed"])))
                ckpt = models_dir / f"{r['arch']}_s{r['seed']}.pt"
                if not ckpt.exists():
                    done.discard((r["arch"], int(r["seed"])))
        print(f"Resuming: {len(done)} (arch, seed) already done", flush=True)

    import torch

    with open(out_path, "a" if done else "w", newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(["arch", "seed", "val_acc", "test_acc"])
        for name, hidden in ARCHS.items():
            if only and name not in only:
                continue
            for seed in SEEDS:
                if (name, seed) in done:
                    continue
                # torch seed inside train_arch; numpy/python here for hygiene
                random.seed(seed)
                np.random.seed(seed)
                t0 = time.time()
                model, val_acc, test_acc = train_arch(
                    name, hidden, X_train, y_train, X_val, y_val,
                    X_test, y_test, seed=seed)
                dt = time.time() - t0
                torch.save(model.state_dict(), models_dir / f"{name}_s{seed}.pt")
                w.writerow([name, seed, f"{val_acc:.4f}", f"{test_acc:.4f}"])
                f.flush()
                print(f"{name} seed={seed}: val={val_acc:.4f} test={test_acc:.4f} ({dt:.0f}s)",
                      flush=True)

    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
