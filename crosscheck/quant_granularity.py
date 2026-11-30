"""Controlled quantization comparison: is the TinyMaix int8 gain caused by
per-tensor weight quantization?

All rows run on the same test split (dataset/test.csv, 1507 samples) and the same
float weights (convert/weights.npz). Two variables are varied one at a time:

  weights     float | per-row int8 | per-tensor int8
  evaluation  continuous (dequantised float matmul) | full-integer (int8
              activations, as TinyMaix runs)

Rows:
  float                     reference
  int8 per-row, dequant     the repository's own int8 build (compare_models.py)
  int8 per-tensor, dequant  same evaluator, only the granularity changed
  int8 per-tensor, full-int TinyMaix path (verify_int.py)

Comparing rows 2 and 3 says whether granularity alone moves accuracy. Comparing 3
and 4 says whether the activation handling does. Nothing here is claimed as causal
beyond what these rows show.

Usage:
    python crosscheck/quant_granularity.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["A", "B", "C", "D", "E"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_test():
    import csv
    X, y = [], []
    with open(ROOT / "dataset" / "test.csv", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) < 43:
                continue
            X.append([float(v) for v in row[:42]])
            y.append(LABELS.index(row[42].strip().upper()))
    return np.array(X, dtype=np.float32), np.array(y)


def q_per_row(w):
    s = np.abs(w).max(axis=1) / 127.0
    s = np.where(s > 1e-10, s, 1.0)
    return np.clip(np.round(w / s[:, None]), -127, 127), s


def q_per_tensor(w):
    s = np.abs(w).max() / 127.0
    s = s if s > 1e-10 else 1.0
    return np.clip(np.round(w / s), -127, 127), np.full(w.shape[0], s)


def dequant_eval(X, Wq, S, B):
    a = X.astype(np.float32)
    for k in range(3):
        wf = Wq[k].astype(np.float32) * S[k][:, None]
        a = a @ wf.T + B[k]
        if k < 2:
            a = np.clip(a, 0, 32767)
    return np.argmax(a, axis=1)


def main():
    X, y = load_test()
    npz = np.load(ROOT / "tinymaix_baseline" / "convert" / "weights.npz")
    W = [npz[f"w{k}"].astype(np.float32) for k in range(3)]
    B = [npz[f"b{k}"].astype(np.float32) for k in range(3)]

    rows = {}

    # float
    a = X.astype(np.float32)
    for k in range(3):
        a = a @ W[k].T + B[k]
        if k < 2:
            a = np.clip(a, 0, 32767)
    rows["float"] = np.argmax(a, axis=1)

    # int8, two granularities, dequantised-float evaluation
    for name, q in [("int8_per_row_dequant", q_per_row), ("int8_per_tensor_dequant", q_per_tensor)]:
        Wq, S = [], []
        for k in range(3):
            wq, s = q(W[k])
            Wq.append(wq)
            S.append(s)
        rows[name] = dequant_eval(X, Wq, S, B)

    # TinyMaix full-integer per-tensor (the deployed model)
    vi = load_module("vi", ROOT / "tinymaix_baseline" / "convert" / "verify_int.py")
    tm = vi.parse_tmdl((ROOT / "tinymaix_baseline" / "convert" / "asl_int8.tmdl").read_bytes())
    rows["int8_per_tensor_full_integer"] = np.array(
        [int(np.argmax(vi.run_one(tm, np.array([float(v) for v in x])))) for x in X])

    acc = {k: round(float((v == y).mean()), 4) for k, v in rows.items()}
    report = {"test_samples": int(len(y)), "accuracy": acc}
    out = ROOT / "crosscheck" / "quant_granularity.json"
    out.write_text(json.dumps(report, indent=2))

    # Self-check: the per-row dequantised-float row is the repository's published
    # int8 scheme. If the evaluator drifts, this fails instead of silently moving.
    published_int8 = 0.8845
    assert abs(acc["int8_per_row_dequant"] - published_int8) < 0.0005, (
        f"per-row int8 {acc['int8_per_row_dequant']} != published {published_int8}")

    print(f"wrote {out}\n")
    print(f"{len(y)} test samples")
    for k, v in acc.items():
        print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()
