"""Reconcile the three accuracy numbers and the TinyMaix software reference.

Everything is evaluated on the same held-out split, dataset/test.csv (1507
samples), so the numbers are directly comparable:

  float          the pure float32 checkpoint (tinymaix_baseline/convert/weights.npz)
  int16          the firmware-faithful integer path over firmware/.../model.h
  int8 (TinyMaix) the packed .tmdl run through the integer simulator, plus the
                 on-device predictions from tinymaix_baseline/

It reports each model's accuracy, every pairwise prediction agreement, and the
exact samples where the TinyMaix device run disagrees with its own quantized
software reference (the integer simulation of the same .tmdl).

Calibration note: the int8 model was quantized with a representative dataset drawn
only from dataset/train.csv (build_tflite.py, quantize_int8.py), never test.csv.

Usage:
    python crosscheck/accuracy_crosscheck.py
"""
import csv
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


vb = load_module("vb", ROOT / "block_buffer_baseline" / "validate_block.py")
vi = load_module("vi", ROOT / "tinymaix_baseline" / "convert" / "verify_int.py")

X, y = vb.load_test()
y = np.array(y)
Xnp = np.array(X, dtype=np.float32)


def load_device(path):
    d = {}
    if not Path(path).exists():
        return d
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d[int(r["sample_idx"])] = LABELS.index(r["pred_label"])
    return d


# --- the three models, all on the same split ---
npz = np.load(ROOT / "tinymaix_baseline" / "convert" / "weights.npz")
Wf = [npz[f"w{k}"].astype(np.float32) for k in range(3)]
Bf = [npz[f"b{k}"].astype(np.float32) for k in range(3)]


def float_forward(a):
    for k in range(3):
        a = a @ Wf[k].T + Bf[k]
        if k < 2:
            a = np.clip(a, 0, 32767)
    return a


float_pred = np.argmax(float_forward(Xnp), axis=1)

m16 = vb.load_model()
int16_pred = np.array([max(range(5), key=lambda k: o[k]) for o in (vb.forward(x, m16) for x in X)])

tm = vi.parse_tmdl((ROOT / "tinymaix_baseline" / "convert" / "asl_int8.tmdl").read_bytes())
int8_sim_pred = np.array([int(np.argmax(vi.run_one(tm, np.array([float(v) for v in x])))) for x in X])

models = {
    "float": float_pred,
    "int16_firmware_path": int16_pred,
    "int8_tinymaix_sim": int8_sim_pred,
}
device = {
    "int16_reference_device": load_device(ROOT / "block_buffer_baseline/results/serial_logs/bb_accuracy_reference.csv"),
    "tinymaix_int8_device": load_device(ROOT / "tinymaix_baseline/results/serial_logs/asl_accuracy_asl_int8.csv"),
}
for name, preds in device.items():
    if preds:
        models[name] = np.array([preds[i] for i in range(len(X))])


def acc(preds):
    return round(float((preds == y).mean()), 4)


def agree(a, b):
    return round(float((a == b).mean()), 4)


def mismatch_indices(a, b):
    return [int(i) for i in np.where(a != b)[0]]


report = {
    "test_samples": int(len(y)),
    "calibration": "int8 representative dataset drawn only from dataset/train.csv (no test samples)",
    "accuracy": {name: acc(p) for name, p in models.items()},
    "agreement_matrix": {a: {b: agree(models[a], models[b]) for b in models} for a in models},
}

# TinyMaix device vs its own quantized software reference
if "tinymaix_int8_device" in models and "int8_tinymaix_sim" in models:
    dev = models["tinymaix_int8_device"]
    sim = models["int8_tinymaix_sim"]
    idx = mismatch_indices(dev, sim)
    report["tinymaix_device_vs_software_reference"] = {
        "agreement": agree(dev, sim),
        "mismatch_count": len(idx),
        "mismatch_samples": [
            {"idx": i, "ground_truth": LABELS[int(y[i])],
             "device_pred": LABELS[int(dev[i])], "sim_pred": LABELS[int(sim[i])]}
            for i in idx
        ],
    }

# int16 device vs the integer simulation (should be exact)
if "int16_reference_device" in models and "int16_firmware_path" in models:
    d = models["int16_reference_device"]
    s = models["int16_firmware_path"]
    idx = mismatch_indices(d, s)
    report["int16_device_vs_simulation"] = {
        "agreement": agree(d, s), "mismatch_count": len(idx),
        "mismatch_samples": [{"idx": i, "ground_truth": LABELS[int(y[i])],
                              "device_pred": LABELS[int(d[i])], "sim_pred": LABELS[int(s[i])]}
                             for i in idx],
    }

out = ROOT / "crosscheck" / "accuracy_crosscheck.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2))

print(f"wrote {out}")
print(f"{len(y)} test samples\n")
print("accuracy:")
for name, a in report["accuracy"].items():
    print(f"  {name:26s} {a}")
print("\nagreement matrix:")
names = list(models)
print("  " + " " * 26 + "".join(f"{n[:12]:>14s}" for n in names))
for a in names:
    print(f"  {a:26s}" + "".join(f"{report['agreement_matrix'][a][b]:14.4f}" for b in names))
if "tinymaix_device_vs_software_reference" in report:
    m = report["tinymaix_device_vs_software_reference"]
    print(f"\nTinyMaix device vs software reference: agree {m['agreement']}, "
          f"{m['mismatch_count']} mismatch")
    for s in m["mismatch_samples"]:
        print(f"  idx {s['idx']:5d}  gt {s['ground_truth']}  device {s['device_pred']}  sim {s['sim_pred']}")
