"""Quantize the ASL MLP to TinyMaix INT8 and pack a .tmdl.

Full-integer post-training quantization, the same flavour TinyMaix is designed
for (int8 weights *and* int8 activations). Weights use per-tensor symmetric
scales because upstream ``tml_fc`` reads only ``ws[0]``. Activations use
asymmetric affine ranges calibrated on dataset/train.csv (never on test).

This is the numpy path: it does not need TensorFlow. The official
Keras->TFLite->tflite2tmdl path is build_tflite.py; whichever is used, the
resulting .tmdl is validated the same way by verify_int.py.

Usage:
    python convert/quantize_int8.py --weights convert/weights.npz \
        --data dataset --out convert/asl_int8
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import tmdl_pack as tp

LABELS = ["A", "B", "C", "D", "E"]
QMIN, QMAX = -128, 127


def load_features(path):
    X = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            X.append([float(v) for v in row[:42]])
    return np.array(X, dtype=np.float64)


def quant_range(rmin, rmax):
    """Asymmetric affine range -> (scale, zero_point), zero always representable."""
    rmin = min(rmin, 0.0)
    rmax = max(rmax, 0.0)
    if rmax == rmin:
        rmax = rmin + 1e-6
    scale = (rmax - rmin) / (QMAX - QMIN)
    zp = int(round(QMIN - rmin / scale))
    zp = int(np.clip(zp, QMIN, QMAX))
    return scale, zp


def quant_weight(w):
    """Per-tensor symmetric int8 weight quantization."""
    w = np.asarray(w, dtype=np.float64)
    amax = np.abs(w).max()
    scale = amax / 127.0 if amax > 0 else 1.0
    wq = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return wq, np.float32(scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="convert/weights.npz")
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="convert/asl_int8")
    args = ap.parse_args()

    npz = np.load(args.weights)
    W = [npz[f"w{k}"] for k in range(3)]
    B = [npz[f"b{k}"] for k in range(3)]

    Xcal = load_features(Path(args.data) / "train.csv")

    # --- calibrate activation ranges on the calibration split ---
    a_in_min, a_in_max = float(Xcal.min()), float(Xcal.max())
    z0 = Xcal @ W[0].T + B[0]
    h1 = np.maximum(z0, 0.0)
    z1 = h1 @ W[1].T + B[1]
    h2 = np.maximum(z1, 0.0)
    z2 = h2 @ W[2].T + B[2]
    ranges = [
        (a_in_min, a_in_max),          # network input
        (0.0, float(h1.max())),        # FC1 input (relu(FC0))
        (0.0, float(h2.max())),        # FC2 input (relu(FC1))
        (float(z2.min()), float(z2.max())),  # network output (FC2 logits)
    ]
    q = [quant_range(lo, hi) for lo, hi in ranges]
    (in_s, in_zp) = q[0]
    a1_s, a1_zp = q[1]
    a2_s, a2_zp = q[2]
    out_s, out_zp = q[3]

    # --- weights + int32 bias (b / (in_scale * w_scale)) ---
    layers = []
    layer_in = [(in_s, in_zp), (a1_s, a1_zp), (a2_s, a2_zp)]
    layer_out = [(a1_s, a1_zp), (a2_s, a2_zp), (out_s, out_zp)]
    for k in range(3):
        wq, ws = quant_weight(W[k])
        is_, iz_ = layer_in[k]
        os_, oz_ = layer_out[k]
        bq = np.round(B[k] / (is_ * float(ws))).astype(np.int64)
        layers.append(dict(
            name="FULLY_CONNECTED", is_keep=0,
            is_output=1 if k == 2 else 0,
            in_shape=[1, int(wq.shape[1])], out_shape=[1, int(wq.shape[0])],
            i_scale=is_, i_zeropoint=iz_, o_scale=os_, o_zeropoint=oz_,
            weight=wq, w_scale=np.array([ws], dtype=np.float32),
            w_zeropoint=np.array([0]), bias=bq,
            fused_activation_function=1 if k < 2 else 0,
        ))

    tmdl_path = args.out + ".tmdl"
    raw, info = tp.pack_tmdl(layers, tmdl_path, out_deq=1, in_dims=[42], out_dims=[5])

    meta = {
        "method": "numpy_ptq_int8",
        "input_scale": in_s, "input_zeropoint": in_zp,
        "activation_ranges": [[lo, hi] for lo, hi in ranges],
        "weight_scales": [float(np.asarray(l["w_scale"])[0]) for l in layers],
        "model_size": info["model_size"],
        "mdl_buf_len": info["mdl_buf_len"],
        "lbuf_len": info["lbuf_len"],
        "layer_sizes": info["layer_sizes"],
    }
    Path(args.out + ".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("wrote", tmdl_path, "and", args.out + ".h")


if __name__ == "__main__":
    main()
