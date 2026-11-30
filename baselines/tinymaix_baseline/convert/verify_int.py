"""Integer-exact simulation of the TinyMaix AVR FC runtime over the packed .tmdl.

Reads the actual packed binary (not the source weights), runs the same integer
math the on-device tml_fc will run, and compares:

  * accuracy vs ground truth on dataset/test.csv
  * prediction agreement vs the reference float model
    (results/dataset_f_raw_predictions.csv, column float_pred)

This is the gate that a converted model is worth flashing: the firmware is only
trusted once this simulation matches the model we intend to deploy.

Timing is NOT covered here (needs hardware).

Usage:
    python convert/verify_int.py --tmdl convert/asl_int8.tmdl --data dataset \
        --ref results/dataset_f_raw_predictions.csv
"""
import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

LABELS = ["A", "B", "C", "D", "E"]
TML_FC = 2
TML_RESHAPE = 4


def parse_tmdl(data):
    (magic, mdl_type, out_deq, in_cnt, out_cnt, layer_cnt,
     buf_size, sub_size) = struct.unpack_from("<4sBBHHHII", data, 0)
    assert magic == b"MAIX", "bad magic"
    in_dims = struct.unpack_from("<4H", data, 20)
    out_dims = struct.unpack_from("<4H", data, 28)
    layers = []
    off = 64
    for _ in range(layer_cnt):
        (ltype, is_out, size, in_oft, out_oft) = struct.unpack_from("<HHIII", data, off)
        ld_in = struct.unpack_from("<4H", data, off + 16)
        ld_out = struct.unpack_from("<4H", data, off + 24)
        in_s, in_zp = struct.unpack_from("<fi", data, off + 32)
        out_s, out_zp = struct.unpack_from("<fi", data, off + 40)
        body = data[off + 48:off + size]
        l = dict(type=ltype, is_out=is_out, size=size, in_oft=in_oft, out_oft=out_oft,
                 in_dims=ld_in, out_dims=ld_out, in_s=in_s, in_zp=in_zp,
                 out_s=out_s, out_zp=out_zp, off=off)
        if ltype == TML_FC:
            ws_oft, w_oft, b_oft, act = struct.unpack_from("<IIII", body, 0)
            mo = ld_out[3]
            mi = ld_in[3]
            ws = struct.unpack_from("<f", data, off + ws_oft)[0]
            w = np.frombuffer(data, dtype=np.int8, count=mo * mi, offset=off + w_oft)
            w = w.reshape(mo, mi).astype(np.int64)
            b = np.frombuffer(data, dtype=np.int32, count=mo, offset=off + b_oft).astype(np.int64)
            l.update(ws=ws, w=w, b=b, act=act, mi=mi, mo=mo)
        layers.append(l)
        off += size
    return dict(mdl_type=mdl_type, out_deq=out_deq, layer_cnt=layer_cnt,
                buf_size=buf_size, in_dims=in_dims, out_dims=out_dims, layers=layers)


def load_features(path):
    X, y = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            X.append([float(v) for v in row[:42]])
            y.append(LABELS.index(row[42].strip().upper()))
    return np.array(X, dtype=np.float64), np.array(y, dtype=np.int64)


def c_trunc(v):
    """C float->int cast: truncate toward zero."""
    return np.trunc(v)


def run_one(model, feat):
    layers = model["layers"]
    l0 = layers[0]
    q = c_trunc(feat / l0["in_s"] + l0["in_zp"])
    x = np.clip(q, -128, 127).astype(np.int64)
    for l in layers:
        if l["type"] == TML_RESHAPE:
            continue
        assert l["type"] == TML_FC, "simulator only handles FC/RESHAPE, got %d" % l["type"]
        acc = l["w"] @ x + l["b"]
        sumf = acc.astype(np.float64) * l["in_s"] * l["ws"]
        if l["act"] == 1:  # ReLU on the real value
            sumf = np.maximum(sumf, 0.0)
        out = c_trunc(sumf / l["out_s"] + l["out_zp"])
        x = np.clip(out, -128, 127).astype(np.int64)
    return x  # 5 int8 logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmdl", default="convert/asl_int8.tmdl")
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--ref", default="results/dataset_f_raw_predictions.csv")
    ap.add_argument("--out", default="results/verify_int.json")
    args = ap.parse_args()

    raw = Path(args.tmdl).read_bytes()
    model = parse_tmdl(raw)
    X, y = load_features(Path(args.data) / "test.csv")

    ref = {}
    if Path(args.ref).exists():
        with open(args.ref, newline="") as f:
            for row in csv.DictReader(f):
                ref[int(row["sample_idx"])] = int(row["float_pred"])

    preds = np.array([int(np.argmax(run_one(model, feat))) for feat in X])
    acc = float((preds == y).mean())
    summary = {
        "tmdl": str(args.tmdl),
        "model_bytes": len(raw),
        "layer_cnt": model["layer_cnt"],
        "buf_size": model["buf_size"],
        "in_dims": list(model["in_dims"]),
        "out_dims": list(model["out_dims"]),
        "test_samples": int(len(y)),
        "int8_test_accuracy": acc,
    }
    if ref:
        n = min(len(preds), len(ref))
        agree = float(np.mean([preds[i] == ref[i] for i in range(n)]))
        summary["float_prediction_agreement"] = agree
        summary["agreement_samples"] = int(n)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
