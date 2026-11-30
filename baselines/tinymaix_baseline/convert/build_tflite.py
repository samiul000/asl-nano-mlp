"""Official path, step 1: rebuild the ASL MLP in Keras and convert to INT8 TFLite.

Uses the existing checkpoint weights (convert/weights.npz). The representative
dataset for post-training quantization is drawn ONLY from dataset/train.csv.

Run:
    python convert/build_tflite.py --weights convert/weights.npz --data dataset \
        --out convert/asl_tflite.tflite
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf


def load_features(path):
    X = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            X.append([float(v) for v in row[:42]])
    return np.array(X, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="convert/weights.npz")
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="convert/asl_tflite.tflite")
    args = ap.parse_args()

    npz = np.load(args.weights)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(42,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(5),
    ])
    for k, i in enumerate([0, 1, 2]):
        model.layers[i].set_weights([npz[f"w{k}"].T, npz[f"b{k}"]])

    Xcal = load_features(Path(args.data) / "train.csv")

    def rep():
        for x in Xcal:
            yield [x.reshape(1, 42)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()

    Path(args.out).write_bytes(tfl)
    print(f"wrote {args.out} ({len(tfl)} bytes)")

    interp = tf.lite.Interpreter(model_content=tfl)
    interp.allocate_tensors()
    for op in interp._get_ops_details():
        print("OP", op["op_name"], "index", op["index"])

    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    print("input ", inp["dtype"], inp["shape"], inp["quantization"])
    print("output", out["dtype"], out["shape"], out["quantization"])

    # host-side int8 evaluation using the interpreter
    y = []
    with open(Path(args.data) / "test.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            y.append("ABCDE".index(row[42].strip().upper()))
    scale, zp = inp["quantization"]
    preds = []
    for x in load_features(Path(args.data) / "test.csv"):
        q = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8).reshape(1, 42)
        interp.set_tensor(inp["index"], q)
        interp.invoke()
        preds.append(int(np.argmax(interp.get_tensor(out["index"])[0])))
    acc = float((np.array(preds) == np.array(y)).mean())
    print("tflite int8 test accuracy:", acc)


if __name__ == "__main__":
    main()
