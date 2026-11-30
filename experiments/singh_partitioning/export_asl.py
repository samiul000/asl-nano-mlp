"""Export the deployed 42-32-16-5 int16 ASL model for the Singh partition runner.

Source: firmware/sign_language_nano/model.h (per-neuron int16 scales, float
biases, ReLU, 42-32-16-5). This script never retrains; it dequantises the
shipped weights and re-quantises them under Singh's per-layer scheme.

Outputs (firmware/common_asl):
  model_config.h
  model_fp32.h
  model_int16.h            per-neuron scales, the deployed quantisation
  model_int8.h             per-neuron scales
  model_int16_perlayer.h   one symmetric scale per layer (Singh's assumption)
  model_int8_perlayer.h    one symmetric scale per layer
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "firmware" / "sign_language_nano" / "model.h"
OUT = HERE / "firmware" / "common_asl"

LAYERS = [(42, 32, "ACT_RELU"), (32, 16, "ACT_RELU"), (16, 5, "ACT_LINEAR")]


def parse_array(text, name):
    m = re.search(rf"{name}\[[^\]]*\]\s+PROGMEM\s*=\s*\{{(.*?)\}};", text, re.S)
    if not m:
        raise SystemExit(f"array {name} not found in {SRC}")
    vals = [v.strip() for v in m.group(1).replace("\n", "").split(",") if v.strip()]
    return np.array([float(v.rstrip("fF")) for v in vals])


def cfloat(v):
    s = f"{v:.9g}"
    if not any(ch in s for ch in ".eE"):
        s += ".0"
    return s + "f"


def c_float_array(name, arr):
    flat = np.ravel(arr)
    body = ",".join(cfloat(v) for v in flat)
    return f"static const float {name}[] PROGMEM = {{{body}}};"


def c_int_array(name, arr, ctype):
    body = ",".join(str(int(v)) for v in np.ravel(arr))
    return f"static const {ctype} {name}[] PROGMEM = {{{body}}};"


def scale_array(name, scales):
    return f"static const float {name}[] PROGMEM = {{{','.join(cfloat(v) for v in np.ravel(scales))}}};"


def write_model(fname, weights, biases, wscales, model_name):
    """weights[i] is (nout,nin) either float or int; wscales[i] is per-output or None."""
    lines = ["#pragma once", '#include "layer_engine.h"', f'#define {model_name.upper()}_MODEL 1', ""]
    for i, (w, b) in enumerate(zip(weights, biases)):
        if w.dtype.kind == "f":
            lines.append(c_float_array(f"WGT{i}", w))
            lines.append("#define S%d NULL" % i)
        else:
            ct = "int16_t" if w.dtype == np.int16 else "int8_t"
            lines.append(c_int_array(f"WGT{i}", w, ct))
            lines.append(scale_array(f"S{i}", wscales[i]))
        lines.append(c_float_array(f"BIAS{i}", b))
        lines.append("#define BS%d NULL" % i)
        lines.append("")
    lines.append("const LayerDesc LAYERS[NLAYERS] = {")
    for i, (nin, nout, act) in enumerate(LAYERS):
        lines.append(f"  {{{nin}, {nout}, {act}, WGT{i}, BIAS{i}, S{i}, BS{i}}},")
    lines.append("};")
    (OUT / fname).write_text("\n".join(lines), encoding="utf-8")


def quantise_per_neuron(W, bits):
    qmax = (1 << (bits - 1)) - 1
    scales = np.abs(W).max(axis=1) / qmax
    scales[scales == 0] = 1.0
    q = np.rint(W / scales[:, None]).astype(np.int16 if bits == 16 else np.int8)
    return q, scales


def quantise_per_layer(W, bits):
    qmax = (1 << (bits - 1)) - 1
    s = float(np.abs(W).max()) / qmax or 1.0
    q = np.rint(W / s).astype(np.int16 if bits == 16 else np.int8)
    return q, np.full(W.shape[0], s, dtype=np.float32)


def main():
    text = SRC.read_text(encoding="utf-8")
    Wf, Bf, Wq16, S16 = [], [], [], []
    for i in range(3):
        q = parse_array(text, f"W{i}").astype(np.int16)
        sc = parse_array(text, f"W{i}_scale").astype(np.float32)
        bias = parse_array(text, f"bias{i}")[:LAYERS[i][1]].astype(np.float32)
        nin, nout = LAYERS[i][0], LAYERS[i][1]
        q = q.reshape(nout, nin)
        Wf.append(q.astype(np.float32) * sc[:, None])
        Bf.append(bias)
        Wq16.append(q)
        S16.append(sc)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_config.h").write_text(
        "#pragma once\n"
        "#define NN_IN 42\n#define NN_OUT 5\n#define NLAYERS 3\n"
        "#define MAX_WIDTH 42\n#define MAX_LAYER_WEIGHTS 1344\n"
        '#define MODEL_NAME "asl_42_32_16_5"\n', encoding="utf-8")

    write_model("model_fp32.h", Wf, Bf, [None] * 3, "asl")
    write_model("model_int16.h", Wq16, Bf, S16, "asl")
    q8, s8 = zip(*(quantise_per_neuron(w, 8) for w in Wf))
    write_model("model_int8.h", list(q8), Bf, list(s8), "asl")

    q16l, s16l = zip(*(quantise_per_layer(w, 16) for w in Wf))
    write_model("model_int16_perlayer.h", list(q16l), Bf, list(s16l), "asl")
    q8l, s8l = zip(*(quantise_per_layer(w, 8) for w in Wf))
    write_model("model_int8_perlayer.h", list(q8l), Bf, list(s8l), "asl")

    # host-side accuracy of each quantisation, using the same test split
    import csv, sys
    sys.path.insert(0, str(REPO / "experiments"))
    from common.bench import LABELS, load_asl_split
    X, y = load_asl_split(REPO / "dataset" / "test.csv")
    # train.py feeds the raw 0..1000 integer features; no /1000 scaling.
    X = np.array(X, dtype=np.float32)

    def run(Ws):
        h = X
        for i, (w, b) in enumerate(zip(Ws, Bf)):
            h = h @ w.T + b
            if i < 2:
                h = np.maximum(h, 0)
        return h.argmax(1)

    ref = run(Wf)
    rows = [("fp32", ref)]
    for name, Ws in (("int16_perneuron", [q.astype(np.float32) * s[:, None] for q, s in zip(Wq16, S16)]),
                     ("int16_perlayer", [q.astype(np.float32) * s[:, None] for q, s in zip(q16l, s16l)]),
                     ("int8_perneuron", [q.astype(np.float32) * s[:, None] for q, s in zip(q8, s8)]),
                     ("int8_perlayer", [q.astype(np.float32) * s[:, None] for q, s in zip(q8l, s8l)])):
        p = run(Ws)
        rows.append((name, p))
    print(f"test samples {len(y)}")
    metrics = {}
    for name, p in rows:
        acc = float((p == y).mean())
        agree = float((p == ref).mean())
        metrics[name] = {"test_accuracy": acc, "agreement_vs_fp32": agree}
        print(f"{name:16s} acc {acc:.4f}  agreement vs fp32 {agree:.4f}")
    (HERE / "results" / "asl_quantisation.json").write_text(
        json.dumps({"n_test": int(len(y)), "variants": metrics}, indent=2), encoding="utf-8")
    (HERE / "results" / "asl_quantisation.md").write_text(
        "\n".join(["# ASL quantisation check (host, test split)", ""] +
                  [f"- {n}: accuracy {float((p == y).mean()):.4f}, "
                   f"agreement with fp32 {float((p == ref).mean()):.4f}" for n, p in rows]) + "\n",
        encoding="utf-8")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
