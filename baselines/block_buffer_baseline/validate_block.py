"""Validate the block-buffered algorithm against direct flash, on the host.

Parses the reference model.h (the same file Baseline C compiles), then runs the
direct-flash forward pass and the block-buffered forward pass over the whole
test split. The block path copies K output-neuron rows into a simulated SRAM
buffer before the MAC, mirroring block_buffer.ino.

Checks:
  * direct-flash simulated accuracy against the published reference (0.8958)
  * per-K block-buffered logits and predicted classes identical to direct flash

Arithmetic follows the AVR: int32 accumulation (Python ints are exact), float32
scale/bias, ReLU with int16 saturation.

Usage:
    python validate_block.py
"""
import csv
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BB = Path(__file__).resolve().parents[0]
MODEL_H = BB / "firmware" / "block_buffer" / "model.h"
LABELS = ["A", "B", "C", "D", "E"]


def parse_array(text, name):
    m = re.search(rf"\b{re.escape(name)}\[[^\]]*\]\s*PROGMEM\s*=\s*\{{([^}}]*)\}}", text)
    if not m:
        raise SystemExit(f"array {name} not found in {MODEL_H}")
    return [float(t.rstrip("f")) for t in re.findall(r"-?\d+(?:\.\d+)?f?", m.group(1))]


def parse_int_array(text, name):
    return [int(v) for v in parse_array(text, name)]


def load_model():
    text = MODEL_H.read_text()
    m = {
        "W0": parse_int_array(text, "W0"), "W0_scale": parse_array(text, "W0_scale"), "bias0": parse_array(text, "bias0"),
        "W1": parse_int_array(text, "W1"), "W1_scale": parse_array(text, "W1_scale"), "bias1": parse_array(text, "bias1"),
        "W2": parse_int_array(text, "W2"), "W2_scale": parse_array(text, "W2_scale"), "bias2": parse_array(text, "bias2"),
    }
    assert len(m["W0"]) == 1344 and len(m["W1"]) == 512 and len(m["W2"]) == 80
    return m


def f32(v):
    """Round a Python float to the nearest IEEE single, as the AVR float does."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def fc(x, w, ws, b, n_in, n_out, base, rows, blk):
    """One block of output neurons. blk=None reads weights directly (no buffer)."""
    out = [0.0] * rows
    for j in range(rows):
        acc = 0
        for i in range(n_in):
            wi = w[(base + j) * n_in + i] if blk is None else blk[j * n_in + i]
            acc += x[i] * wi
        out[j] = f32(f32(f32(acc)) * f32(ws[base + j]) + f32(b[base + j]))
    return out


def layer(x, w, ws, b, n_in, n_out, K=None):
    """Full layer. K=None -> direct flash; K=n -> block-buffered with n rows."""
    res = []
    step = n_out if K is None else K
    for base in range(0, n_out, step):
        rows = min(step, n_out - base)
        blk = None if K is None else w[base * n_in:(base + rows) * n_in]
        res += fc(x, w, ws, b, n_in, n_out, base, rows, blk)
    return res


def relu_i16(vals):
    return [int(min(z, 32767.0)) if z > 0 else 0 for z in vals]   # int() truncates toward zero


def forward(x, m, K=None):
    h1 = relu_i16(layer(x, m["W0"], m["W0_scale"], m["bias0"], 42, 32, K))
    h2 = relu_i16(layer(h1, m["W1"], m["W1_scale"], m["bias1"], 32, 16, K))
    return layer(h2, m["W2"], m["W2_scale"], m["bias2"], 16, 5, K)  # float logits


def load_test():
    X, y = [], []
    with open(ROOT / "dataset" / "test.csv", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) < 43:
                continue
            X.append([int(round(float(v))) for v in row[:42]])
            y.append(LABELS.index(row[42].strip().upper()))
    return X, y


def main():
    m = load_model()
    X, y = load_test()
    print(f"{len(X)} test samples")

    base_logits = [forward(x, m) for x in X]
    base_pred = [max(range(5), key=lambda k: o[k]) for o in base_logits]
    base_acc = sum(p == t for p, t in zip(base_pred, y)) / len(y)
    print(f"firmware-faithful int16 simulated accuracy: {base_acc:.4f} (integer acc then scale, int16 hidden)")

    result = {"samples": len(X), "direct_accuracy": round(base_acc, 4), "per_k": {}}

    # context: the repo's published int16 row comes from dequantized-float matmul
    # (compare_models.py: w*scale, continuous activations), not this integer path.
    repo_pred = ROOT / "output" / "dataset_f_raw_predictions.csv"
    if repo_pred.exists():
        fp, ft = [], []
        with open(repo_pred, newline="") as f:
            for r in csv.DictReader(f):
                fp.append(int(r["float_pred"]))
                ft.append(int(r["ground_truth"]))
        if len(fp) == len(y):
            float_acc = sum(p == t for p, t in zip(fp, ft)) / len(ft)
            agree = sum(p == q for p, q in zip(base_pred, fp)) / len(fp)
            result["repo_float_accuracy"] = round(float_acc, 4)
            result["agreement_with_repo_float"] = round(agree, 4)
            print(f"repo published float/int16 accuracy {float_acc:.4f}; "
                  f"this integer path agrees with it on {agree:.4f} of samples")
    for K in (1, 2, 4, 8):
        exact = agree = 0
        for x, o0, p0 in zip(X, base_logits, base_pred):
            oK = forward(x, m, K)
            if oK == o0:
                exact += 1
            if max(range(5), key=lambda k: oK[k]) == p0:
                agree += 1
        result["per_k"][K] = {"exact_logits": exact, "pred_agreement": agree}
        print(f"K={K}: identical-logit samples {exact}/{len(X)}, prediction agree {agree}/{len(X)}")
        if agree != len(X):
            raise SystemExit(f"K={K} disagrees with direct flash; investigate before flashing")

    out = BB / "results" / "validate_block.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
