"""Singh (2024) model reproduction on MNIST HOG/PCA features.

16-16-12-12-10, one shared bias per layer (4 scalars), ELU hidden, sigmoid output.
Training settings follow the paper: Adam, batch 8, LR x0.6 after 5 epochs
without val-loss improvement (floor 1e-6), early stop after 15 epochs without
val-accuracy improvement (best weights restored), max 150 epochs.

Loss: binary cross-entropy summed over the 10 sigmoid outputs (one-hot targets).
This is the stable form of categorical CE for sigmoid outputs; recorded as an
assumption.

    python train_mnist.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = REPO / "dataset" / "mnist_hog_pca16.npz"
OUT = HERE / "firmware" / "common_mnist"

N_IN, N_H1, N_H2, N_H3, N_OUT = 16, 16, 12, 12, 10
HIDDEN = (N_H1, N_H2, N_H3)
SEEDS = (1, 2, 3, 4, 5)
ALPHA = 1.0


def elu(z):
    return np.where(z > 0, z, ALPHA * (np.exp(np.minimum(z, 0)) - 1))


def elu_grad(z):
    return np.where(z > 0, 1.0, ALPHA * np.exp(np.minimum(z, 0)))


def sigmoid(z):
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def forward(params, X):
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    z1 = X @ W1 + b1
    a1 = elu(z1)
    z2 = a1 @ W2 + b2
    a2 = elu(z2)
    z3 = a2 @ W3 + b3
    a3 = elu(z3)
    z4 = a3 @ W4 + b4
    p = sigmoid(z4)
    return p, (X, z1, a1, z2, a2, z3, a3, z4)


def loss_and_acc(params, X, y_onehot, y):
    p, _ = forward(params, X)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    loss = -np.mean(np.sum(y_onehot * np.log(p) + (1 - y_onehot) * np.log(1 - p), axis=1))
    acc = float((p.argmax(axis=1) == y).mean())
    return float(loss), acc


def init_params(rng):
    def glorot(nin, nout):
        lim = np.sqrt(6.0 / (nin + nout))
        return rng.uniform(-lim, lim, (nin, nout)).astype(np.float32)
    return [
        glorot(N_IN, N_H1), np.zeros(1, np.float32),
        glorot(N_H1, N_H2), np.zeros(1, np.float32),
        glorot(N_H2, N_H3), np.zeros(1, np.float32),
        glorot(N_H3, N_OUT), np.zeros(1, np.float32),
    ]


def train_one(Xtr, ytr, Xva, yva, seed, max_epochs=150, batch=8, lr0=1e-3):
    rng = np.random.default_rng(seed)
    params = init_params(rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Ytr = np.eye(N_OUT, dtype=np.float32)[ytr]
    Yva = np.eye(N_OUT, dtype=np.float32)[yva]

    lr = lr0
    best_loss = 1e9
    best_acc = 0.0
    best_params = [p.copy() for p in params]
    no_loss, no_acc = 0, 0
    t = 0
    history = []

    for epoch in range(max_epochs):
        order = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), batch):
            idx = order[start:start + batch]
            Xb, Yb = Xtr[idx], Ytr[idx]
            p, (x0, z1, a1, z2, a2, z3, a3, z4) = forward(params, Xb)

            dz4 = (p - Yb) / len(idx)
            gW4 = a3.T @ dz4
            gb4 = np.array([dz4.sum()], np.float32)
            da3 = dz4 @ params[6].T
            dz3 = da3 * elu_grad(z3)
            gW3 = a2.T @ dz3
            gb3 = np.array([dz3.sum()], np.float32)
            da2 = dz3 @ params[4].T
            dz2 = da2 * elu_grad(z2)
            gW2 = a1.T @ dz2
            gb2 = np.array([dz2.sum()], np.float32)
            da1 = dz2 @ params[2].T
            dz1 = da1 * elu_grad(z1)
            gW1 = Xb.T @ dz1
            gb1 = np.array([dz1.sum()], np.float32)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4]

            t += 1
            for i, (p_, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                mh = m[i] / (1 - 0.9 ** t)
                vh = v[i] / (1 - 0.999 ** t)
                p_ -= lr * mh / (np.sqrt(vh) + 1e-8)

        vl, va = loss_and_acc(params, Xva, Yva, yva)
        history.append({"epoch": epoch, "val_loss": vl, "val_acc": va, "lr": lr})

        if va > best_acc:
            best_acc = va
            best_params = [p.copy() for p in params]
            no_acc = 0
        else:
            no_acc += 1
        if vl < best_loss - 1e-6:
            best_loss = vl
            no_loss = 0
        else:
            no_loss += 1
            if no_loss >= 5:
                lr = max(lr * 0.6, 1e-6)
                no_loss = 0
        if no_acc >= 15:
            break

    return best_params, best_acc, history, epoch + 1


def quantise(params, bits):
    qmax = (1 << (bits - 1)) - 1
    out = []
    for i, p in enumerate(params):
        s = float(np.abs(p).max()) / qmax
        if s == 0.0:
            s = 1.0
        q = np.rint(p / s).astype(np.int16 if bits == 16 else np.int8)
        out.append((q, s))
    return out


def dequantise(qp):
    return [q.astype(np.float32) * s for q, s in qp]


def evaluate(params, X, y):
    p, _ = forward(params, X)
    return float((p.argmax(axis=1) == y).mean())


def c_array(vals, ctype, fmt="{:.9g}f"):
    return ",".join(fmt.format(float(v)) for v in np.ravel(vals))


def export_headers(params, cfg):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_config.h").write_text(
        "#pragma once\n"
        f"#define NN_IN {N_IN}\n#define NN_OUT {N_OUT}\n"
        f"#define NLAYERS 4\n#define MAX_WIDTH {max(N_IN, N_OUT, *HIDDEN)}\n"
        f"#define MAX_LAYER_WEIGHTS {max(N_IN * N_H1, N_H1 * N_H2, N_H2 * N_H3, N_H3 * N_OUT)}\n"
        f"#define MODEL_NAME \"{cfg['name']}\"\n", encoding="utf-8")

    def write(name, wtype, qp):
        lines = ["#pragma once", '#include "layer_engine.h"', ""]
        if wtype == "float":
            arrays = []
            for i in range(4):
                w, b = qp[0 + 2 * i], qp[1 + 2 * i]
                arrays.append(f"static const float WGT{i}[] PROGMEM = {{{c_array(w.T, 'float')}}};")
                arrays.append(f"static const float BIAS{i}[] PROGMEM = {{{c_array(b, 'float')}}};")
                arrays.append(f"#define S{i} NULL")
                arrays.append(f"#define BS{i} NULL")
        else:
            ct = "int16_t" if wtype == "int16" else "int8_t"
            arrays = []
            for i in range(4):
                qw, sw = qp[0 + 2 * i]
                qb, sb = qp[1 + 2 * i]
                nout = qw.shape[1]
                arrays.append(f"static const {ct} WGT{i}[] PROGMEM = {{{','.join(str(int(x)) for x in np.ravel(qw.T))}}};")
                arrays.append(f"static const float S{i}[] PROGMEM = {{{','.join(f'{sw:.9g}f' for _ in range(nout))}}};")
                arrays.append(f"static const {ct} BIAS{i}[] PROGMEM = {{{','.join(str(int(x)) for x in np.ravel(qb))}}};")
                arrays.append(f"static const float BS{i}[] PROGMEM = {{{','.join(f'{sb:.9g}f' for _ in range(nout))}}};")
        lines += arrays + [""]
        acts = ["ACT_ELU", "ACT_ELU", "ACT_ELU", "ACT_SIGMOID"]
        ins = [N_IN, N_H1, N_H2, N_H3]
        outs = [N_H1, N_H2, N_H3, N_OUT]
        lines.append("const LayerDesc LAYERS[NLAYERS] = {")
        for i in range(4):
            lines.append(f"  {{{ins[i]}, {outs[i]}, {acts[i]}, WGT{i}, BIAS{i}, S{i}, BS{i}, 1}},")
        lines.append("};")
        (OUT / name).write_text("\n".join(lines), encoding="utf-8")

    write("model_fp32.h", "float", params)
    write("model_int16.h", "int16", quantise(params, 16))
    write("model_int8.h", "int8", quantise(params, 8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-epochs", type=int, default=150)
    args = ap.parse_args()

    d = np.load(CACHE)
    X, y = d["train"], d["train_y"]
    Xte, yte = d["test"], d["test_y"]
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(X))
    nval = len(X) // 5
    va_idx, tr_idx = perm[:nval], perm[nval:]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]

    results = []
    trained = []
    for seed in SEEDS:
        params, best_acc, hist, epochs = train_one(Xtr, ytr, Xva, yva, seed,
                                                   max_epochs=args.max_epochs)
        test_acc = evaluate(params, Xte, yte)
        q16 = dequantise(quantise(params, 16))
        q8 = dequantise(quantise(params, 8))
        r = {"seed": seed, "val_acc": best_acc, "test_acc": test_acc,
             "test_acc_int16": evaluate(q16, Xte, yte),
             "test_acc_int8": evaluate(q8, Xte, yte),
             "epochs": epochs}
        results.append(r)
        trained.append((params, test_acc, seed))
        print(f"seed {seed}: val {best_acc:.4f} test {test_acc:.4f} "
              f"int16 {r['test_acc_int16']:.4f} int8 {r['test_acc_int8']:.4f} "
              f"({epochs} epochs)")

    accs = [r["test_acc"] for r in results]
    median = float(np.median(accs))
    primary = min(results, key=lambda r: abs(r["test_acc"] - median))
    primary_params = next(p for p, a, s in trained if s == primary["seed"])
    out = {"model": "16-16-12-12-10 shared-bias ELU/sigmoid",
           "split": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(yte)),
                     "split_seed": 12345, "train_seeds": list(SEEDS)},
           "seeds": results,
           "mean_test_acc": float(np.mean(accs)),
           "median_test_acc": median,
           "primary_seed": primary["seed"],
           "paper": {"val_acc": 0.9682, "train_acc": 0.9719, "test_acc": 0.9722,
                     "test_loss": 0.0899, "int16": 0.9721, "int8": 0.9723}}
    (HERE / "results").mkdir(parents=True, exist_ok=True)
    (HERE / "results" / "phase1_mnist.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"mean test {np.mean(accs):.4f} median {median:.4f}; primary seed {primary['seed']}")

    export_headers(primary_params, {"name": "singh_mnist_hog_pca16"})
    print(f"exported headers -> {OUT}")


if __name__ == "__main__":
    main()
