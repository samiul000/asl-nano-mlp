"""Reference implementation of the Izotov et al. LogNNet inference path.

Line-by-line port of third_party/izotov_LogNNet_Arduino/LogNNet_Arduino.ino,
with float32 arithmetic (AVR double == float).

Phase 1 gate: running the shipped constants on the MNIST test set must be in the
neighbourhood of the ~82% reported for the paper (arXiv:2105.02953). A large gap
means our reading of the algorithm is wrong.

    python reference.py --mnist-test
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HEADER = REPO / "third_party" / "izotov_LogNNet_Arduino" / "LogNNet.h"


def parse_header(path: Path = HEADER):
    src = path.read_text(encoding="utf-8", errors="ignore")

    def scalar(name):
        m = re.search(rf"#define\s+{name}\s+([0-9.eE+-]+)", src)
        return float(m.group(1))

    def ints(name):
        m = re.search(rf"int\s+{name}\s*\[[^\]]*\]\s*=\s*\{{(.*?)\}};", src, re.S)
        return [int(x) for x in re.findall(r"-?\d+", m.group(1))]

    S = int(scalar("S")); P = int(scalar("P")); M = int(scalar("M"))
    w2 = re.search(r"int\s+W2\s*\[[^\]]*\]\s*\[[^\]]*\]\s*=\s*\{(.*?)\};", src, re.S)
    rows = re.findall(r"\{([^{}]*)\}", w2.group(1))
    W2 = np.array([[int(x) for x in re.findall(r"-?\d+", row)] for row in rows], dtype=np.int32)
    return {
        "S": S, "P": P, "M": M,
        "A": scalar("A"), "B": scalar("B"), "r": scalar("r"),
        "minH": np.array(ints("minH"), dtype=np.int32),
        "maxH": np.array(ints("maxH"), dtype=np.int32),
        "meanH": np.array(ints("meanH"), dtype=np.int32),
        "W2": W2,
    }


def reservoir(Y: np.ndarray, P: int, A: float, B: float, r: float,
              sine_table: np.ndarray | None = None,
              double_math: bool = False) -> np.ndarray:
    """Y: (n, S+1) float32 with Y[:,0]=255. Returns Sh (n, P+1), Sh[:,0]=1.

    double_math reproduces avr-libc, where `sin` and the recurrence run in
    64-bit double before being stored to `float`. The default computes them in
    float32. The two differ only in last bits per step, but the map
    w <- 1 - r*w*w is chaotic at these A/B/r, so the difference grows with P.
    """
    n, S1 = Y.shape
    S = S1 - 1
    Sh = np.zeros((n, P + 1), dtype=np.float32)
    Sh[:, 0] = 1.0
    # w(i, j) is independent of the sample
    for i in range(S1):
        if sine_table is not None:
            w = np.float32(sine_table[i])
        elif double_math:
            w = np.float32(A * np.sin(float(i) / float(S) * np.pi / float(B)))
        else:
            w = np.float32(A * np.sin(i / np.float32(S) * np.float32(np.pi) / np.float32(B)))
        col = Y[:, i] / np.float32(255.0)
        Sh[:, 1] += col * w
        for j in range(2, P + 1):
            if double_math:
                w = np.float32(1.0 - float(r) * float(w) * float(w))
            else:
                w = np.float32(1.0) - np.float32(r) * w * w
            Sh[:, j] += col * w
    return Sh


def normalise(Sh: np.ndarray, minH, maxH, meanH) -> np.ndarray:
    out = Sh.copy()
    out[:, 0] = 1.0
    for j in range(1, Sh.shape[1]):
        lo = np.float32(minH[j - 1] / 100.0)
        hi = np.float32(maxH[j - 1] / 100.0)
        mean = np.float32(meanH[j - 1] / 10000.0)
        out[:, j] = ((out[:, j] - lo) / (hi - lo)) - np.float32(0.5) - mean
    return out


def output_layer(Sh: np.ndarray, W2: np.ndarray, M: int) -> np.ndarray:
    # Sout[j] = sigmoid(sum_i Sh[i] * W2[i][j] / 100)
    logits = (Sh.astype(np.float32) @ W2.astype(np.float32)) / np.float32(100.0)
    return 1.0 / (1.0 + np.exp(-logits))


def infer(images: np.ndarray, const: dict) -> np.ndarray:
    S = const["S"]
    Y = np.empty((images.shape[0], S + 1), dtype=np.float32)
    Y[:, 0] = 255.0
    Y[:, 1:] = images.astype(np.float32)
    Sh = reservoir(Y, const["P"], const["A"], const["B"], const["r"])
    Sh = normalise(Sh, const["minH"], const["maxH"], const["meanH"])
    return output_layer(Sh, const["W2"], const["M"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist-test", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results" / "phase1_reference.json"))
    args = ap.parse_args()

    const = parse_header()
    print(f"shipped S={const['S']} P={const['P']} M={const['M']}")

    if args.mnist_test:
        from common.mnist import load_mnist
        images, labels = load_mnist()
        if args.limit:
            images, labels = images[:args.limit], labels[:args.limit]
        probs = infer(images, const)
        pred = probs.argmax(axis=1)
        acc = float((pred == labels).mean())
        res = {
            "dataset": "mnist_test",
            "n": int(len(labels)),
            "accuracy": acc,
            "paper_reported_accuracy": 0.82,
            "note": "paper abstract reports ~82% for the LogNNet MNIST result; "
                    "the exact P for that figure is in the paper's table, not the abstract",
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"reference accuracy {acc:.4f} on {len(labels)} images -> {out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(REPO / "experiments"))
    main()
