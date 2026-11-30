"""Phase 1 step 4: diff the firmware's Sh[] against the Python reference.

Builds and flashes the instrumented copy of the upstream sketch, sends a few
MNIST test images, and compares the hidden-layer and normalised vectors with
reference.py. No result is written unless the board answered.

    python debug_compare.py --port COM5 --n 5
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.bench import find_arduino_port, open_serial
from common.mnist import load_mnist
from reference import normalise, output_layer, parse_header, reservoir

CLI = Path.home() / "bin" / "arduino-cli.exe"
FQBN = "arduino:avr:nano:cpu=atmega328old"
SKETCH = HERE / "phase1_debug" / "LogNNet_Arduino_Debug"
BUILD = HERE / "results" / "build_phase1_debug"


def read_vectors(ser, deadline=10.0):
    """Collect the H, N and D lines for one image."""
    h = n = None
    d = None
    end = time.time() + deadline
    while time.time() < end and (h is None or n is None or d is None):
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("H:"):
            try:
                h = np.array([float(v) for v in line[2:].split(",")])
            except ValueError:
                h = None
        elif line.startswith("N:"):
            try:
                n = np.array([float(v) for v in line[2:].split(",")])
            except ValueError:
                n = None
        elif line.startswith("D:"):
            digits = re.sub(r"\D", "", line[2:])
            if digits:
                d = int(digits)
    return h, n, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--tolerance", type=float, default=1e-2)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    port = args.port or find_arduino_port()
    if not port:
        sys.exit("no serial port - attach the Nano")

    sizes = {"flash_b": None, "static_sram_b": None}
    if not args.skip_build:
        pr = subprocess.run([str(CLI), "compile", "--fqbn", FQBN,
                             "--build-path", str(BUILD), str(SKETCH)],
                            capture_output=True, text=True)
        (HERE / "results" / "build_logs").mkdir(parents=True, exist_ok=True)
        (HERE / "results" / "build_logs" / "phase1_debug.txt").write_text(
            pr.stdout + pr.stderr, encoding="utf-8")
        if pr.returncode != 0:
            sys.exit("debug sketch failed to build")
        m = re.search(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes",
                      pr.stdout, re.S)
        if m:
            sizes = {"flash_b": int(m.group(1)), "static_sram_b": int(m.group(2))}
        up = subprocess.run([str(CLI), "upload", "-p", port, "--fqbn", FQBN,
                             "--input-dir", str(BUILD)], capture_output=True, text=True)
        if up.returncode != 0:
            sys.exit("debug sketch failed to upload: " +
                     (up.stderr.strip() or up.stdout.strip()))

    ser, port = open_serial(port)
    const = parse_header()
    images, labels = load_mnist()
    images, labels = images[:args.n], labels[:args.n]

    # Reference on the same images. The reservoir seed w(i) = A*sin(i/S*pi/B) is
    # fed to the logistic map w <- 1 - r*w*w, which is chaotic at the shipped r.
    # A one-ULP change in the seed therefore grows ~2^P by the end of the chain,
    # so an exact element-wise match against any one float32 sine is impossible.
    # We instead measure the algorithm's own sensitivity floor and require the
    # board to stay inside it.
    Y = np.empty((len(images), const["S"] + 1), dtype=np.float32)
    Y[:, 0] = 255.0
    Y[:, 1:] = images.astype(np.float32)
    args_ref = (const["P"], const["A"], const["B"], const["r"])
    sine = np.array([np.float32(const["A"] * np.sin(
        i / np.float32(const["S"]) * np.float32(np.pi) / np.float32(const["B"])))
        for i in range(const["S"] + 1)], dtype=np.float32)
    sh_ref = reservoir(Y, *args_ref, sine_table=sine)          # float32 arithmetic
    sh_ulp = reservoir(Y, *args_ref, sine_table=np.nextafter(  # seed +1 ULP
        sine, np.float32(np.inf)))                             # -> sensitivity floor
    sh_ref64 = reservoir(Y, *args_ref, double_math=True)       # avr-libc double path
    shn_ref = normalise(sh_ref, const["minH"], const["maxH"], const["meanH"])
    ref_digit = output_layer(shn_ref, const["W2"], const["M"]).argmax(axis=1)
    floor = float(max(np.abs(sh_ref - sh_ulp).max(),
                      np.abs(sh_ref - sh_ref64).max()))

    per_image = []
    for k in range(len(images)):
        t0 = time.time()
        ser.reset_input_buffer()
        ser.write(b"\xAA\x55" + bytes(images[k].tolist()))
        ser.flush()
        h, n, d = read_vectors(ser, deadline=30.0)
        if h is None or n is None or d is None:
            sys.exit(f"no complete reply for image {k}: H={h is not None} "
                     f"N={n is not None} D={d is not None}")
        dh = float(np.abs(h - sh_ref[k, 1:]).max())
        dn = float(np.abs(n - shn_ref[k, 1:]).max())
        per_image.append({"idx": k, "label": int(labels[k]),
                          "max_abs_hidden": dh, "max_abs_normalised": dn,
                          "device_digit": int(d), "reference_digit": int(ref_digit[k]),
                          "digit_match": int(d) == int(ref_digit[k]),
                          "hidden": [float(v) for v in h],
                          "normalised": [float(v) for v in n],
                          "seconds": round(time.time() - t0, 3)})
        print(f"image {k}: max|dH|={dh:.3e} (floor {floor:.3e}) "
              f"max|dN|={dn:.3e} digit {d} vs {int(ref_digit[k])}")
    ser.close()

    res = {
        "n": len(images),
        "P": const["P"],
        "build_flash_b": sizes["flash_b"],
        "build_static_sram_b": sizes["static_sram_b"],
        "normalised_tolerance": args.tolerance,
        "hidden_sensitivity_floor": floor,
        "normalised_within_tolerance": all(r["max_abs_normalised"] <= args.tolerance for r in per_image),
        "hidden_within_floor": all(r["max_abs_hidden"] <= floor for r in per_image),
        "digit_agreement": float(np.mean([r["digit_match"] for r in per_image])),
        "max_abs_hidden": max(r["max_abs_hidden"] for r in per_image),
        "max_abs_normalised": max(r["max_abs_normalised"] for r in per_image),
        "per_image": per_image,
        "note": "The reservoir seed is fed to a chaotic logistic map, so a "
                "last-bit (ULP) difference in sin() is amplified ~2^P in the raw "
                "H vector. A per-element hidden tolerance below that floor cannot "
                "be met by any independent float32 implementation; the seed+1ULP "
                "and float32-vs-double runs bound the floor. The board must stay "
                "inside the floor, match every digit, and match the normalised "
                "vector (what the output layer consumes) to tolerance.",
    }
    out = HERE / "results" / "phase1_debug.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"max|dH|={res['max_abs_hidden']:.3e} (floor {floor:.3e}) "
          f"max|dN|={res['max_abs_normalised']:.3e} "
          f"digits {res['digit_agreement']:.2f} -> {out}")
    if not (res["hidden_within_floor"] and res["normalised_within_tolerance"]
            and res["digit_agreement"] == 1.0):
        sys.exit("debug comparison exceeds the reservoir sensitivity floor")


if __name__ == "__main__":
    main()
