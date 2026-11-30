"""Build the Singh MNIST partition matrix: 3 precisions x 2 stages x 3 batches."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMON = REPO / "experiments" / "common"
ENGINE = HERE / "firmware" / "common"
MODEL = HERE / "firmware" / "common_mnist"
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)

PREC = {0: "fp32", 1: "int16", 2: "int8"}
STAGE = {0: "flash", 1: "ram"}
BATCHES = (1, 2, 3)


def specs():
    for p, pname in PREC.items():
        for s, sname in STAGE.items():
            for b in BATCHES:
                yield {"id": f"{pname}_{sname}_b{b}", "precision": p, "stage": s, "batch": b}


def build_one(spec, build_root: Path, log_root: Path):
    extra = (f"-I{COMMON} -I{ENGINE} -I{MODEL} "
             f"-DPRECISION={spec['precision']} -DSTAGE_RAM={spec['stage']} -DBATCH={spec['batch']}")
    out = build_root / spec["id"]
    cmd = [str(CLI), "compile", "--fqbn", "arduino:avr:nano:cpu=atmega328old",
           "--build-property", f"compiler.cpp.extra_flags={extra}",
           "--build-path", str(out), str(HERE / "firmware" / "singh_mnist")]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"{spec['id']}.txt").write_text(pr.stdout + pr.stderr, encoding="utf-8")
    m = SIZES.search(pr.stdout)
    return {**spec, "ok": pr.returncode == 0,
            "flash_b": int(m.group(1)) if m else None,
            "static_sram_b": int(m.group(2)) if m else None,
            "build_dir": str(out),
            "error": None if pr.returncode == 0 else (pr.stderr.strip().splitlines()[-1] if pr.stderr.strip() else "build failed")}


def build_unsplit():
    """Compile the unsplit FP32-RAM model; overflow is the recorded result."""
    spec = {"id": "unsplit_fp32_ram", "precision": 0, "stage": 1, "batch": 1}
    out = HERE / "results" / "build_mnist" / spec["id"]
    pr = subprocess.run([str(CLI), "compile", "--fqbn", "arduino:avr:nano:cpu=atmega328old",
                         "--build-path", str(out), str(HERE / "firmware" / "unsplit")],
                        capture_output=True, text=True)
    (HERE / "results" / "build_logs_mnist").mkdir(parents=True, exist_ok=True)
    (HERE / "results" / "build_logs_mnist" / f"{spec['id']}.txt").write_text(
        pr.stdout + pr.stderr, encoding="utf-8")
    m = SIZES.search(pr.stdout)
    overflow = "exceeds available space" in (pr.stdout + pr.stderr)
    row = {**spec, "ok": pr.returncode == 0,
           "flash_b": int(m.group(1)) if m else None,
           "static_sram_b": int(m.group(2)) if m else None,
           "fits_sram": False,
           "build_dir": str(out),
           "error": ("SRAM overflow: 716 FP32 parameters = 2,864 B > 2,048 B"
                     if overflow else
                     (pr.stderr.strip().splitlines()[-1] if pr.stderr.strip() else "build failed"))}
    print(f"{spec['id']:16s} {'ok' if row['ok'] else 'FAILED':6s} "
          f"flash={row['flash_b']} sram={row['static_sram_b']}  {row['error']}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    rows = []
    for spec in specs():
        if args.only and spec["id"] not in args.only:
            continue
        r = build_one(spec, HERE / "results" / "build_mnist", HERE / "results" / "build_logs_mnist")
        rows.append(r)
        print(f"{r['id']:14s} {'ok' if r['ok'] else 'FAILED':6s} flash={r['flash_b']} sram={r['static_sram_b']}"
              + ("" if r["ok"] else f"  {r['error']}"))
    if not args.only:
        rows.append(build_unsplit())
        (HERE / "results" / "builds_mnist.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"{sum(r['ok'] for r in rows)}/{len(rows)} built")
    # A variant that fails to fit or compile is a recorded result, not a reason to
    # abort the run. Only an all-fail matrix means the toolchain is broken.
    if rows and not any(r["ok"] for r in rows):
        sys.exit("every variant failed to build")


if __name__ == "__main__":
    main()
