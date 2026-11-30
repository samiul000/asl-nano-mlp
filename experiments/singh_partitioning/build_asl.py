"""Build the Singh ASL partition matrix and record what does not fit."""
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
MODEL = HERE / "firmware" / "common_asl"
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)

CONFIGS = [
    {"id": "fp32_flash", "precision": 0, "perlayer": 0, "stage": 0},
    {"id": "fp32_ram", "precision": 0, "perlayer": 0, "stage": 1},
    {"id": "int16_pn_flash", "precision": 1, "perlayer": 0, "stage": 0},
    {"id": "int16_pl_flash", "precision": 1, "perlayer": 1, "stage": 0},
    {"id": "int16_pl_ram", "precision": 1, "perlayer": 1, "stage": 1},
    {"id": "int8_pn_flash", "precision": 2, "perlayer": 0, "stage": 0},
    {"id": "int8_pl_flash", "precision": 2, "perlayer": 1, "stage": 0},
    {"id": "int8_pl_ram", "precision": 2, "perlayer": 1, "stage": 1},
]


def build_one(spec, build_root, log_root):
    extra = (f"-I{COMMON} -I{ENGINE} -I{MODEL} -DPRECISION={spec['precision']} "
             f"-DPERLAYER={spec['perlayer']} -DSTAGE_RAM={spec['stage']}")
    out = build_root / spec["id"]
    pr = subprocess.run([str(CLI), "compile", "--fqbn", "arduino:avr:nano:cpu=atmega328old",
                         "--build-property", f"compiler.cpp.extra_flags={extra}",
                         "--build-path", str(out), str(HERE / "firmware" / "singh_asl")],
                        capture_output=True, text=True)
    log_root.mkdir(parents=True, exist_ok=True)
    log = log_root / f"{spec['id']}.txt"
    log.write_text(pr.stdout + pr.stderr, encoding="utf-8")
    m = SIZES.search(pr.stdout)
    sram = int(m.group(2)) if m else None
    fits = sram is not None and sram <= 2048
    overflow = "data section exceeds available space" in (pr.stdout + pr.stderr)
    return {**spec, "ok": pr.returncode == 0 or overflow,
            "flash_b": int(m.group(1)) if m else None,
            "static_sram_b": sram,
            "fits_sram": fits,
            "build_dir": str(out),
            "error": None if pr.returncode == 0 or overflow else
                     (pr.stderr.strip().splitlines()[-1] if pr.stderr.strip() else "build failed")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    rows = []
    for spec in CONFIGS:
        if args.only and spec["id"] not in args.only:
            continue
        r = build_one(spec, HERE / "results" / "build_asl", HERE / "results" / "build_logs_asl")
        rows.append(r)
        note = "" if r["ok"] and r["fits_sram"] else "  <-- does not fit SRAM" if r["ok"] else f"  {r['error']}"
        print(f"{r['id']:16s} {'ok' if r['ok'] else 'FAILED':6s} flash={r['flash_b']} sram={r['static_sram_b']}{note}")
    if not args.only:
        (HERE / "results" / "builds_asl.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        fits = sum(1 for r in rows if r["ok"] and r["fits_sram"])
        print(f"{fits}/{len(rows)} runnable (compiled and <=2048 B static SRAM)")
    # A variant that does not fit is a recorded result, not a reason to abort.
    # Only an all-fail matrix means the toolchain is broken.
    if rows and not any(r["ok"] for r in rows):
        sys.exit("every variant failed to build")


if __name__ == "__main__":
    main()
