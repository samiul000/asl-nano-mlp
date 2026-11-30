"""Measure the Singh RAM-stage frontier by compiling synthetic layer sizes.

Singh's RAM mode loads the active layer as FP32; the conventional staging we
compare against loads it as int16 or int8 with one scale. Each width has its own
SRAM bill, so the sweep is run for STAGE_BITS in {32, 16, 8}.

The frontier is the largest MAXW whose build still reports <= 2048 B of static
SRAM. Whether a fitting build returns the right checksum on the board is a
separate gate (run with --port); compiling is not the same as running.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)
SWEEP = (64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512,
         640, 768, 1024, 1344, 1536, 1792, 2048)


def build(n, bits):
    extra = f"-I{REPO / 'experiments' / 'common'} -DMAXW={n} -DSTAGE_BITS={bits}"
    build_path = HERE / "results" / "build_frontier" / f"{bits}_{n}"
    pr = subprocess.run([str(CLI), "compile", "--fqbn", "arduino:avr:nano:cpu=atmega328old",
                         "--build-property", f"compiler.cpp.extra_flags={extra}",
                         "--build-path", str(build_path),
                         str(HERE / "firmware" / "frontier")],
                        capture_output=True, text=True)
    log = HERE / "results" / "build_logs_frontier"
    log.mkdir(parents=True, exist_ok=True)
    (log / f"bits{bits}_maxw_{n}.txt").write_text(pr.stdout + pr.stderr, encoding="utf-8")
    m = SIZES.search(pr.stdout)
    sram = int(m.group(2)) if m else None
    return {"stage_bits": bits, "maxw": n, "ok": pr.returncode == 0,
            "flash_b": int(m.group(1)) if m else None,
            "static_sram_b": sram,
            "fits_sram": sram is not None and sram <= 2048,
            "build_dir": str(build_path),
            "error": None if pr.returncode == 0 else "compile failed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", nargs="*", type=int, default=[32, 16, 8])
    args = ap.parse_args()

    rows = []
    for bits in args.bits:
        for n in SWEEP:
            rows.append(build(n, bits))
    (HERE / "results" / "frontier.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary = {}
    for bits in args.bits:
        sub = [r for r in rows if r["stage_bits"] == bits]
        fits = [r for r in sub if r["fits_sram"]]
        last = max(fits, key=lambda r: r["maxw"]) if fits else None
        summary[bits] = last["maxw"] if last else None
        print(f"--- STAGE_BITS={bits} ---")
        for r in sub:
            print(f"  MAXW={r['maxw']:5d} flash={r['flash_b']} sram={r['static_sram_b']} "
                  f"{'fits' if r['fits_sram'] else 'does not fit'}")
        print(f"  largest fitting layer: {summary[bits]} weights "
              f"({last['static_sram_b'] if last else '-'} B static)")

    (HERE / "results" / "frontier_summary.json").write_text(
        json.dumps({"measured_fit_weights": summary,
                    "analytical_budget_b": 2048,
                    "note": "measured sits below the 2048/width ceiling because the sketch "
                            "carries input/accumulator buffers and stack"},
                   indent=2), encoding="utf-8")
    if any(v is None for v in summary.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
