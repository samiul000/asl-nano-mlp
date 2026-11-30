"""Build the primary int16 42-32-16-5 firmware for the LogNNet session.

This is the same sketch and K0 build as experiments/avr_baseline, compiled into
this experiment's tree so the LogNNet run can flash it without touching the
avr_baseline results. The source is experiments/avr_baseline/firmware/asl_int16.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMON = REPO / "experiments" / "common"
SRC = REPO / "experiments" / "avr_baseline" / "firmware" / "asl_int16"
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)


def main():
    out = HERE / "results" / "build_primary" / "k0"
    extra = f"-I{COMMON} -DKERNEL=0"
    pr = subprocess.run([str(CLI), "compile", "--fqbn", "arduino:avr:nano:cpu=atmega328old",
                         "--build-property", f"compiler.cpp.extra_flags={extra}",
                         "--build-path", str(out), str(SRC)],
                        capture_output=True, text=True)
    log = HERE / "results" / "build_logs" / "primary_int16.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(pr.stdout + pr.stderr, encoding="utf-8")
    m = SIZES.search(pr.stdout)
    row = {"id": "primary_int16", "source": str(SRC), "defines": extra,
           "ok": pr.returncode == 0,
           "flash_b": int(m.group(1)) if m else None,
           "static_sram_b": int(m.group(2)) if m else None,
           "build_dir": str(out),
           "error": None if pr.returncode == 0 else "compile failed"}
    (HERE / "results" / "build_primary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"primary_int16 {'ok' if row['ok'] else 'FAILED'} "
          f"flash={row['flash_b']} sram={row['static_sram_b']}")
    if not row["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
