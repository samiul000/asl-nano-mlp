"""Phase 0: build the pinned library's own example and record its size.

Compiling only - whether it runs needs the board, and the gate is recorded as
open until then.

    python phase0.py
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIB = REPO / "third_party" / "NeuralNetworks"
EXAMPLE = LIB / "examples" / "Basic" / "FeedForward_double_Xor"
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)


def main():
    out = HERE / "results" / "build_phase0"
    pr = subprocess.run([str(CLI), "compile", "--fqbn", "arduino:avr:nano:cpu=atmega328old",
                         "--libraries", str(REPO / "third_party"),
                         "--build-path", str(out), str(EXAMPLE)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = HERE / "results" / "build_logs_phase0"
    log.mkdir(parents=True, exist_ok=True)
    (log / "FeedForward_double_Xor.txt").write_text(pr.stdout + pr.stderr, encoding="utf-8")
    m = SIZES.search(pr.stdout)
    row = {
        "example": "FeedForward_double_Xor",
        "library_commit": "92ae6118c11cee9afab3b3b1af336a7b545113ea",
        "ok": pr.returncode == 0,
        "flash_b": int(m.group(1)) if m else None,
        "static_sram_b": int(m.group(2)) if m else None,
        "build_dir": str(out),
        "ran_on_board": False,  # set true by the Phase 0 upload/run step
        "error": None if pr.returncode == 0 else
                 (pr.stderr.strip().splitlines()[-1] if pr.stderr.strip() else "build failed"),
    }
    (HERE / "results" / "phase0.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"FeedForward_double_Xor {'ok' if row['ok'] else 'FAILED'} "
          f"flash={row['flash_b']} sram={row['static_sram_b']}")


if __name__ == "__main__":
    main()
