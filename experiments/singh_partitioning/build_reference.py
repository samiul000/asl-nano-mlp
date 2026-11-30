"""Build the reference rows for the Singh ASL session.

Phase 3 step 4 wants my primary direct-flash int16 firmware, and the optimised
kernel variant if available, measured in the same session. Those are the
avr_baseline K0 (reference) and K3 (inline-assembly) builds of the 42-32-16-5
sketch. This compiles them into the Singh tree so the session is self-contained
and the avr_baseline results are not touched.

    python build_reference.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
AVR = REPO / "experiments" / "avr_baseline"

_spec = importlib.util.spec_from_file_location("avr_build", AVR / "build.py")
avr_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(avr_build)

# id -> the same spec avr_baseline/matrix.json uses for that variant.
REFS = [
    {"id": "reference_int16", "kernel": 0, "block_k": 0, "copy_asm": 0, "flags": "",
     "note": "primary 42-32-16-5 direct-flash int16 (avr_baseline K0)"},
    {"id": "optimised_int16", "kernel": 3, "block_k": 0, "copy_asm": 0, "flags": "",
     "note": "inline-assembly int16 kernel (avr_baseline K3)"},
]


def main():
    build_root = HERE / "results" / "build_reference"
    log_root = HERE / "results" / "build_logs_reference"
    rows = [avr_build.compile_variant(s, build_root, log_root) for s in REFS]
    (HERE / "results" / "build_reference.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['id']:16s} {'ok' if r['ok'] else 'FAILED'} "
              f"flash={r['flash_b']} sram={r['static_sram_b']}")


if __name__ == "__main__":
    main()
