"""Build every avr_baseline variant and record the compiler's own memory report.

No number is estimated: flash and static SRAM are parsed from the arduino-cli
output, and the full log is kept per variant.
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
COMMON = REPO / "experiments" / "common"
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)


def compile_variant(spec: dict, build_root: Path, log_root: Path):
    flags = [f"-DKERNEL={spec['kernel']}"]
    if spec.get("unroll"):
        flags.append(f"-DUNROLL={spec['unroll']}")
    if spec.get("block_k"):
        flags.append(f"-DBLOCK_K={spec['block_k']}")
    if spec.get("copy_asm"):
        flags.append("-DCOPY_ASM=1")
    if spec.get("flags"):
        flags.append(spec["flags"])
    extra = f"-I{COMMON} " + " ".join(flags)
    out = build_root / spec["id"]
    cmd = [str(CLI), "compile",
           "--fqbn", "arduino:avr:nano:cpu=atmega328old",
           "--build-property", f"compiler.cpp.extra_flags={extra}",
           "--build-path", str(out),
           str(HERE / "firmware" / "asl_int16")]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"{spec['id']}.txt").write_text(p.stdout + p.stderr, encoding="utf-8")
    m = SIZES.search(p.stdout)
    ok = p.returncode == 0
    return {
        "id": spec["id"],
        "note": spec.get("note", ""),
        "defines": extra,
        "ok": ok,
        "flash_b": int(m.group(1)) if m else None,
        "static_sram_b": int(m.group(2)) if m else None,
        "build_dir": str(out),
        "error": None if ok else (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "build failed"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(HERE / "matrix.json"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    matrix = json.loads(Path(args.matrix).read_text())
    specs = matrix["variants"]
    if args.only:
        specs = [s for s in specs if s["id"] in args.only]

    build_root = HERE / "results" / "build"
    log_root = HERE / "results" / "build_logs"
    if args.clean and build_root.exists():
        import shutil
        shutil.rmtree(build_root)

    rows = []
    for spec in specs:
        r = compile_variant(spec, build_root, log_root)
        rows.append(r)
        state = "ok" if r["ok"] else "FAILED"
        print(f"{r['id']:14s} {state:6s} flash={r['flash_b']} sram={r['static_sram_b']}"
              + ("" if r["ok"] else f"  {r['error']}"))

    out = HERE / "results" / "builds.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.only and out.exists():
        # --only rebuilds a subset; merge into the existing record instead of
        # dropping the variants that were not selected.
        merged = {b["id"]: b for b in json.loads(out.read_text())}
        for r in rows:
            merged[r["id"]] = r
        rows = list(merged.values())
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    failed = [r for r in rows if not r["ok"]]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} built; {out}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
