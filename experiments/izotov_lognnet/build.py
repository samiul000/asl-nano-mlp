"""Build the LogNNet adaptation matrix (P x variant) and record real sizes."""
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
GEN = HERE / "firmware" / "common"
CLI = Path.home() / "bin" / "arduino-cli.exe"
SIZES = re.compile(r"Sketch uses (\d+) bytes.*?Global variables use (\d+) bytes", re.S)
P_LIST = (10, 20, 30)
VARIANTS = (0, 1, 2, 3)


def specs():
    for p in P_LIST:
        for v in VARIANTS:
            yield {"id": f"p{p}_l{v}", "p": p, "variant": v}


def build_one(spec, build_root: Path, log_root: Path):
    inc = f"-I{COMMON} -I{GEN}"
    extra = f"{inc} -DLOGNNET_P_SEL={spec['p']} -DLOGNNET_VARIANT={spec['variant']}"
    out = build_root / spec["id"]
    cmd = [str(CLI), "compile",
           "--fqbn", "arduino:avr:nano:cpu=atmega328old",
           "--build-property", f"compiler.cpp.extra_flags={extra}",
           "--build-path", str(out),
           str(HERE / "firmware" / "lognnet_asl")]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"{spec['id']}.txt").write_text(p.stdout + p.stderr, encoding="utf-8")
    m = SIZES.search(p.stdout)
    return {
        **spec,
        "ok": p.returncode == 0,
        "flash_b": int(m.group(1)) if m else None,
        "static_sram_b": int(m.group(2)) if m else None,
        "build_dir": str(out),
        "error": None if p.returncode == 0 else (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "build failed"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    build_root = HERE / "results" / "build"
    log_root = HERE / "results" / "build_logs"
    rows = []
    for spec in specs():
        if args.only and spec["id"] not in args.only:
            continue
        r = build_one(spec, build_root, log_root)
        rows.append(r)
        print(f"{r['id']:8s} {'ok' if r['ok'] else 'FAILED':6s} "
              f"flash={r['flash_b']} sram={r['static_sram_b']}"
              + ("" if r["ok"] else f"  {r['error']}"))

    if not args.only:
        (HERE / "results" / "builds.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"{sum(r['ok'] for r in rows)}/{len(rows)} built")
    if any(not r["ok"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
