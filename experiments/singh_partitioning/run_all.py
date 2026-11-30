"""Singh partitioning: rebuild, flash and re-collect everything from scratch.

    python run_all.py --port COM5 --sessions 3 --n 300

Host-only stages (Phase 0 build, both matrices, the frontier and the fit table)
run first; the two device runners follow. Use --host-only to skip the board.

Part A runs the full 10,000-image MNIST test set per configuration by default;
pass --limit to cap it for a smoke test. Part B runs the 1,507-sample ASL split.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *extra):
    cmd = [sys.executable, str(HERE / script), *extra]
    print(f"\n=== {script} {' '.join(extra)} ===", flush=True)
    p = subprocess.run(cmd)
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--host-only", action="store_true")
    args = ap.parse_args()

    failures = []
    for script in ("phase0.py", "build_mnist.py", "build_asl.py",
                   "build_reference.py", "frontier.py", "topologies.py"):
        if run(script) != 0:
            failures.append(script)

    if not args.host_only and not failures:
        common = ["--port", args.port, "--sessions", str(args.sessions), "--n", str(args.n)] \
            if args.port else ["--sessions", str(args.sessions), "--n", str(args.n)]
        if run("run_all_mnist.py", *common, "--limit", str(args.limit)) != 0:
            failures.append("run_all_mnist.py")
        if run("run_all_asl.py", *common) != 0:
            failures.append("run_all_asl.py")

    if failures:
        print(f"\nfailed: {', '.join(failures)}", file=sys.stderr)
        sys.exit(1)
    print("\nall Singh stages complete")


if __name__ == "__main__":
    main()
