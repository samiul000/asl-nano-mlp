"""Rebuild, flash and collect the whole avr_baseline matrix.

    python run_all.py --port COM5              # full 3-session run
    python run_all.py --dry-run                # build only, print the plan

The variant order is shuffled per session (seeded, so the plan is reproducible)
to expose drift. A variant that fails to answer aborts that variant and is
recorded in results/errors.txt; it is never silently skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))
from common.bench import load_asl_split, save_manifest  # noqa: E402

CLI = Path.home() / "bin" / "arduino-cli.exe"
FQBN = "arduino:avr:nano:cpu=atmega328old"


def complete(path: Path, expected: int) -> bool:
    """True if a raw CSV already holds the expected number of data rows."""
    if not path.exists():
        return False
    with open(path, newline="") as f:
        return sum(1 for _ in f) - 1 == expected


def load_matrix():
    return json.loads((HERE / "matrix.json").read_text())["variants"]


def upload(port, build_dir):
    cmd = [str(CLI), "upload", "-p", port, "--fqbn", FQBN,
           "--input-dir", str(build_dir)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def run_pass(port, vid, session, which, n):
    cmd = [sys.executable, str(HERE / "bench" / "run_bench.py"),
           "--port", port, "--variant", vid, "--session", session,
           "--pass", which, "--n", str(n)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout.strip())
    if p.returncode != 0:
        print(p.stderr.strip(), file=sys.stderr)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="skip passes whose raw CSV is already complete")
    ap.add_argument("--only-session", choices=["s1", "s2", "s3"], default=None,
                    help="collect just one session (used to chunk long runs)")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    acc_expected = len(load_asl_split(REPO / "dataset" / "test.csv")[0])

    specs = load_matrix()
    if args.only:
        specs = [s for s in specs if s["id"] in args.only]

    if not args.skip_build:
        cmd = [sys.executable, str(HERE / "build.py")]
        if args.only:
            cmd += ["--only", *args.only]
        p = subprocess.run(cmd, text=True)
        if p.returncode != 0:
            sys.exit("build failed - fix the build before touching the board")

    builds = {b["id"]: b for b in json.loads((HERE / "results" / "builds.json").read_text())}

    if args.dry_run:
        for s in range(args.sessions):
            order = specs[:]
            random.Random(1000 + s).shuffle(order)
            print(f"session s{s+1}: " + " ".join(v["id"] for v in order))
        return

    from serial.tools import list_ports  # noqa: F401
    port = args.port
    if not port:
        import serial.tools.list_ports as lp
        cand = [p.device for p in lp.comports()
                if any(k in p.description.lower() for k in ("arduino", "ch340", "usb", "nano"))]
        port = cand[0] if cand else None
    if not port:
        sys.exit("no serial port - attach the Nano")

    errors = []
    session_ids = ([args.only_session] if args.only_session
                   else [f"s{i+1}" for i in range(args.sessions)])
    for session in session_ids:
        s = int(session[1:]) - 1
        order = specs[:]
        random.Random(1000 + s).shuffle(order)
        for v in order:
            vid = v["id"]
            b = builds.get(vid)
            if not b or not b.get("ok"):
                errors.append(f"{session} {vid}: not built")
                continue
            passes = []
            for which in ("accuracy", "latency"):
                out = HERE / "results" / "raw" / f"{vid}_{session}_{which}.csv"
                exp = args.n if which == "latency" else acc_expected
                if args.resume and complete(out, exp):
                    continue
                passes.append(which)
            if not passes:
                print(f"{session} {vid}: complete, skipped")
                continue
            ok, out = upload(port, b["build_dir"])
            if not ok:
                errors.append(f"{session} {vid}: upload failed: {out[-200:]}")
                print(f"{session} {vid}: upload FAILED")
                continue
            time.sleep(2.0)
            for which in passes:
                if not run_pass(port, vid, session, which, args.n):
                    errors.append(f"{session} {vid}: {which} pass failed")

    if errors:
        (HERE / "results" / "errors.txt").write_text("\n".join(errors), encoding="utf-8")
        print(f"{len(errors)} errors recorded in results/errors.txt", file=sys.stderr)
        sys.exit(1)

    save_manifest(HERE / "results" / "manifest.json", {
        "experiment": "avr_baseline",
        "sessions": args.sessions, "n_per_pass": args.n,
        "fqbn": FQBN, "port": port, "clock_hz": 16_000_000,
        "board": "Arduino Nano, ATmega328P, old bootloader",
        "variants": [v["id"] for v in specs],
    })

    subprocess.run([sys.executable, str(HERE / "analyze.py")], check=False)


if __name__ == "__main__":
    main()
