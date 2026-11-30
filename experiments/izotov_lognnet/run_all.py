"""Build, flash and collect the LogNNet matrix (12 configs x 3 sessions)."""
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
UPSTREAM_COMMIT = "d4088176f1f493964b1fce04ec9d87ab25aef359"


def complete(path: Path, expected: int) -> bool:
    """True if a raw CSV already holds the expected number of data rows."""
    if not path.exists():
        return False
    with open(path, newline="") as f:
        return sum(1 for _ in f) - 1 == expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="skip passes whose raw CSV is already complete")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--only-session", choices=["s1", "s2", "s3"], default=None,
                    help="collect just one session (used to chunk long runs)")
    ap.add_argument("--no-primary", action="store_true",
                    help="skip the primary int16 reference row")
    args = ap.parse_args()

    acc_expected = len(load_asl_split(REPO / "dataset" / "test.csv")[0])

    primary = None
    if not args.no_primary:
        if not args.skip_build:
            p = subprocess.run([sys.executable, str(HERE / "build_primary.py")])
            if p.returncode != 0:
                sys.exit("primary int16 build failed")
        primary = json.loads((HERE / "results" / "build_primary.json").read_text())
        if not primary.get("ok"):
            sys.exit("primary int16 build missing; rerun without --skip-build")

    if not args.skip_build:
        cmd = [sys.executable, str(HERE / "build.py")]
        p = subprocess.run(cmd)
        if p.returncode != 0:
            sys.exit("build failed")

    builds = {b["id"]: b for b in json.loads((HERE / "results" / "builds.json").read_text())}
    ids = sorted(builds, key=lambda s: (int(s[1:3]), int(s[-1])))
    if args.only:
        ids = [i for i in ids if i in args.only]

    if args.dry_run:
        for s in range(args.sessions):
            order = ids[:]
            random.Random(2000 + s).shuffle(order)
            print(f"session s{s+1}: " + " ".join(order))
        if primary:
            print("plus primary_int16")
        return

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
        order = ids[:]
        random.Random(2000 + s).shuffle(order)
        for vid in order:
            b = builds[vid]
            if not b.get("ok"):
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
                print(f"{session} {vid}: complete ({len(ids)} already done), skipped")
                continue
            r = subprocess.run([str(CLI), "upload", "-p", port, "--fqbn", FQBN,
                                "--input-dir", b["build_dir"]], capture_output=True, text=True)
            if r.returncode != 0:
                errors.append(f"{session} {vid}: upload failed: {(r.stdout + r.stderr)[-200:]}")
                print(f"{session} {vid}: upload FAILED")
                continue
            time.sleep(2.0)
            for which in passes:
                p = subprocess.run([sys.executable, str(HERE / "bench" / "run_bench.py"),
                                    "--port", port, "--variant", vid, "--session", session,
                                    "--pass", which, "--n", str(args.n)],
                                   capture_output=True, text=True)
                print(p.stdout.strip())
                if p.returncode != 0:
                    print(p.stderr.strip(), file=sys.stderr)
                    errors.append(f"{session} {vid}: {which} pass failed")

        if primary:
            passes = []
            for which in ("accuracy", "latency"):
                out = HERE / "results" / "raw" / f"primary_int16_{session}_{which}.csv"
                exp = args.n if which == "latency" else acc_expected
                if args.resume and complete(out, exp):
                    continue
                passes.append((which, out))
            if not passes:
                print(f"{session} primary_int16: complete, skipped")
                continue
            r = subprocess.run([str(CLI), "upload", "-p", port, "--fqbn", FQBN,
                                "--input-dir", primary["build_dir"]],
                               capture_output=True, text=True)
            if r.returncode != 0:
                errors.append(f"{session} primary_int16: upload failed")
                print(f"{session} primary_int16: upload FAILED")
                continue
            time.sleep(2.0)
            for which, out in passes:
                p = subprocess.run([sys.executable,
                                    str(HERE.parents[1] / "experiments" / "avr_baseline" /
                                        "bench" / "run_bench.py"),
                                    "--port", port, "--variant", "primary_int16",
                                    "--session", session, "--pass", which,
                                    "--n", str(args.n), "--out", str(out)],
                                   capture_output=True, text=True)
                print(p.stdout.strip())
                if p.returncode != 0:
                    print(p.stderr.strip(), file=sys.stderr)
                    errors.append(f"{session} primary_int16: {which} pass failed")

    if errors:
        (HERE / "results" / "errors.txt").write_text("\n".join(errors), encoding="utf-8")
        print(f"{len(errors)} errors -> results/errors.txt", file=sys.stderr)
        sys.exit(1)

    save_manifest(HERE / "results" / "manifest.json", {
        "experiment": "izotov_lognnet",
        "sessions": args.sessions, "n_per_pass": args.n,
        "fqbn": FQBN, "port": port, "clock_hz": 16_000_000,
        "board": "Arduino Nano, ATmega328P, old bootloader",
        "upstream_commit": UPSTREAM_COMMIT,
        "primary_int16_rows": bool(primary),
    })

    subprocess.run([sys.executable, str(HERE / "analyze.py")], check=False)


if __name__ == "__main__":
    main()
