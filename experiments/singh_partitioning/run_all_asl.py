"""Build, flash and collect the Singh ASL matrix (runnable configs only)."""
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
from common.bench import save_manifest  # noqa: E402

CLI = Path.home() / "bin" / "arduino-cli.exe"
FQBN = "arduino:avr:nano:cpu=atmega328old"
LIBRARY_COMMIT = "92ae6118c11cee9afab3b3b1af336a7b545113ea"
ASL_TEST_N = 1507


def pass_done(path, expected):
    """True when the raw CSV already holds the expected number of data rows."""
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1 == expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the direct-flash int16 reference rows")
    ap.add_argument("--only-session", choices=["s1", "s2", "s3"], default=None,
                    help="run a single session; combine with --resume for chunked runs")
    ap.add_argument("--resume", action="store_true",
                    help="skip passes whose raw CSV already has the full row count")
    args = ap.parse_args()

    refs = []
    if not args.no_reference:
        if not args.skip_build:
            if subprocess.run([sys.executable, str(HERE / "build_reference.py")]).returncode != 0:
                sys.exit("reference build failed")
        refs = json.loads((HERE / "results" / "build_reference.json").read_text())
        if not all(r.get("ok") for r in refs):
            sys.exit("reference build missing; rerun without --skip-build")

    if not args.skip_build:
        if subprocess.run([sys.executable, str(HERE / "build_asl.py")]).returncode != 0:
            sys.exit("build failed")

    builds = {b["id"]: b for b in json.loads((HERE / "results" / "builds_asl.json").read_text())}
    ids = sorted(k for k, b in builds.items() if b.get("ok") and b.get("fits_sram"))
    skipped = sorted(k for k, b in builds.items() if not (b.get("ok") and b.get("fits_sram")))

    if args.dry_run:
        for s in range(args.sessions):
            order = ids[:]
            random.Random(4000 + s).shuffle(order)
            print(f"session s{s+1}: " + " ".join(order))
        if skipped:
            print("not runnable: " + " ".join(skipped))
        if refs:
            print("plus reference rows: " + " ".join(r["id"] for r in refs))
        return

    port = args.port
    if not port:
        sys.path.insert(0, str(HERE.parents[1] / "experiments"))
        from common.bench import find_arduino_port
        port = find_arduino_port()
    if not port:
        sys.exit("no serial port - attach the Nano")

    errors = []
    for s in range(args.sessions):
        session = f"s{s+1}"
        if args.only_session and session != args.only_session:
            continue
        order = ids[:]
        random.Random(4000 + s).shuffle(order)
        for vid in order:
            b = builds[vid]
            acc_expected = args.limit or ASL_TEST_N
            acc_path = HERE / "results" / "raw_asl" / f"{vid}_{session}_accuracy.csv"
            lat_path = HERE / "results" / "raw_asl" / f"{vid}_{session}_latency.csv"
            todo = [w for w, p, n in (("accuracy", acc_path, acc_expected),
                                      ("latency", lat_path, args.n))
                    if not (args.resume and pass_done(p, n))]
            if not todo:
                print(f"{session} {vid}: complete, skipped")
                continue
            r = subprocess.run([str(CLI), "upload", "-p", port, "--fqbn", FQBN,
                                "--input-dir", b["build_dir"]], capture_output=True, text=True)
            if r.returncode != 0:
                errors.append(f"{session} {vid}: upload failed")
                print(f"{session} {vid}: upload FAILED")
                continue
            time.sleep(2.0)
            for which in todo:
                cmd = [sys.executable, str(HERE / "bench_asl.py"), "--port", port,
                       "--config", vid, "--session", session, "--pass", which,
                       "--n", str(args.n)]
                if which == "accuracy" and args.limit:
                    cmd += ["--limit", str(args.limit)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                print(p.stdout.strip())
                if p.returncode != 0:
                    print(p.stderr.strip(), file=sys.stderr)
                    errors.append(f"{session} {vid}: {which} failed")

        for ref in refs:
            out_acc = HERE / "results" / "raw_asl" / f"{ref['id']}_{session}_accuracy.csv"
            out_lat = HERE / "results" / "raw_asl" / f"{ref['id']}_{session}_latency.csv"
            todo = [w for w, p, n in (("accuracy", out_acc, args.limit or ASL_TEST_N),
                                      ("latency", out_lat, args.n))
                    if not (args.resume and pass_done(p, n))]
            if not todo:
                print(f"{session} {ref['id']}: complete, skipped")
                continue
            r = subprocess.run([str(CLI), "upload", "-p", port, "--fqbn", FQBN,
                                "--input-dir", ref["build_dir"]], capture_output=True, text=True)
            if r.returncode != 0:
                errors.append(f"{session} {ref['id']}: upload failed")
                print(f"{session} {ref['id']}: upload FAILED")
                continue
            time.sleep(2.0)
            for which in todo:
                out = HERE / "results" / "raw_asl" / f"{ref['id']}_{session}_{which}.csv"
                cmd = [sys.executable,
                       str(REPO / "experiments" / "avr_baseline" / "bench" / "run_bench.py"),
                       "--port", port, "--variant", ref["id"], "--session", session,
                       "--pass", which, "--n", str(args.n), "--out", str(out)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                print(p.stdout.strip())
                if p.returncode != 0:
                    print(p.stderr.strip(), file=sys.stderr)
                    errors.append(f"{session} {ref['id']}: {which} failed")

    if errors:
        (HERE / "results" / "errors_asl.txt").write_text("\n".join(errors), encoding="utf-8")
        print(f"{len(errors)} errors -> results/errors_asl.txt", file=sys.stderr)
        sys.exit(1)

    save_manifest(HERE / "results" / "manifest_asl.json", {
        "experiment": "singh_partitioning/part_b",
        "sessions": args.sessions, "n_per_pass": args.n,
        "fqbn": FQBN, "port": port, "clock_hz": 16_000_000,
        "board": "Arduino Nano, ATmega328P, old bootloader",
        "library_commit": LIBRARY_COMMIT,
        "reference_rows": [r["id"] for r in refs],
    })

    subprocess.run([sys.executable, str(HERE / "analyze_asl.py")], check=False)


if __name__ == "__main__":
    main()
