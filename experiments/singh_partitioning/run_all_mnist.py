"""Build, flash and collect the Singh MNIST matrix (18 configs x 3 sessions)."""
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
MNIST_TEST_N = 10000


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
    ap.add_argument("--limit", type=int, default=0, help="accuracy images per config (0 = all 10000)")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--only-session", choices=["s1", "s2", "s3"], default=None,
                    help="run a single session; combine with --resume for chunked runs")
    ap.add_argument("--resume", action="store_true",
                    help="skip passes whose raw CSV already has the full row count")
    args = ap.parse_args()

    if not args.skip_build:
        if subprocess.run([sys.executable, str(HERE / "build_mnist.py")]).returncode != 0:
            sys.exit("build failed")

    builds = {b["id"]: b for b in json.loads((HERE / "results" / "builds_mnist.json").read_text())}
    all_ids = sorted(builds)
    if args.only:
        all_ids = [i for i in all_ids if i in args.only]
    ids = [i for i in all_ids if builds[i].get("ok")]
    skipped = [i for i in all_ids if not builds[i].get("ok")]

    if args.dry_run:
        for s in range(args.sessions):
            order = ids[:]
            random.Random(3000 + s).shuffle(order)
            print(f"session s{s+1}: " + " ".join(order))
        if skipped:
            print("not runnable: " + " ".join(skipped))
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
        random.Random(3000 + s).shuffle(order)
        for vid in order:
            b = builds[vid]
            if not b.get("ok"):
                errors.append(f"{session} {vid}: not built")
                continue
            acc_expected = args.limit or MNIST_TEST_N
            acc_path = HERE / "results" / "raw_mnist" / f"{vid}_{session}_accuracy.csv"
            lat_path = HERE / "results" / "raw_mnist" / f"{vid}_{session}_latency.csv"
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
            batch = b["batch"]
            for which in todo:
                cmd = [sys.executable, str(HERE / "bench_mnist.py"), "--port", port,
                       "--config", vid, "--session", session, "--pass", which,
                       "--batch", str(batch), "--n", str(args.n)]
                if which == "accuracy" and args.limit:
                    cmd += ["--limit", str(args.limit)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                print(p.stdout.strip())
                if p.returncode != 0:
                    print(p.stderr.strip(), file=sys.stderr)
                    errors.append(f"{session} {vid}: {which} failed")

    if errors:
        (HERE / "results" / "errors_mnist.txt").write_text("\n".join(errors), encoding="utf-8")
        print(f"{len(errors)} errors -> results/errors_mnist.txt", file=sys.stderr)
        sys.exit(1)

    save_manifest(HERE / "results" / "manifest_mnist.json", {
        "experiment": "singh_partitioning/part_a",
        "sessions": args.sessions, "n_per_pass": args.n, "accuracy_limit": args.limit,
        "fqbn": FQBN, "port": port, "clock_hz": 16_000_000,
        "board": "Arduino Nano, ATmega328P, old bootloader",
        "library_commit": LIBRARY_COMMIT,
        "configs": ids,
    })

    subprocess.run([sys.executable, str(HERE / "analyze_mnist.py")], check=False)


if __name__ == "__main__":
    main()
