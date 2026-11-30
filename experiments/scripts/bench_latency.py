"""Step 6 — Dataset I: system latency breakdown.

Without hardware, fills what is derivable from results/stream_log.csv:
  MCU inference  = median infer_us
  Serial TX+RX+output overhead = median latency_pc_ms - median infer_us
Camera / MediaPipe / feature-processing need a live webcam: pass --live to
measure them (uses the same detector as stream.py). OLED output time needs
the timing firmware build.

Outputs:
    experiments/results/dataset_i_latency.csv
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LOG = ROOT / "output" / "stream_log.csv"


def medians_from_log(path):
    infer, rtt = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                infer.append(int(row["infer_us"]) / 1000.0)
                rtt.append(float(row["latency_pc_ms"]))
            except (ValueError, KeyError):
                continue
    return statistics.median(infer), statistics.median(rtt)


def live_timers():
    import cv2
    from features import normalize_and_encode
    from stream import create_detector, detect

    detector = create_detector(0.7)
    cap = None
    for backend in [cv2.CAP_DSHOW, 0]:
        for idx in range(4):
            test_cap = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
            if test_cap.isOpened():
                import time
                time.sleep(0.5)
                ret, _ = test_cap.read()
                if ret:
                    cap = test_cap
                    print(f"[camera] using index {idx} "
                          f"({'DirectShow' if backend else 'default'} backend)")
                    break
                test_cap.release()
        if cap is not None:
            break
    assert cap is not None, "no webcam found"
    cam_ms, mp_ms, feat_ms = [], [], []
    print("[capture] hold a hand in view for ~10 s ...")
    for _ in range(120):
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            continue
        t1 = time.perf_counter()
        result = detect(detector, frame)
        t2 = time.perf_counter()
        cam_ms.append((t1 - t0) * 1000)
        mp_ms.append((t2 - t1) * 1000)
        if result[0] is not None and len(result[0]) == 21:
            handed = result[1][0]
            normalize_and_encode(result[0], mirror_left=handed.category_name.lower().startswith("left"))
            t3 = time.perf_counter()
            feat_ms.append((t3 - t2) * 1000)
    cap.release()
    if not feat_ms:
        print("[hint] no hand detected during capture - feature time missing")
    return (statistics.median(cam_ms) if cam_ms else None,
            statistics.median(mp_ms) if mp_ms else None,
            statistics.median(feat_ms) if feat_ms else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="also measure camera/MediaPipe/features (webcam needed)")
    args = ap.parse_args()

    infer_med, rtt_med = medians_from_log(LOG)
    link_overhead = rtt_med - infer_med

    rows = [
        ("Camera", "", "run with --live on a machine with webcam"),
        ("MediaPipe", "", "run with --live"),
        ("Feature processing", "", "run with --live"),
        ("Serial TX", "", ""),
        ("MCU inference", f"{infer_med:.3f}", "median infer_us, stream_log.csv"),
        ("Serial RX", "", ""),
        ("Output (OLED draw)", "", "requires timing firmware build"),
        ("Serial TX+RX+PC round-trip overhead", f"{link_overhead:.3f}",
         "median latency_pc_ms - infer_us (link + PC overhead combined)"),
    ]
    if args.live:
        cam, mp, feat = live_timers()
        rows[0] = ("Camera", f"{cam:.3f}" if cam is not None else "n/a", "measured (--live)")
        rows[1] = ("MediaPipe", f"{mp:.3f}" if mp is not None else "n/a", "measured (--live)")
        rows[2] = ("Feature processing",
                   f"{feat:.3f}" if feat is not None else "n/a (no hand in view)",
                   "measured (--live)")

    out_path = ROOT / "experiments" / "results" / "dataset_i_latency.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "time_ms", "source"])
        w.writerows(rows)
    print(f"Saved {out_path}")
    for r in rows:
        print(f"  {r[0]:<40} {r[1]:>10}  {r[2]}")


if __name__ == "__main__":
    main()
