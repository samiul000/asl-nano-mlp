"""Step 4 — Dataset E: memory breakdown (static analysis, no board required).

arduino-cli is not installed, so numbers come from:
  - parsing firmware model.h headers for PROGMEM sizes
  - .ino buffer constants (activations, serial packet buffer)
  - runtime free_ram minima from results/stream_log*.csv

ATmega328P total SRAM = 2048 B.

Outputs:
    experiments/results/dataset_e_memory.csv
"""
import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FIRMWARE = {
    "float": ROOT / "firmware" / "sign_language_nano_float",
    "int16": ROOT / "firmware" / "sign_language_nano",
    "int8": ROOT / "firmware" / "sign_language_nano_int8",
    "small1": ROOT / "experiments" / "firmware" / "arch_small1_timing",
    "small2": ROOT / "experiments" / "firmware" / "arch_small2_timing",
    "large1": ROOT / "experiments" / "firmware" / "arch_large1_timing",
    "large2": ROOT / "experiments" / "firmware" / "arch_large2_timing",
    "current_float_probe": ROOT / "experiments" / "firmware" / "current_float_timing",
    "current_int8_probe": ROOT / "experiments" / "firmware" / "current_int8_timing",
}
STREAM_LOGS = {
    "float": ROOT / "output" / "stream_log_float.csv",
    "int16": ROOT / "output" / "stream_log.csv",
    "int8": ROOT / "output" / "stream_log_int8.csv",
}
# timing-probe raw logs (label -> variant) for variants with no live stream log
PROBE_RAW = {
    "small1": ROOT / "experiments" / "results" / "timing_probe_raw_arch_small1_timing.csv",
    "small2": ROOT / "experiments" / "results" / "timing_probe_raw_arch_small2_timing.csv",
    "large1": ROOT / "experiments" / "results" / "timing_probe_raw_arch_large1_timing.csv",
    "large2": ROOT / "experiments" / "results" / "timing_probe_raw_arch_large2_timing.csv",
}

ARDUINO_CLI = Path(os.environ.get("USERPROFILE", "")) / "bin" / "arduino-cli.exe"
FQBN = "arduino:avr:nano:cpu=atmega328"

# .ino constants (identical across variants)
ACTIVATION_BYTES = 84 + 64 + 32 + 20   # input[42]+hidden1[32]+hidden2[16]+output[5]
PKT_BUF_BYTES = 240                    # char pktBuf[240]
TOTAL_SRAM = 2048


def compile_firmware(fw_dir):
    """Return (flash_bytes, static_ram_bytes) via arduino-cli, or None."""
    if not ARDUINO_CLI.exists():
        return None
    import subprocess
    r = subprocess.run([str(ARDUINO_CLI), "compile", "--fqbn", FQBN, str(fw_dir)],
                       capture_output=True, text=True, timeout=300)
    out = r.stdout + r.stderr
    m_flash = re.search(r"Sketch uses (\d+) bytes", out)
    m_ram = re.search(r"Global variables use (\d+) bytes", out)
    if not (m_flash and m_ram):
        return None
    return int(m_flash.group(1)), int(m_ram.group(1))


def model_flash_bytes(header_path):
    """Sum declared array element counts x elem size from a model.h."""
    text = header_path.read_text()
    total = 0
    for m in re.finditer(r"(?:const\s+|static\s+)*(?:int16_t|int8_t|float)\s+\w+\s*\[\s*(\d+)\s*\]\s*(?:PROGMEM)?", text):
        n = int(m.group(1))
        decl = m.group(0)
        if "int16_t" in decl:
            total += n * 2
        elif "int8_t" in decl:
            total += n * 1
        else:
            total += n * 4
    return total


def min_free_ram(log_path):
    vals = []
    with open(log_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                vals.append(int(row["free_ram"]))
            except (ValueError, KeyError):
                continue
    return min(vals) if vals else None


def probe_ram_stats(raw_path):
    """(min free_ram, max peak_stack) from a timing-probe raw log."""
    free, stk = [], []
    with open(raw_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                if row["free_ram"] and int(row["free_ram"]) > 0:
                    free.append(int(row["free_ram"]))
                if row["peak_stack"]:
                    stk.append(int(row["peak_stack"]))
            except (ValueError, KeyError):
                continue
    return (min(free) if free else None, max(stk) if stk else None)


def main():
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dataset_e_memory.csv"

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "metric", "bytes", "source"])
        for name, fw_dir in FIRMWARE.items():
            compiled = compile_firmware(fw_dir)
            if compiled:
                flash, static_ram = compiled
                w.writerow([name, "flash_total", flash, f"arduino-cli compile {fw_dir.name}"])
                w.writerow([name, "global_sram_total", static_ram,
                            "arduino-cli compile (all static allocations incl. libraries)"])
            else:
                flash = model_flash_bytes(fw_dir / next(f.name for f in fw_dir.iterdir() if f.suffix == ".h"))
                w.writerow([name, "flash_model", flash, f"parsed {fw_dir.name} header (compile unavailable)"])
            free = min_free_ram(STREAM_LOGS[name]) if name in STREAM_LOGS and STREAM_LOGS[name].exists() else None
            w.writerow([name, "activation_sram", ACTIVATION_BYTES, ".ino constants"])
            w.writerow([name, "serial_buffer", PKT_BUF_BYTES, ".ino constants"])
            if free is not None:
                # free_ram = gap between heap top and stack pointer at sample time,
                # i.e. the remaining headroom shared by stack growth
                used = TOTAL_SRAM - free
                w.writerow([name, "stack_headroom_min", free, "min free_ram over stream log"])
                w.writerow([name, "peak_sram_used", used, "2048 - min free_ram"])
                w.writerow([name, "free_sram", free, "min free_ram over stream log"])
            if name in PROBE_RAW and PROBE_RAW[name].exists():
                fr, stk = probe_ram_stats(PROBE_RAW[name])
                if fr is not None:
                    w.writerow([name, "free_sram_probe_min", fr,
                                f"min free_ram in {PROBE_RAW[name].name}"])
                    w.writerow([name, "peak_sram_used", TOTAL_SRAM - fr, "2048 - probe min free_ram"])
                if stk:
                    w.writerow([name, "stack_peak_measured", stk,
                                "stack painting (deepest sentinel overwritten)"])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
