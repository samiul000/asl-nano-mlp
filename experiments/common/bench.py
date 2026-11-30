"""Shared serial helpers for the ATmega328P experiment baselines.

Nothing here invents data: every function either returns what the board sent or
raises/exits with the reason it could not.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

LABELS = ["A", "B", "C", "D", "E"]


def find_arduino_port():
    import serial.tools.list_ports
    ports = serial.tools.list_ports.comports()
    for p in ports:
        name = p.description.lower()
        if any(k in name for k in ["arduino", "usbserial", "ch340", "cp210", "ftdi", "nano"]):
            return p.device
    return ports[0].device if ports else None


def open_serial(port=None, baud=115200, settle=2.0):
    import serial
    port = port or find_arduino_port()
    if not port:
        sys.exit("no serial port found - attach the Nano and retry")
    ser = serial.Serial(port, baud, timeout=2)
    time.sleep(settle)
    ser.reset_input_buffer()
    return ser, port


def parse_packet(line: str):
    """Parse `{a,b,c,...}`. Returns dict with `_raw` list, or None."""
    line = line.strip()
    if not (line.startswith("{") and line.endswith("}")):
        return None
    parts = line[1:-1].split(",")
    if not parts or parts[0] in ("boot", "init", "selftest"):
        return None
    return {"_raw": parts, "first": parts[0]}


def send_ints(ser, values, deadline=5.0, checksum=True):
    """Text protocol: <v1,...,vN,cs>  with cs = sum(vals) % 100."""
    payload = ",".join(str(int(v)) for v in values)
    if checksum:
        payload += f",{sum(int(v) for v in values) % 100}"
    ser.write(("<" + payload + ">\n").encode())
    end = time.time() + deadline
    while time.time() < end:
        r = parse_packet(ser.readline().decode("utf-8", errors="ignore"))
        if r:
            return r
    return None


def send_binary(ser, payload: bytes, deadline=5.0):
    """Raw write, then wait for one `{...}` line."""
    ser.write(payload)
    end = time.time() + deadline
    while time.time() < end:
        r = parse_packet(ser.readline().decode("utf-8", errors="ignore"))
        if r:
            return r
    return None


def load_asl_split(path):
    X, y = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 43:
                continue
            X.append([int(round(float(v))) for v in row[:42]])
            y.append(LABELS.index(row[42].strip().upper()))
    return X, y


def write_rows(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def tool_versions():
    out = {}
    try:
        out["arduino_cli"] = subprocess.run(
            [str(Path.home() / "bin" / "arduino-cli.exe"), "version"],
            capture_output=True, text=True, check=False).stdout.strip().splitlines()[0]
    except Exception:
        out["arduino_cli"] = "unknown"
    try:
        core = subprocess.run(
            [str(Path.home() / "bin" / "arduino-cli.exe"), "core", "list"],
            capture_output=True, text=True, check=False).stdout
        out["avr_core"] = next((ln.split()[1] for ln in core.splitlines()
                                if ln.startswith("arduino:avr")), "unknown")
    except Exception:
        out["avr_core"] = "unknown"
    try:
        gcc = list(Path.home().joinpath("AppData", "Local", "Arduino15", "packages",
                                        "arduino", "tools", "avr-gcc").glob("*"))
        out["avr_gcc"] = gcc[0].name if gcc else "unknown"
    except Exception:
        out["avr_gcc"] = "unknown"
    try:
        out["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=False).stdout.strip()
    except Exception:
        out["git_commit"] = "unknown"
    return out


def save_manifest(path: Path, extra: dict):
    data = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), **tool_versions(), **extra}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
