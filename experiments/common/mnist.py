"""Minimal MNIST idx reader (no torchvision dependency)."""
from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _fetch(name: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / FILES[name]
    if dst.exists():
        return dst
    last = None
    for base in MIRRORS:
        try:
            urllib.request.urlretrieve(base + FILES[name], dst)
            return dst
        except Exception as e:  # try the next mirror
            last = e
    raise RuntimeError(f"could not download {FILES[name]}: {last}")


def _images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        return np.frombuffer(f.read(), np.uint8).reshape(n, rows * cols)


def _labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), np.uint8)


def load_mnist(cache: Path | None = None, kind: str = "test"):
    cache = cache or Path(__file__).resolve().parents[2] / "dataset" / "mnist"
    if kind == "test":
        return _images(_fetch("test_images", cache)), _labels(_fetch("test_labels", cache))
    return _images(_fetch("train_images", cache)), _labels(_fetch("train_labels", cache))
