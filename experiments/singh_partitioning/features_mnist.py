"""MNIST -> HOG -> PCA(16) features for the Singh replication.

Choices recorded because the paper omits them:
  * skimage.feature.hog defaults: orientations=10, pixels_per_cell=(4,4),
    cells_per_block=(3,3), block_norm='L2-Hys'
  * PCA fitted on the training split only, 16 components
  * each PCA component standardised with the training mean/std

    python features_mnist.py [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common.mnist import load_mnist

CACHE = REPO / "dataset" / "mnist_hog_pca16.npz"


def hog_features(images: np.ndarray) -> np.ndarray:
    from skimage.feature import hog
    out = np.empty((len(images), 2250), dtype=np.float32)
    for i, img in enumerate(images):
        out[i] = hog(img.reshape(28, 28), orientations=10,
                     pixels_per_cell=(4, 4), cells_per_block=(3, 3),
                     block_norm="L2-Hys", feature_vector=True).astype(np.float32)
        if i and i % 2000 == 0:
            print(f"  hog {i}/{len(images)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if CACHE.exists() and not args.force and not args.limit:
        print(f"cache exists: {CACHE}")
        return

    tr_img, tr_y = load_mnist(kind="train")
    te_img, te_y = load_mnist(kind="test")
    if args.limit:
        tr_img, tr_y = tr_img[:args.limit], tr_y[:args.limit]
        te_img, te_y = te_img[:max(1, args.limit // 5)], te_y[:max(1, args.limit // 5)]

    t0 = time.time()
    print(f"hog train {len(tr_img)}")
    Htr = hog_features(tr_img)
    print(f"hog test {len(te_img)}")
    Hte = hog_features(te_img)
    print(f"hog done in {time.time() - t0:.1f}s, {Htr.shape[1]} dims")

    from sklearn.decomposition import PCA
    pca = PCA(n_components=16, svd_solver="full")
    Ztr = pca.fit_transform(Htr)
    Zte = pca.transform(Hte)

    mu = Ztr.mean(axis=0)
    sd = Ztr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (Ztr - mu) / sd
    Zte = (Zte - mu) / sd

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, train=Ztr.astype(np.float32), train_y=tr_y,
                        test=Zte.astype(np.float32), test_y=te_y,
                        pca_mean=pca.mean_.astype(np.float32),
                        pca_components=pca.components_.astype(np.float32),
                        std_mean=mu.astype(np.float32), std_sd=sd.astype(np.float32),
                        explained=pca.explained_variance_ratio_.astype(np.float32))
    print(f"explained variance {pca.explained_variance_ratio_.sum():.4f}")
    print(f"-> {CACHE}")


if __name__ == "__main__":
    main()
