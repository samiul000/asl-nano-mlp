# Dataset

Landmark features for static fingerspelling of the five vowels (A–E), captured with
MediaPipe Hands and reduced to 42 integers per sample.

## Features

`x1 … x42` encode the 21 hand landmarks as `(x, y)` pairs:

1. Landmarks are translated so the wrist (landmark 0) is the origin.
2. Coordinates are divided by the hand's bounding-box span.
3. Values are min–max normalised to `[0, 1]` and mapped to integers `0 … 1000`.

The transform lives in `src/features.py` (`normalize_and_encode`), so any landmark
source can be converted to the same representation.

## Files

| File | Rows | Columns | Description |
| ---- | ---- | ------- | ----------- |
| `raw/A.csv … raw/E.csv` | 2,005 / 2,010 / 2,022 / 2,000 / 2,000 | `timestamp, x1 … x42` | Raw captures, one file per class |
| `train.csv` | 7,025 | `x1 … x42, label` | Training split (70 %) |
| `val.csv` | 1,505 | `x1 … x42, label` | Validation split (15 %) |
| `test.csv` | 1,507 | `x1 … x42, label` | Held-out test split (15 %) |
| `mnist_hog_pca16.npz` | — | — | Pre-processed MNIST/HOG features used by the MNIST replication experiments |

`label` is the class letter (`A … E`). Raw captures include a Unix timestamp
because they were recorded live; the timestamp is dropped when the splits are written.

## Regenerating

```bash
python src/collect_data.py --target 2000 --rate 7 --conf 0.7
```

Press `Q` in the collector window to write `train.csv`, `val.csv` and `test.csv`
from the raw captures. The MNIST files used by the baseline experiments are
downloaded separately and are not committed (see `.gitignore`).
