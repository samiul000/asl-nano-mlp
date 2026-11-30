# Models

`hand_landmarker.task` is the MediaPipe Hands model used by `src/collect_data.py`
and `src/stream.py` to turn camera frames into 21 hand landmarks. It is a binary
asset and is **not** committed to the repository.

## Download

```bash
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

PowerShell equivalent:

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

The trained classifier is not stored here either: `python src/train.py` writes
`model.pt` to the repository root, and the export scripts (`src/export*.py`)
convert it to the C headers placed in `firmware/`.

Checkpoints from the topology and seed sweeps are kept in `experiments/models/`
(5 topologies × 5 seeds); that directory is excluded from the release.
