# Cross-checks

Two scripts that reconcile the accuracy numbers across the baselines and test the
cause of the int8 accuracy difference. Both run on the same held-out split,
`dataset/test.csv` (1507 samples), and both write a JSON report next to themselves.

## accuracy_crosscheck.py

Evaluates three models on the same split and reports accuracy, every pairwise
prediction agreement, and the exact mismatches:

| Model | Source |
|---|---|
| float | float32 checkpoint (`tinymaix_baseline/convert/weights.npz`) |
| int16 firmware path | integer forward pass over `firmware/sign_language_nano/model.h` |
| int8 TinyMaix | integer simulation of `convert/asl_int8.tmdl`, plus the device run |

Output `accuracy_crosscheck.json`:

- `accuracy`: one entry per model, device runs included.
- `agreement_matrix`: prediction agreement between every pair.
- `tinymaix_device_vs_software_reference`: the samples where the device disagrees
  with its own integer simulation (the quantized software reference), with ground
  truth and both predictions.
- `int16_device_vs_simulation`: the same for the int16 reference (expected zero).

This is what separates the three figures: the float model (0.8958), the
firmware-faithful int16 path (0.8905, the primary device-to-device number), and the
TinyMaix int8 model (0.9237).

## quant_granularity.py

A controlled comparison that changes one variable at a time, on the same split and
the same calibration set (`dataset/train.csv`):

| Weights | Evaluation | Accuracy |
|---|---|---|
| float | float matmul | 0.8958 |
| int8 per-row | dequantised-float matmul | 0.8845 |
| int8 per-tensor | dequantised-float matmul | 0.9210 |
| int8 per-tensor | full-integer (TinyMaix path) | 0.9224 |

The per-row row reproduces the repository's published int8 accuracy (the script
asserts this). Comparing rows 2 and 3 isolates weight granularity; comparing 3 and 4
isolates the activation handling. On this split the granularity accounts for most of
the gain, so the int8 advantage is a property of the quantization scheme, not of
TinyMaix as a runtime.

## Run

```powershell
& "C:\Program Files\Python311\python.exe" crosscheck\accuracy_crosscheck.py
& "C:\Program Files\Python311\python.exe" crosscheck\quant_granularity.py
```

`accuracy_crosscheck.py` reads the device logs from
`block_buffer_baseline/results/serial_logs/` and
`tinymaix_baseline/results/serial_logs/`; without them the device rows are omitted
and the host rows still run.
