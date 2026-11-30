# Reproducibility

Exact environment, model format, and commands used to build the TinyMaix
baseline. Everything here was run on this machine; nothing in the pipeline
depends on a network resource except the initial TensorFlow install and the
upstream TinyMaix checkout that is now vendored.

## Hardware

| Item | Value |
|------|-------|
| Board | Arduino Nano |
| MCU | ATmega328P |
| Clock | 16 MHz |
| SRAM | 2,048 B |
| Flash | 32,768 B nominal (30,720 B usable) |
| USB-serial | CH340-class, driver-provided COM port |

The board was attached as COM5. It has the old Arduino bootloader, so uploads
use the `arduino:avr:nano:cpu=atmega328old` FQBN (57600 baud) rather than
`cpu=atmega328` (115200). The compiled binary is identical either way; only the
upload speed differs.

## Software

| Tool | Version | Path |
|------|---------|------|
| OS | Windows | (repository root) |
| arduino-cli | 1.5.2-rc.1 | `%USERPROFILE%\bin\arduino-cli.exe` (not on PATH) |
| arduino:avr core | 1.8.8 | `%LOCALAPPDATA%\Arduino15\packages\arduino\hardware\avr\1.8.8` |
| avr-gcc | 7.3.0 | bundled with the core |
| FQBN | `arduino:avr:nano:cpu=atmega328` | - |
| Python (TensorFlow) | 3.11.4 | `%USERPROFILE%\.venvs\tm-tf214\Scripts\python.exe` |
| tensorflow-cpu | 2.14.1 | venv |
| keras | 2.14.0 | venv |
| numpy | 1.26.4 | venv |
| pillow | 13.0.0 | venv |
| Python (numpy fallback, Torch export) | 3.11 | `C:\Program Files\Python311\python.exe` |

The two Python environments exist because TensorFlow is pinned at 2.14 and the
Torch/numpy scripts run on the system interpreter. The TensorFlow install log is
`results/build_logs/tf_install.log`.

## Runtime under test

| Item | Value |
|------|-------|
| Runtime | TinyMaix (sipeed/TinyMaix) |
| Commit | `0532eceb92097dc97fb39b1d01a41f6736eb51bb` |
| Commit date | 2025-02-05 |
| Vendored tree | `tinymaix_baseline/upstream/` |
| Per-file hashes | `tinymaix_baseline/UPSTREAM_PIN.md` |

The vendored tree is unmodified. Only `checkout` was performed, not a checkout
of a moving branch. The AVR example at
`upstream/examples/mnist_arduino/` is the Phase 2 gate and is also unmodified.

## Model format and precision

| Item | Value |
|------|-------|
| Source | `model.pt` (42-32-16-5 ASL MLP) |
| Float accuracy | 0.8958195089581951 (matches the reference checkpoint) |
| Intermediate | int8 TFLite, 4,392 B, PTQ calibrated on `dataset/train.csv` |
| TFLite int8 accuracy | 0.9236894492368944 |
| Final artifact | `convert/asl_int8.tmdl`, 2,624 B |
| `.tmdl` layer types | `TML_FC` x3, `TML_RESHAPE` |
| Activations | hidden layers ReLU, stored in the FC `reserve` word |
| Quantization | per-tensor weight scale (`w_scale_n=1`), input scale 3.92157, zero point -128 |
| Buffer | `mdl_buf_len` 80 B, `lbuf_len` 1,728 B |

The `.tmdl` byte layout follows upstream `tflite2tmdl.py` except for one
extension: the fused FC activation is written into the body's spare `reserve`
word (upstream writes 0 and `tml_fc` ignores it). The packer is
`convert/tmdl_pack.py`; the extension is documented at the top of that file and
in `convert/asl_int8.json` (`acts`). The on-device adapter reads the field in
`tml_fc_progmem`.

## Pipeline

Run from the repository root. Paths are relative to the repository root.

### 1. Float baseline gate (system Python)

```powershell
& "C:\Program Files\Python311\python.exe" tinymaix_baseline\convert\export_weights.py `
  --model model.pt --data dataset --out tinymaix_baseline\convert
```

Writes `weights.npz`, `weights.json`. Confirms the rebuilt float model matches
the reference checkpoint (`matches_reference: true`).

### 2. int8 TFLite (TensorFlow venv)

```powershell
& "%USERPROFILE%\.venvs\tm-tf214\Scripts\python.exe" tinymaix_baseline\convert\build_tflite.py `
  --weights tinymaix_baseline\convert\weights.npz `
  --data dataset `
  --out tinymaix_baseline\convert\asl_tflite.tflite
```

Rebuilds the Keras model, runs int8 post-training quantization with
`dataset/train.csv` as the representative set, and prints the input scale and
zero point.

### 3. Pack the .tmdl (official reader)

```powershell
& "%USERPROFILE%\.venvs\tm-tf214\Scripts\python.exe" tinymaix_baseline\convert\to_tmdl.py `
  --tflite tinymaix_baseline\convert\asl_tflite.tflite `
  --out tinymaix_baseline\convert\asl_int8
```

Uses the unmodified `upstream/tools/tflite_reader.py`, packs with `tmdl_pack`,
and writes `asl_int8.tmdl`, `asl_int8.h`, `asl_int8.json`. It also emits
`asl_int8_stock.tmdl` (activation dropped) so the ReLU-gap byte diff is
demonstrated, not asserted.

### 4. numpy fallback (optional, no TensorFlow)

```powershell
& "C:\Program Files\Python311\python.exe" tinymaix_baseline\convert\quantize_int8.py `
  --weights tinymaix_baseline\convert\weights.npz --data dataset `
  --out tinymaix_baseline\convert\asl_int8_numpy
```

### 5. Software verification

```powershell
& "%USERPROFILE%\.venvs\tm-tf214\Scripts\python.exe" tinymaix_baseline\convert\verify_int.py `
  --tmdl tinymaix_baseline\convert\asl_int8.tmdl --data dataset `
  --ref output\dataset_f_raw_predictions.csv --out tinymaix_baseline\results\verify_int.json
```

Parses the `.tmdl` and runs an integer-exact simulator over all 1,507 test
samples. Writes accuracy and float-agreement. The packer/parser round-trip is
checked by `convert/test_tmdl_pack.py`.

### 6. Compile

```powershell
& "%USERPROFILE%\bin\arduino-cli.exe" compile `
  --fqbn arduino:avr:nano:cpu=atmega328 `
  tinymaix_baseline\firmware\tinymaix_asl
```

Expected: `Sketch uses 10262 bytes (33%) ... Global variables use 1016 bytes
(49%) ... leaving 1032 bytes`. The log is `results/build_logs/asl_compile.txt`.

The Phase 2 gate is the same command against
`tinymaix_baseline\firmware\tinymaix_mnist_gateway`
(`results/build_logs/mnist_gateway_compile.txt`).

### 7. Device run

Run with the board attached as COM5 (old bootloader FQBN shown). This is what
produced the numbers in the benchmark CSV:

```powershell
& "%USERPROFILE%\bin\arduino-cli.exe" compile --upload -p COM5 `
  --fqbn arduino:avr:nano:cpu=atmega328old `
  tinymaix_baseline\firmware\tinymaix_asl

& "C:\Program Files\Python311\python.exe" tinymaix_baseline\bench\run_bench.py `
  --pass accuracy --label asl_int8
& "C:\Program Files\Python311\python.exe" tinymaix_baseline\bench\run_bench.py `
  --pass latency  --label asl_int8 --n 300
```

`run_bench.py` auto-detects the port via `serial.tools.list_ports`; pass
`--port COMx` to override. Raw device responses land in
`results/serial_logs/`. The accuracy pass sends every test sample once; the
latency pass sends a fixed vector 300 times.

### 8. Rebuild the benchmark table

```powershell
& "C:\Program Files\Python311\python.exe" tinymaix_baseline\bench\analyze_bench.py
```

Reads the build log and the serial logs and writes
`results/tinymaix_benchmark.csv` with the field list from `TinyMaix_EXP.md` line
172, extended with `stack_high_water_bytes`, `prep_mean_us`, and
`end_to_end_mean_us` so static SRAM, the stack high-water, and the end-to-end
boundary are reported separately. Missing measurements stay blank.

The direct-flash int16 row is re-measured in the same session from
`block_buffer_baseline/firmware/reference/` (serial logs under
`block_buffer_baseline/results/serial_logs/`), not copied from a published run.
The published full-OLED row is mentioned only in the notes, and is not used as a
fresh reference number.

### 9. Cross-checks (accuracy reconciliation and quantization ablation)

```powershell
& "C:\Program Files\Python311\python.exe" crosscheck\accuracy_crosscheck.py
& "C:\Program Files\Python311\python.exe" crosscheck\quant_granularity.py
```

`accuracy_crosscheck.py` evaluates the float model, the int16 firmware path, and the
int8 TinyMaix model on the same split and writes the accuracies, the agreement
matrix, and the exact samples where the TinyMaix device run disagrees with its own
software reference (`crosscheck/accuracy_crosscheck.json`).
`quant_granularity.py` writes the controlled quantization comparison to
`crosscheck/quant_granularity.json`.

## Measurement methodology

- **Flash / static SRAM**: taken from the `arduino-cli compile` report,
  `Sketch uses N bytes` and `Global variables use N bytes`. Reproducible by
  recompiling.
- **Model data size**: `model_size` from `convert/asl_int8.json`, cross-checked
  against the `.tmdl` file length (2,624 B).
- **Test accuracy / agreement**: the on-device run sends each
  `dataset/test.csv` sample (1,507) once and records the predicted class.
  Prediction agreement is against `results/dataset_f_raw_predictions.csv` (the
  float reference predictions). The software gate (`verify_int.py`,
  `results/verify_int.json`) reproduces the on-device accuracy to within 0.0013
  and is the pre-flash check.
- **Latency**: `micros()` around `tm_run()` only, excluding input quantization.
  The device firmware also reports `total_us` (preprocess included), per-layer
  times, a `free_ram` sample, and a stack-paint peak. 300 inferences are timed;
  the reported spread is 12 us.
- **Peak SRAM**: two separate figures. `2048 - min free RAM` is the repository's
  definition (`results/dataset_e_memory.csv`), sampled at loop level; it understates
  the true peak because free RAM is read after the stack unwinds. The stack-paint
  high-water (129 B here, and 101 B for the reference, from the identical routine)
  covers the deepest in-inference call path. The two are never combined. The
  meaningful headroom is `2048 - (static + stack)`.
- **End-to-end**: `total_us + sm_us`, from the raw features in RAM to the predicted
  class after softmax. For TinyMaix that includes the 2,812 us input quantization;
  for the int16 reference `prep_us` is 0.
- **Timing boundary**: `tm_run()` matches the reference's `mlp_infer()`. The
  reference excludes softmax; TinyMaix's output layer produces logits, so both
  boundaries are pre-softmax. The reference figures used in the comparison are
  re-measured this session, not the published 10,710 us.

## Environment gotchas encountered

- The TensorFlow install is a ~284 MB `tensorflow_intel` wheel that downloads at
  under 1 MB/s and looks hung. It completed on a second run that installed
  TensorFlow alone.
- arduino-cli rejects a sketch whose `.ino` name differs from its folder name.
  The vendored MNIST example's `.ino` was renamed to match
  `tinymaix_mnist_gateway`.
- arduino-cli is not on `PATH`; all commands above use the full path.
- Edit `convert/asl_int8.*` only by re-running `to_tmdl.py`. The numpy fallback
  is a separate artifact set (`asl_int8_numpy.*`).
