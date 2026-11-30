# TinyMaix baseline for the ATmega328P ASL MLP

Baseline B: deploy the ASL gesture MLP (42-32-16-5) on an Arduino Nano with
TinyMaix, and compare it with the repository's direct-flash inference firmware.
The experiment spec is `../TinyMaix_EXP.md`.

## Status

| Phase | What | State |
|-------|------|-------|
| 1 | Reference/interface review, upstream pin | done |
| 2 | Official TinyMaix ATmega328P example compiled | done (12,174 B flash; not run) |
| 3 | ASL model converted to int8 `.tmdl` and verified in software | done |
| 4 | ASL TinyMaix firmware compiled for the Nano | done (10,262 B flash) |
| 5 | On-device latency, peak SRAM, live accuracy | done (see benchmark CSV) |

All phases are complete. Phases 4-5 ran on a physical Arduino Nano over COM5;
the board uses the old bootloader, so it was built/flashed with
`arduino:avr:nano:cpu=atmega328old` (57600 baud upload).

## Layout

```
tinymaix_baseline/
  upstream/                 pinned TinyMaix commit (unmodified; see UPSTREAM_PIN.md)
  UPSTREAM_PIN.md           commit + per-file SHA-256 of the vendored tree
  convert/                  checkpoint -> int8 .tmdl (TensorFlow path and numpy fallback)
    export_weights.py       model.pt -> weights.npz (float baseline gate)
    build_tflite.py         Keras rebuild + int8 TFLite PTQ (official path, step 1)
    to_tmdl.py              official reader + tmdl_pack -> asl_int8.tmdl (step 2)
    quantize_int8.py        numpy-only quantizer (fallback, no TensorFlow)
    tmdl_pack.py            .tmdl packer; adds FC activation in the reserve word
    verify_int.py           integer-exact simulation over the test split
    test_tmdl_pack.py       packer/parser round-trip self-check
  firmware/
    tinymaix_mnist_gateway/ unmodified official example (Phase 2 gate)
    tinymaix_asl/           ASL deployment: sketch + tm_model.cpp adapter + model
  bench/
    run_bench.py            serial harness (accuracy pass, latency pass)
    analyze_bench.py        build+serial logs -> results/tinymaix_benchmark.csv
  results/
    tinymaix_benchmark.csv  deliverable benchmark table
    verify_int.json         int8 accuracy / agreement (software gate)
    device_accuracy.json    on-device accuracy, per-class recall, confusion matrix
    build_logs/             compiler output, TensorFlow install log
    serial_logs/            raw device logs (accuracy + latency passes)
```

## Pipeline

```
model.pt ──export_weights.py──> weights.npz ──build_tflite.py──> asl_tflite.tflite
                                                                      │
                                          to_tmdl.py (official reader) │
                                                                      v
                        asl_int8.tmdl + asl_int8.h  ──> firmware/tinymaix_asl
                                                                      │
                                       verify_int.py ─────────────────┘
                                       (soft gate before flashing)
```

`quantize_int8.py` is the no-TensorFlow fallback; it produced a model with the
same size and the same predictions as the TensorFlow path (5 bytes differ out of
2624).

## Build and run

Compiler and toolchain: `arduino-cli` 1.5.2, core `arduino:avr` 1.8.8,
`avr-gcc` 7.3.0. Compile with FQBN `arduino:avr:nano:cpu=atmega328`; for a Nano
with the old bootloader, use `arduino:avr:nano:cpu=atmega328old` (57600 baud) to
upload. The binary is identical either way.

```powershell
# compiler gate
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328 `
  tinymaix_baseline/firmware/tinymaix_asl

# upload + run (old bootloader shown)
arduino-cli compile --upload -p COM5 --fqbn arduino:avr:nano:cpu=atmega328old `
  tinymaix_baseline/firmware/tinymaix_asl

# model conversion (official path)
python tinymaix_baseline/convert/build_tflite.py --weights ... --data ... --out ...
python tinymaix_baseline/convert/to_tmdl.py --tflite ... --out convert/asl_int8
python tinymaix_baseline/convert/verify_int.py --tmdl convert/asl_int8.tmdl --data ... --ref ...

# benchmark over serial
python tinymaix_baseline/bench/run_bench.py --pass accuracy --label asl_int8
python tinymaix_baseline/bench/run_bench.py --pass latency  --label asl_int8 --n 300
python tinymaix_baseline/bench/analyze_bench.py
```

Full details in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Comparison with the
reference firmware (accuracy reconciled, memory, inference vs end-to-end latency,
stack high-water): [COMPARISON.md](COMPARISON.md). Known problems and failed
attempts: [LIMITATIONS.md](LIMITATIONS.md). The consolidated write-up is
[../TinyMaix_Results.md](../TinyMaix_Results.md); the accuracy reconciliation and
the controlled quantization comparison are in [../crosscheck/](../crosscheck/).
