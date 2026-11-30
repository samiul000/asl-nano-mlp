# Reproducibility

Everything needed to rebuild and re-measure Baseline C.

## Environment

| Item | Value |
|---|---|
| Repo commit | `26a236ec017fc1bfc92811fe2183fc13aab758d5` |
| Board | Arduino Nano, ATmega328P, 16 MHz, 2,048 B SRAM, 30,720 B usable flash |
| Serial | COM5, old bootloader (FQBN `arduino:avr:nano:cpu=atmega328old`) |
| arduino-cli | 1.5.2-rc.1 (`fef6e48df`) |
| Core | `arduino:avr` 1.8.8 |
| Compiler | avr-gcc 7.3.0 |
| Optimization | `-Os` (arduino-cli default), identical for every build |
| Host python | 3.11 (`C:\Program Files\Python311\python.exe`) |

The board was briefly absent mid-session; the toolchain still built every
configuration during that window. The device runs below were completed after it
re-appeared on COM5.

## Checkpoint and model

- Checkpoint: `model.pt`, topology 42-32-16-5, about 1,989 parameters, int16.
- Weights shipped as `firmware/sign_language_nano/model.h`, SHA-256
  `212ec3dee50604313c69dd4427d4ccd8c1fcb463f053cd6e1919f4f61bcbe2d2`.
- Baseline C compiles a byte-identical copy at
  `block_buffer_baseline/firmware/block_buffer/model.h`. Verify with
  `Get-FileHash -Algorithm SHA256`.

## Model conversion

None. Baseline C reuses the reference int16 checkpoint as-is. The block size is the
only build variable.

## Build

```powershell
$cli = "$env:USERPROFILE\bin\arduino-cli.exe"
foreach ($k in 1,2,4,8) {
  & $cli compile --fqbn arduino:avr:nano:cpu=atmega328old `
    --build-property "compiler.cpp.extra_flags=-DBLOCK_K=$k" `
    block_buffer_baseline\firmware\block_buffer 2>&1 |
    Tee-Object block_buffer_baseline\results\build_logs\k${k}_compile.txt
}
# reference (instrumented copy, same probes as TinyMaix)
& $cli compile --fqbn arduino:avr:nano:cpu=atmega328old `
  block_buffer_baseline\firmware\reference 2>&1 |
  Tee-Object block_buffer_baseline\results\build_logs\reference_compile.txt
```

Expected reports:

| Build | Flash | Static SRAM |
|---|---|---|
| reference (instrumented) | 22,486 | 1,033 |
| K=1 | 22,620 | 1,121 |
| K=2 | 22,798 | 1,205 |
| K=4 | 22,800 | 1,373 |
| K=8 | 22,800 | 1,709 (low-memory warning) |

The plain serial-only timing build (`experiments/firmware/sign_language_nano_timing`)
compiles to 22,368 B / 1,027 B; the 118 B / 6 B difference is the shared stack-paint
and `total_us` instrumentation.

## Correctness gate (host)

```powershell
& "C:\Program Files\Python311\python.exe" block_buffer_baseline\validate_block.py
```

Parses `model.h`, runs direct and block forward passes over `dataset/test.csv`, and
requires identical logits and predictions for every K. Writes
`results/validate_block.json`.

## Device run

```powershell
& "$env:USERPROFILE\bin\arduino-cli.exe" compile --upload -p COM5 `
  --fqbn arduino:avr:nano:cpu=atmega328old `
  --build-property compiler.cpp.extra_flags=-DBLOCK_K=1 `
  block_buffer_baseline\firmware\block_buffer

& "C:\Program Files\Python311\python.exe" block_buffer_baseline\bench\run_bench.py --pass accuracy --label k1
& "C:\Program Files\Python311\python.exe" block_buffer_baseline\bench\run_bench.py --pass latency  --label k1 --n 300
```

Repeat for the reference (`--label reference`, flash
`block_buffer_baseline/firmware/reference`) and for K = 2, 4, 8.

## Measurement methodology

- Flash and static SRAM: from the `arduino-cli compile` report (`Sketch uses ...`,
  `Global variables use ...`). Reproducible by recompiling.
- Model flash: 4,296 B published int16 weight/scale/bias bytes.
- Accuracy: every `dataset/test.csv` sample sent once; predicted sign recorded.
  `prediction_agreement` is per-sample agreement with the reference run.
- Latency: `micros()` around `mlp_infer()`; the flash-to-SRAM copy is inside it.
  300 inferences. Softmax is timed separately (`sm_us`) and excluded from the
  inference boundary. End-to-end is `total_us + sm_us`; `prep_us` is 0 for both
  builds (the int16 input needs no preprocessing), so end-to-end is `infer + softmax`.
- Peak SRAM: `2048 - min free RAM` over the latency log, ignoring the pre-first
  report zero. This is reported as its own column and is an understatement, because
  free RAM is read after the stack unwinds.
- Stack high-water: the boot-time stack paint (`paint_stack` fills free RAM above
  the heap with a sentinel; `measure_stack` finds the deepest overwritten byte).
  Reported separately from `peak_sram_bytes`; covers the deepest in-inference call
  path. The meaningful headroom is `2048 - (static_sram_bytes + stack_high_water_bytes)`.
- Build the CSV: `python block_buffer_baseline/bench/analyze_bench.py`.

## Response formats

- Reference (instrumented):
  `{sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,peak_stack}`.
- Baseline C: the same eleven fields, then `copy_us,block_k,alloc_bytes`.
- `bench/run_bench.py` parses both.

## CSV fields

`runtime, block_neurons, buffer_bytes, topology, precision, build_id, flash_bytes,
model_flash_bytes, static_sram_bytes, peak_sram_bytes, stack_high_water_bytes,
inference_mean_us, inference_median_us, inference_std_us, inference_min_us,
inference_max_us, test_accuracy, prediction_agreement, prep_mean_us,
end_to_end_mean_us, copy_time_included, softmax_included, build_success,
runtime_success, notes`.

`stack_high_water_bytes`, `prep_mean_us`, and `end_to_end_mean_us` extend the field
list at `Block_Buffer_EXP.md` line 227 so static SRAM, the stack high-water, and the
end-to-end boundary are reported separately rather than folded into one peak figure.
Unavailable fields are blank.
