# Baseline C: block-buffered weight loading

Baseline C tests one alternative to direct-flash weight access for the 42-32-16-5
ASL MLP on the ATmega328P: copy a bounded block of output-neuron weight rows from
`PROGMEM` into an SRAM buffer with `memcpy_P`, then run the multiply-accumulate
against the SRAM copy. The int16 model, arithmetic, preprocessing, and timing
boundary match the direct-flash reference exactly. The block size K is the only
independent variable.

Spec: `../Block_Buffer_EXP.md`. Plan: `../Block_Buffer_Plan.md`.

## Status

| Phase | What | State |
|-------|------|-------|
| 1 | Reference report, compile, baseline capture | done |
| 2 | Block-buffered firmware | done |
| 3 | Compile-time sweep K = 1, 2, 4, 8 | done |
| 4 | Correctness validation | done (every K matches the reference on all 1,507 samples) |
| 5 | On-device memory and timing | done |
| 6 | Controls | held |
| 7 | Deliverables | done |
| 8 | Analysis | done |

## Result

Block buffering is slower than direct flash at every K, and uses more SRAM.

| Build | K | Buffer B | Flash B | Static SRAM B | Stack HWM B | Static+stack B | Infer mean us | End-to-end us | vs ref |
|---|---|---|---|---|---|---|---|---|---|
| reference | - | 0 | 22,486 | 1,033 | 101 | 1,134 | 10,668.8 | 11,651.7 | - |
| block | 1 | 84 | 22,620 | 1,121 | 97 | 1,218 | 12,824.6 | 13,809.8 | +20.2% |
| block | 2 | 168 | 22,798 | 1,205 | 97 | 1,302 | 12,839.4 | 13,824.9 | +20.3% |
| block | 4 | 336 | 22,800 | 1,373 | 97 | 1,470 | 12,626.1 | 13,611.2 | +18.3% |
| block | 8 | 672 | 22,800 | 1,709 | 97 | 1,806 | 12,510.8 | 13,496.2 | +17.3% |

Accuracy is 0.8905 for every build and every K, with 100 percent prediction
agreement against the reference (1,507 samples). Latency falls as K grows, but no
K beats direct flash. The copy alone costs 2,229 us at K=8, more than the total
penalty, so the buffered MAC is cheaper than the direct-flash MAC and the copy
wipes out the gain.

Static SRAM and the stack high-water mark are reported separately. The loop-sampled
`2048 - min free RAM` peak (the repository's usual number) reads about 20 B above
static SRAM and is not a verified maximum stack. K=8 leaves 339 bytes of static
SRAM, compiles with a low-memory warning, and still ran the full workload; its
measured static + stack is 1,806 B, 242 B of headroom.

Full reasoning in [ANALYSIS.md](ANALYSIS.md), caveats in
[LIMITATIONS.md](LIMITATIONS.md), environment in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md), reference report in
[REFERENCE.md](REFERENCE.md).

## Layout

```
block_buffer_baseline/
  REFERENCE.md            reference implementation report (Phase 1)
  validate_block.py       host correctness gate (direct vs block)
  firmware/reference/     instrumented int16 reference (same probes as TinyMaix)
  firmware/block_buffer/  block_buffer.ino + model.h (copy of the reference)
  bench/run_bench.py      serial harness (reference + Baseline C)
  bench/analyze_bench.py  builds the benchmark CSV
  results/
    block_buffer_benchmark.csv   deliverable table
    validate_block.json          host gate result
    build_logs/                  per-build compiler reports
    serial_logs/                 raw device logs
```

`firmware/block_buffer/model.h` and `firmware/reference/model.h` are byte-for-byte
copies of `firmware/sign_language_nano/model.h` (SHA-256
`212ec3dee50604313c69dd4427d4ccd8c1fcb463f053cd6e1919f4f61bcbe2d2`). The shipped
reference firmware is not modified. `firmware/reference/` is a copy of the
serial-only timing probe (`experiments/firmware/sign_language_nano_timing`) plus the
same instrumentation the TinyMaix probe carries: stack paint and a `total_us` field.
The inference arithmetic is unchanged.

## Build

Toolchain: arduino-cli 1.5.2-rc.1, core `arduino:avr` 1.8.8, avr-gcc 7.3.0,
`-Os` default. On this board (old bootloader) the FQBN is
`arduino:avr:nano:cpu=atmega328old`.

```powershell
# compile one K
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328old `
  --build-property compiler.cpp.extra_flags=-DBLOCK_K=4 `
  block_buffer_baseline/firmware/block_buffer

# flash and run
arduino-cli compile --upload -p COM5 --fqbn arduino:avr:nano:cpu=atmega328old `
  --build-property compiler.cpp.extra_flags=-DBLOCK_K=4 `
  block_buffer_baseline/firmware/block_buffer

# harness
python block_buffer_baseline/validate_block.py
python block_buffer_baseline/bench/run_bench.py --pass accuracy --label k4
python block_buffer_baseline/bench/run_bench.py --pass latency  --label k4 --n 300
python block_buffer_baseline/bench/analyze_bench.py
```
