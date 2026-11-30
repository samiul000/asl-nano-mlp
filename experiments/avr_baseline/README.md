# Optimised AVR baselines

Implements `optimised_avr_baseline_exp.md`. The firmware is a parameterised
build of one sketch, so every cell of the matrix is a separate compiled binary
with its own size record.

## Firmware

`firmware/asl_int16/asl_int16.ino`, built for
`arduino:avr:nano:cpu=atmega328old`. The network, weights, 0..1000 input
encoding, serial request and output stages are the shipped int16 reference.
Two differences are deliberate:

- serial-only, no OLED (the 22,486 B shipped image includes the display path);
- every variant reports 17 timing and memory fields, including Timer1 ticks
  (0.5 us per tick at 16 MHz).

Build knobs:

| macro | values | meaning |
|---|---|---|
| `KERNEL` | 0, 1, 2, 3 | reference loops, pointer walk, unrolled C, inline asm |
| `UNROLL` | 2, 4, 8 | K2 only |
| `BLOCK_K` | 0..8 | 0 = no block buffering; otherwise rows per `memcpy_P` block |
| `COPY_ASM` | 0, 1 | C copy or an asm copy for the block buffer |

K4 (activation held in registers or a packed SRAM buffer) is optional in the
spec and was not built. The third-party adapter phase is also not built. Both
are left out rather than half-implemented; the matrix records 24 variants that
do exist.

## Build matrix

`matrix.json` defines 24 variants: K0-K3, the `-O2`/`-O3`/`-O3 -funroll-loops`
sweep, and B0/B1/B2 block buffering at K = 1, 2, 4, 8. `build.py` compiles each
one and parses arduino-cli's own flash and static SRAM report into
`results/builds.json`; the full compiler logs go to `results/build_logs/`.

Representative sizes:

| variant | flash B | static SRAM B |
|---|---:|---:|
| `k0` | 11,188 | 736 |
| `k1` | 11,188 | 736 |
| `k3` | 11,428 | 752 |
| `b2_k8` | 11,650 | 1,424 |
| `k0_o3` | 19,470 | 736 |
| `k0_o3unroll` | 22,426 | 736 |

`-O3` and `-funroll-loops` are included as measured counter-examples: they
inflate flash well past the K0 baseline without changing the algorithm.

Disassembly for all 24 builds is in `results/asm/`. The K3 inner loop at
`0x14d8`-`0x1504` in `k3.lst` contains `lpm r20, Z+`, `lpm r21, Z+`, `mulsu`
and `muls`, which is the intended sequence.

## Arithmetic check

K3 was checked against a register-level Python model over 500,000 random
`(x, w, acc)` triples before any device use. The boot self-test in K3 and the
asm-copy builds also compares the asm result with the C kernel. These are host
and boot checks; the device gate is still the full 1,507-sample agreement run.

## Running

```
python experiments/avr_baseline/build.py
python experiments/avr_baseline/run_all.py --port COM5 --sessions 3 --n 300
python experiments/avr_baseline/analyze.py
```

`run_all.py` uploads each variant, runs the full test split for accuracy and
300 latency requests, and repeats the matrix in three shuffled sessions. Any
upload or pass failure is written to `results/errors.txt`; it is not skipped.
`analyze.py` writes `results/summary.csv`, `summary.md` and
`summary_table.tex`. Empty cells mean the run is missing.

Status: all 24 builds compile. No device measurements exist yet. The gate that
must pass first is 100% argmax agreement with K0 on the full test split.
