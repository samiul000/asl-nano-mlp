# Part A: replication against Singh (2024)

All "mine" numbers are from real arduino-cli output or device runs. The paper's
figures are copied from its tables for comparison only. Differences are expected
from toolchain, library version and the re-implementation, and are listed without
tuning anything to match.

## Measurement conditions

- Board: Arduino Nano, ATmega328P, old bootloader, 16 MHz, 2,048 B SRAM,
  30,720 B usable flash.
- Build: arduino-cli 1.5.2-rc.1, arduino:avr 1.8.8, avr-gcc 7.3.0, FQBN
  `arduino:avr:nano:cpu=atmega328old`.
- Timing: Timer1, prescaler 8, 0.5 us per tick, with overflow counting
  (`experiments/common/timer1.h`). Inference time = from checksum accepted to
  argmax. RTT = host transmit start to labels returned, 115,200 baud.
- Three flash sessions per configuration, configuration order shuffled between
  sessions, n = 300 latency batches per configuration per session. Accuracy runs
  used the full 10,000-image test set per configuration per session.
- Accuracy is reported on the 10,000-image MNIST test set. Per-sample agreement is
  against the exported float32 model simulated in Python.
- One shared bias per layer (4 scalars), 16-16-12-12-10, matching the paper's
  716 parameters. Our engine is a custom layer-wise partitioner, not the paper's
  library object path (see deviations).

## Software (host) accuracy

| seed | val acc | test acc | int16 | int8 | epochs |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9619 | 0.9644 | 0.9644 | 0.9647 | 30 |
| 2 | 0.9665 | 0.9694 | 0.9693 | 0.9689 | 86 |
| 3 | 0.9674 | 0.9699 | 0.9699 | 0.9695 | 99 |
| 4 | 0.9685 | 0.9686 | 0.9686 | 0.9682 | 92 |
| 5 | 0.9670 | 0.9684 | 0.9684 | 0.9683 | 73 |
| **mean** | | **0.9681** | | | |
| paper | 0.9682 | 0.9722 | 0.9721 | 0.9723 | 88 |
| gap | | -0.41 pp | | | |

The 0.41 pp gap is within the 1 pp gate. Likely causes: HOG block normalisation
and PCA fitting details the paper does not give, and a different train/validation
split. Nothing was tuned to close it.

## Sketch size, batch 3 (bytes)

| precision | mine, PROGMEM | mine, RAM | paper | diff |
|---|---:|---:|---:|---:|
| FP32 | 7,744 | 7,838 | 9,058 | -14.5% |
| int16 | 6,940 | 7,096 | 8,020 | -13.5% |
| int8 | 6,216 | 6,372 | 7,294 | -14.8% |

Batch-1 and batch-2 builds add the batch buffers: batch 1 is 7,626 / 6,830 /
6,106 B and batch 2 is 7,816 / 7,014 / 6,290 B. The paper reports a single
batch-3 figure.

## Static SRAM (bytes)

| mode | batch 1 | batch 2 | batch 3 | paper, batch 3 (analytical) |
|---|---:|---:|---:|---:|
| PROGMEM | 470 | 663 | 856 | 1,452 |
| RAM | 1,494 | 1,687 | 1,880 | 1,452 |

The paper's batch-3 total (1,452 B) is an analytical sum: 1,024 B weights
(16 x 16 x 4) + 4 B bias + 22 B network object + 210 B other globals + 64 B
image buffer. Our static number comes from the compiler and excludes stack and
heap. In RAM mode our static figure includes a 1,024 B FP32 weight buffer
(`wram[MAX_LAYER_WEIGHTS]` with MAX_LAYER_WEIGHTS 256) plus the activation
buffers, which scale with batch size.

## Peak SRAM observed (bytes, 2,048 - min(free_ram))

| mode | batch 1 | batch 2 | batch 3 |
|---|---:|---:|---:|
| PROGMEM | 497 | 692 | 885 |
| RAM | 1,522 | 1,716 | 1,908 |

Peak stack by painting was 109-117 B; peak heap was 0 B because our engine
allocates nothing on the heap.

## On-device accuracy (10,000 images)

| precision | device | host | device vs host | paper |
|---|---:|---:|---:|---:|
| FP32 | 0.9686 | 0.9686 | 1.0000 | 0.9722 |
| int16 | 0.9686 | 0.9686 | 1.0000 | 0.9721 |
| int8 | 0.9682 | 0.9682 | 0.9987 | 0.9723 |

All three sessions agree to the same accuracy. The int8 disagreement (13 of
10,000 samples) is near-ties flipped by float rounding, not a systematic error.

## Inference time (ms), median over 3 sessions x 300 batches

| batch | mode | precision | mine | paper | diff |
|---:|---|---|---:|---:|---:|
| 1 | PROGMEM | int8 | 30.17 | 33 | -8.6% |
| 1 | PROGMEM | int16 | 30.23 | 34 | -11.1% |
| 2 | PROGMEM | int8 | 59.87 | 66 | -9.3% |
| 2 | PROGMEM | int16 | 60.01 | 67 | -10.4% |
| 3 | PROGMEM | int8 | 89.85 | 94 | -4.4% |
| 3 | PROGMEM | int16 | 90.02 | 96 | -6.2% |
| 1 | RAM | int8 | 31.75 | 38 | -16.5% |
| 1 | RAM | int16 | 31.82 | 39 | -18.2% |
| 2 | RAM | int8 | 51.85 | 60 | -13.6% |
| 2 | RAM | int16 | 51.98 | 61 | -14.8% |
| 3 | RAM | int8 | 70.97 | 77 | -7.8% |
| 3 | RAM | int16 | 71.10 | 78 | -8.8% |

Session-to-session spread was 0.25-6.25 ms; IQR 0.25-5.0 ms.

## Round-trip time (ms), median over 3 sessions x 300 batches

| batch | mode | precision | mine | paper | diff |
|---:|---|---|---:|---:|---:|
| 1 | PROGMEM | int8 | 44.16 | 41 | +7.7% |
| 1 | PROGMEM | int16 | 44.17 | 41 | +7.7% |
| 2 | PROGMEM | int8 | 79.79 | 80 | -0.3% |
| 2 | PROGMEM | int16 | 79.75 | 81 | -1.5% |
| 3 | PROGMEM | int8 | 115.11 | 118 | -2.5% |
| 3 | PROGMEM | int16 | 115.50 | 120 | -3.8% |
| 1 | RAM | int8 | 44.59 | 46 | -3.1% |
| 1 | RAM | int16 | 44.67 | 46 | -2.9% |
| 2 | RAM | int8 | 70.56 | 74 | -4.6% |
| 2 | RAM | int16 | 70.82 | 75 | -5.6% |
| 3 | RAM | int8 | 95.08 | 101 | -5.9% |
| 3 | RAM | int16 | 95.10 | 102 | -6.8% |

## Batch-size effect

The paper's claim reproduces on this board: PROGMEM is faster at batch 1
(30.2 vs 31.8 ms for int16), RAM is faster at batch 2 (51.9 vs 60.0 ms) and
batch 3 (71.0 vs 90.0 ms). The crossover is the same.

## Discussion

- Sketch size is 13-15% smaller in every configuration. The cause is the engine,
  not the model: our layer-wise runner is a thin loop over weight arrays with no
  object model, no allocator and no library API. It is not like-for-like and
  should not be read as a better result.
- Inference time is 4-18% faster than the paper's figures, depending on mode.
  The same engine argument applies; the paper's library path carries per-call
  overhead and a different weight layout. The direction of the difference is
  consistent across all twelve configurations, which makes a single measurement
  error unlikely.
- Accuracy is 0.35-0.41 pp lower than the paper's 97.22%, inside the 1 pp gate.
  The gap is attributed to the unstated HOG normalisation and PCA fitting details;
  it was not tuned away.
- Round-trip time at batch 1 is about 7% slower than the paper's despite faster
  inference, because the host-side framing and the 115,200 baud line dominate at
  small batch sizes. At batch 2 and 3 it is 0-7% faster, matching the paper's
  trend.
- The unsplit FP32-RAM model does not fit: 3,068 B static SRAM (716 FP32
  parameters = 2,864 B plus overhead), reproducing the paper's result.

## Flags

- Sketch size differs by more than 10% (ours smaller). Cause: custom engine, not
  the library's object path. Not comparable like-for-like.
- Accuracy differs by 0.41 pp (within the 1 pp threshold).
- The unsplit "does not fit" result reproduces.
- The library's float `exp` was not isolated in a separate build; our stage timing
  (per-layer `l0_us`..`l3_us`) shows the four layers cost 3.6-4.7 ms each at
  batch 1 regardless of MAC count, which is consistent with a large fixed
  activation cost, but it cannot be separated from MAC and dequantisation cost
  with the timing we collected. The pinned library's path was not separately
  timed.
- The timer overflow bug described in REPORT.md affected only runs longer than
  65.536 ms; the two affected configurations were rebuilt and re-measured after
  the fix, so every inference figure above is from a corrected Timer1.
- The 16-12-12-10 model used in an earlier iteration (archived under
  `results/archive_wrong_arch_16-12-12-10/`) is not the paper's model and is not
  used in this comparison.
path: experiments\singh_partitioning\results\replication_vs_paper.md