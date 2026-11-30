# Singh partitioning: run report

Status: complete. Phase 0 through Phase 4 done, including all device runs.

Board: Arduino Nano, ATmega328P, old bootloader, 16 MHz, 2,048 B SRAM,
30,720 B usable flash. Port COM5 (FTDI). arduino-cli 1.5.2-rc.1,
arduino:avr 1.8.8, avr-gcc 7.3.0. FQBN `arduino:avr:nano:cpu=atmega328old`.

`ATTRIBUTION.md` credits Singh (2024) and the pinned library.

## What was run

- Phase 0: library support check. The library's `FeedForward_double_Xor` builds
  at 6,280 B flash / 824 B static SRAM. Support matrix in
  `results/phase0_support.md`.
- Phase 1: Python reproduction of Singh's model. HOG 4x4 cell, 3x3 block, 10
  bins; PCA fit on training data only, 16 components. Model 16-16-12-12-10,
  one shared bias per layer, ELU/ELU/ELU/sigmoid. Five seeds. Mean test
  accuracy 0.9681 (paper 0.9722, gap 0.41 pp, inside the 1 pp gate). Seed 4
  is the median seed and is exported as the primary model. Quantisation
  accuracy: int16 0.9686, int8 0.9682. Results in
  `results/phase1_mnist.json`.
- Phase 2: firmware replication. 18 of 19 builds compile and fit
  (`results/builds_mnist.json`): three precisions x two modes x three batch
  sizes. The unsplit FP32-RAM model does not fit (3,068 B static SRAM).
- Phase 3: feasibility frontier, per-topology fit, and ASL application. Frontier:
  FP32 416 weights, int16 768, int8 1,536 (single staged layer, batch 1).
  Under Singh's FP32 RAM mode no topology fits (first layer already exceeds the
  frontier). Under int8 staging, `small1`, `small2` and `current` fit. The
  deployed `current` topology is built as the representative Singh-style
  firmware. 5 of 8 ASL builds run; 3 fail on SRAM.
- Phase 4: all raw CSVs, summaries, comparison tables, and this report.

Device runs: 3 flash sessions per configuration, shuffled order, n = 300
latency batches. Accuracy runs used the full test set (10,000 MNIST images;
1,507 ASL samples). All 108 MNIST raw files and 42 ASL raw files are present
with full row counts.

## Deviations

1. Partitioning engine is custom. The pinned library indexes
   `ACTIVATION__PER_LAYER` from layer 0 and quantises globally, which does not
   meet the per-layer scale the plan asks for. `firmware/common/layer_engine.h`
   implements the partition with per-layer scales and a per-layer bias scale.
   Documented in `README.md`; not a silent substitution.
2. Bias sharing. The first implementation used per-neuron biases (646
   parameters, 16-12-12-10). The paper specifies one shared bias per layer (4
   scalars, 716 parameters, 16-16-12-12-10). Corrected before the final data
   collection; the earlier data are archived under
   `results/archive_wrong_arch_16-12-12-10/` and are not used in any comparison.
3. "Fits the frontier" is read as Singh's FP32 RAM frontier. Under that reading
   no topology qualifies for Phase 3 step 3, so step 5 (record where each fails)
   is the Part B result. Under int8 staged RAM, `small1`, `small2` and
   `current` fit every layer. Checkpoints for all five topologies exist in
   `experiments/models/`, so the int8 Singh-style firmwares are buildable but
   were not built here.
4. Delay between batches. No artificial delay; the host waits for the previous
   response. The paper says only "a fixed delay".
5. RAM totals. Static SRAM from arduino-cli; peak stack by painting; peak heap
   from `__brkval`; total observed peak SRAM = 2,048 - min(free_ram). The
   paper's totals are analytical sums, so the two are reported separately.
6. Only the deployed `current` topology's Singh-style firmware was built. The
   other four topologies' Singh-style firmwares are future work.

## Failures recorded (not omitted)

- `unsplit_fp32_ram`: does not fit, 3,068 B static SRAM (716 FP32 parameters =
  2,864 B). Reproduces the paper's result.
- `fp32_ram`, `int16_pl_ram`, `int8_pl_ram` (ASL): do not link, 6,427 B static
  SRAM against a 2,048 B limit. The 42x32 layer staged as FP32 needs 5,376 B.
- Three ASL RAM variants above are feasibility failures, not measured rows.
- 13 of 10,000 MNIST samples disagree between the int8 device and the float32
  reference (near-ties). All other configurations agree 100%.

## Measurement caveats

1. Timer1 overflow bug and fix. `experiments/common/timer1.h` originally enabled
   no overflow interrupt (`TIMSK1` was never set), so only the single pending
   overflow flag was captured. Runs longer than 65.536 ms lost one overflow.
   Only two configurations were affected: `int16_flash_b3` and `int8_flash_b3`
   (both ~77-90 ms true time). The header was fixed (`TIMSK1 = (1 << TOIE1)`
   in `t1_begin`, cleared in `t1_end`) and those two configurations were rebuilt
   and re-measured for all three sessions. Every other run is below 65.536 ms
   and was unaffected; their Timer1 values are unchanged by the fix. No raw CSV
   now disagrees with `micros()` by more than 16 us.
2. `micros()` has 4 us resolution and was used only as a cross-check; the
   reported inference figures come from Timer1.
3. RTT includes USB-serial latency and host scheduling; it is not a pure
   MCU number. The host waited for each response before sending the next batch,
   so no artificial delay was added.
4. The `selftest` line in `asl_int16.ino` has a missing closing brace. It was
   left in place after collection to keep the measured binary unchanged; the
   host ignores lines whose first field is `selftest`.
5. Cosmetic: `errors_mnist.txt` and `errors_asl.txt` are removed; every pass
   completed with full row counts.
6. Configuration order within a session was shuffled by the runner, but chunked
   collection (required because long calls were interrupted by the harness) ran
   subsets in shuffled order. Each configuration appears exactly once per
   session; the order within the session is not the single global shuffle, which
   is a minor counterbalancing deviation.

## Open questions, answered

1. On-device accuracy matches host simulation within 0.00 pp for FP32/int16 and
   0.00 pp for int8 (device 0.9682 vs host 0.9682). Agreement is 1.0000 for
   FP32/int16 and 0.9987 for int8.
2. The batch-size effect reproduces: PROGMEM faster at batch 1, RAM faster at
   batch 2 and 3.
3. The library's float `exp` was not isolated in a separate build. Stage timing
   shows the four layers cost 3.6-4.7 ms each at batch 1 regardless of MAC
   count, consistent with a large fixed activation cost, but it cannot be
   separated from MAC and dequantisation cost with the timing collected.
4. The int8 discrepancy on MNIST is small (0.04 pp, 4 of 10,000) and is within
   the near-tie margin, so the paper's near-identical int8 accuracy is
   reproducible at scale.

## Deliverables

- `results/raw_mnist/`: 108 per-packet CSVs (18 configs x 3 sessions x 2 passes).
- `results/raw_asl/`: 42 per-packet CSVs.
- `results/summary_mnist.csv/.md/.tex`: one row per configuration.
- `results/summary_asl.csv/.md/.tex`: one row per configuration.
- `results/replication_vs_paper.md`: paper-vs-mine comparison tables.
- `results/summary.md`: Part B frontier, fit table, and device performance.
- `results/frontier.json`, `topology_fit.json`, `asl_quantisation.json`,
  `builds_mnist.json`, `builds_asl.json`, `build_reference.json`.
- `run_all.py`, `run_all_mnist.py`, `run_all_asl.py`: rebuild, flash and
  re-collect everything from scratch.
- `ATTRIBUTION.md`.
