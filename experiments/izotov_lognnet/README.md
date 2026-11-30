# LogNNet on the ASL task

Implements `LogNNET_exp.md` against
`izotov93/LogNNet_Arduino` at `d4088176f1f493964b1fce04ec9d87ab25aef359`.

## Phase 0: upstream sketch

The pinned sketch is copied byte-for-byte into `phase0/LogNNet_Arduino/`
because arduino-cli requires the sketch folder and `.ino` to share a name.
Hashes of both files are in `phase0/PROVENANCE.md`; the copies match.

The unmodified sketch builds to 5,934 B flash and 1,605 B static SRAM (78% of
SRAM). arduino-cli prints the low-memory warning. That is upstream's own design
and is reported as-is.

`run_phase0.py` sends 784 raw MNIST bytes per image and reads the single digit
the sketch prints:

```
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328old experiments/izotov_lognnet/phase0/LogNNet_Arduino
arduino-cli upload -p COM5 --fqbn arduino:avr:nano:cpu=atmega328old experiments/izotov_lognnet/phase0/LogNNet_Arduino
python experiments/izotov_lognnet/run_phase0.py --port COM5 --n 100
```

## Phase 1: host reference

`reference.py` reproduces the paper's MNIST path, including the generated
reservoir and the shipped `A/B/r` constants, without retuning. On the 10,000
image MNIST test set it scores **0.8201**. The paper reports about 82%, so the
reference passes its gate.

`validate_constants.py` checks the interpretation of the shipped normalisation
arrays. The shipped `meanH` is the mean of the [0,1]-normalised, -0.5-centred
reservoir output scaled by 1e4, not the raw reservoir mean. Recomputing it that
way reduces the mean absolute difference from 231,006 to 284 units; the
remaining gap is consistent with a different training subset. The result is in
`results/phase1_constants.json`.

## Phase 2: ASL adaptation

Input mapping: `byte = round(feature * 255 / 1000)`, clipped to 0..255, so the
first reservoir input is 255 and the 42 features follow. The `A/B/r` values stay
at the shipped MNIST values. `W2` is trained on the 7,025 training samples,
selected on the 1,505 validation samples, and the test split is evaluated once
per `P`. Normalisation constants are derived from the training split only.

| P | val acc | test acc (float) | int-W2 | L3 stored W1 | L3 agreement |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.8186 | 0.8135 | 0.8135 | 0.8135 | 1.0000 |
| 20 | 0.8591 | 0.8540 | 0.8540 | 0.8540 | 1.0000 |
| 30 | 0.8711 | 0.8713 | 0.8713 | 0.8713 | 1.0000 |

The stored-reservoir variant (`L3`) keeps the generated `43 x P` matrix as
int16 with one symmetric scale. Its test accuracy matches the float-reservoir
run; `results/adapt_metrics.json` has every field.

W2 training ran 600 epochs; the best validation checkpoint was the last epoch
for all three values of `P`. There is therefore no early-stopping effect in
these numbers.

## Firmware variants

`firmware/lognnet_asl/lognnet_asl.ino`, built with `-DLOGNNET_P_SEL=10|20|30`
and `-DLOGNNET_VARIANT=0..3`:

| variant | reservoir computation |
|---|---|
| L0 | faithful: recompute every neuron's weights per input |
| L1 | restructured: one sine per input, reservoir grown across neurons |
| L2 | L1 with the sine table read from PROGMEM |
| L3 | int16 stored reservoir matrix, one symmetric scale, int32 MAC |

Sizes: 7,106-9,994 B flash, 615-695 B static SRAM across the 12 builds
(`results/builds.json`).

The response has 13 fields:
`{sign,conf,infer_us,l0_us,l1_us,l2_us,sm_us,peak_stack,free_ram,
t1_infer,t1_l0,t1_l1,t1_l2}`. `l0` is the reservoir stage, `l1` the
normalisation, `l2` the sigmoid output layer. LogNNet has no softmax, so
`sm_us` is always zero.

## Running

```
python experiments/izotov_lognnet/reference.py --mnist-test
python experiments/izotov_lognnet/validate_constants.py
python experiments/izotov_lognnet/train_adapt.py
python experiments/izotov_lognnet/debug_compare.py --port COM5 --n 5
python experiments/izotov_lognnet/build.py
python experiments/izotov_lognnet/run_all.py --port COM5 --sessions 3 --n 300
python experiments/izotov_lognnet/analyze.py
```

`debug_compare.py` is the Phase 1 step 4 gate: it compiles and flashes the
instrumented copy, sends MNIST images and diffs the hidden and normalised
vectors against the host reference.

`run_all.py` also builds and flashes the primary 42-32-16-5 int16 model once per
session and records it as `primary_int16_<session>_*.csv`, so the reference row
is measured on the same host and day. `--no-primary` skips it.

The device gate is 1,507/1,507 agreement with the host reference for each
variant, checked before timing. Results land in `results/raw/`, then
`summary.csv`, `summary.md`, `summary_table.tex`. `REPORT.md` lists deviations,
failures and caveats; `ATTRIBUTION.md` records the upstream commit and licence
status.

Status: reference 0.8201 passes; adaptation and all 12 builds are done. The
Phase 1 debug diff and every device measurement await the board.
