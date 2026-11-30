# Singh layer-wise partitioning

Implements `Singh_exp.md`: Part A reproduces the MNIST experiment, Part B
applies the partitioning method to the ASL model. The pinned library is
`GiorgosXou/NeuralNetworks` at `92ae6118c11cee9afab3b3b1af336a7b545113ea`.

## Phase 0: library build

The library's `FeedForward_double_Xor` example compiles for the Nano at
6,280 B flash / 824 B static SRAM. That is the only place the library runs
unmodified.

The library cannot host four one-layer submodels with four different
activations: `ACTIVATION__PER_LAYER` is indexed from layer 0 in every
`NeuralNetwork` object, so four objects would all read `activations[0]`. It also
applies one global quantisation range rather than per-layer scales. Both limits
are recorded here rather than worked around silently.

`firmware/common/layer_engine.h` implements only the missing pieces: a layer
descriptor with a per-layer scale, flash-resident or FP32-staged reads, and one
activation per layer. The layer maths is the same dense layer plus activation.

## Part A: MNIST replication

Feature path (`features_mnist.py`):

- `skimage.feature.hog` with orientations 10, 4x4 pixels per cell, 3x3 cells
  per block, L2-Hys, giving 2,250 values per image;
- PCA to 16 components fitted on the training split (49.24% of variance);
- each component standardised with the training mean and standard deviation.

The paper does not state those HOG parameters, the PCA variance, or the
standardisation. They are choices, recorded here and in the script.

Model and training (`train_mnist.py`): 16-12-12-10, one shared bias per layer,
ELU hidden, sigmoid output, 716 parameters. Adam, batch 8, learning rate x0.6
after 5 epochs without validation-loss improvement (floor 1e-6), early stopping
after 15 epochs without validation-accuracy improvement, best weights restored,
maximum 150 epochs. The loss is binary cross-entropy summed over the ten
sigmoid outputs; the paper says categorical cross-entropy and does not specify
how it is paired with sigmoid outputs.

Split: 48,000 train / 12,000 validation from the 60,000 training images; the
10,000 test images are untouched until evaluation.

| seed | val acc | test acc | int16 | int8 | epochs |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9621 | 0.9668 | 0.9668 | 0.9667 | 95 |
| 2 | 0.9620 | 0.9680 | 0.9680 | 0.9677 | 90 |
| 3 | 0.9640 | 0.9638 | 0.9638 | 0.9640 | 79 |
| 4 | 0.9629 | 0.9639 | 0.9639 | 0.9641 | 86 |
| 5 | 0.9643 | 0.9656 | 0.9656 | 0.9663 | 92 |

Mean test accuracy 0.9656, median 0.9656. The paper reports 0.9722 test
accuracy. The 0.66 percentage-point gap is reported as measured; no seed was
selected to close it. Seed 5 is the median model and is the one exported for the
board.

Quantisation follows Singh's stated assumption: one symmetric scale per layer,
stored in flash. Biases are quantised with their own per-layer scale. The
quantised test accuracies above are simulated on the host after dequantisation.

## Part A firmware

`firmware/singh_mnist/`, 18 builds:

- precision: FP32, int16, int8;
- stage: flash-resident weights, or the active layer loaded into SRAM as FP32;
- batch: 1, 2 or 3 images per request.

Wire format: `0xAA 0x55 <batch> <batch*16 float32 LE> <sum mod 256>`. The reply
is one text line:
`{label...,infer_us,t1,l0_us,l1_us,l2_us,l3_us,peak_stack,free_ram,heap_peak}`.
Unused label slots are -1. Timer1 starts after the checksum byte and ends after
the argmax; serial reception is outside the measured interval.

Sizes (`results/builds_mnist.json`):

| config | flash B | static SRAM B |
|---|---:|---:|
| `fp32_flash_b1` | 7,310 | 466 |
| `fp32_ram_b1` | 7,444 | 1,234 |
| `fp32_ram_b3` | 7,532 | 1,620 |
| `int8_ram_b3` | 6,300 | 1,620 |

All 18 compile and fit. The 19th record is the unsplit FP32 RAM model from the
paper (`firmware/unsplit/`): 716 FP32 parameters = 2,864 B, and the build fails
at 3,068 B static SRAM. It is kept in `builds_mnist.json` with `ok: false` and is
not uploaded. Build failures are recorded, not treated as errors: `build_mnist.py`
exits non-zero only if every variant fails.

## Part B: ASL partitioning

`export_asl.py` reads the shipped `firmware/sign_language_nano/model.h`
(per-neuron int16 scales, float biases, ReLU) and writes:

- `model_fp32.h` - dequantised weights;
- `model_int16.h` - the deployed per-neuron quantisation;
- `model_int8.h` - per-neuron int8;
- `model_int16_perlayer.h`, `model_int8_perlayer.h` - one symmetric scale per
  layer, the Singh assumption.

Host accuracy on the 1,507-sample ASL test split:

| variant | accuracy | agreement with FP32 |
|---|---:|---:|
| FP32 | 0.8945 | 1.0000 |
| int16, per-neuron | 0.8945 | 1.0000 |
| int16, per-layer | 0.8945 | 1.0000 |
| int8, per-neuron | 0.8806 | 0.9788 |
| int8, per-layer | 0.9025 | 0.9781 |

The int8 result moves in both directions; it is quantisation noise on this
small test split, not a gain from partitioning.

`firmware/singh_asl/` runs the same partitioned engine with the ASL model and
the text protocol used by the int16 reference (`<v1,...,v42,cs>`). Five builds
are runnable:

| config | flash B | SRAM B |
|---|---:|---:|
| `fp32_flash` | 14,116 | 1,051 |
| `int16_pn_flash` | 10,558 | 1,051 |
| `int16_pl_flash` | 10,558 | 1,051 |
| `int8_pn_flash` | 8,612 | 1,051 |
| `int8_pl_flash` | 8,612 | 1,051 |

The three RAM-staging variants do not link: staging the active 42x32 layer as
FP32 needs 5,376 B and the board has 2,048 B. The linker reports 6,427 B static
(314%) and arduino-cli fails the build. They stay in `builds_asl.json` with
`fits_sram: false` and are not uploaded.

The synthetic frontier in `frontier.py` measures the RAM-staging boundary without
the model, at batch 1, for three staging widths:

| staging | largest layer that fits | static SRAM at that size |
|---|---:|---:|
| FP32 (Singh's RAM mode) | 416 weights | 2,040 B |
| int16 (conventional staging) | 768 weights | 1,912 B |
| int8 (conventional staging) | 1,536 weights | 1,912 B |

A 42x32 layer is 1,344 weights, so it fits int8 staging but not FP32. When a
build fits the compiler but has not been run, that is only a compile result; the
run gate is separate.

`topologies.py` compares the five trained topologies (`small1`, `small2`,
`current`, `large1`, `large2`) layer by layer against these frontiers and writes
`results/summary.md` and `results/topology_fit.json`. Under Singh's FP32 RAM mode
no topology has all layers fitting, and the first layer is the one that fails in
every case; under int8 staging `small1`, `small2` and `current` fit fully. The
deployed `current` topology is the one built as Singh-style firmware.

## Running

Part A:

```
python experiments/singh_partitioning/phase0.py
python experiments/singh_partitioning/features_mnist.py
python experiments/singh_partitioning/train_mnist.py
python experiments/singh_partitioning/build_mnist.py
python experiments/singh_partitioning/run_all_mnist.py --port COM5 --sessions 3 --n 300
```

Part B:

```
python experiments/singh_partitioning/export_asl.py
python experiments/singh_partitioning/build_asl.py
python experiments/singh_partitioning/frontier.py
python experiments/singh_partitioning/topologies.py
python experiments/singh_partitioning/build_reference.py
python experiments/singh_partitioning/run_all_asl.py --port COM5 --sessions 3 --n 300
```

Everything from scratch, including both device runners:

```
python experiments/singh_partitioning/run_all.py --port COM5 --sessions 3 --n 300
```

`run_all.py --host-only` runs just the host stages (all builds, frontier, fit
table). `features_mnist.py`, `train_mnist.py` and `export_asl.py` are the only
stages not re-run by `run_all.py`, because they are the expensive, seed-dependent
training steps and their outputs are cached under `dataset/` and
`firmware/common_asl/`.

Accuracy runs use the full test split by default; `--limit` exists for smoke
tests. Timing runs send 300 batches per session. `analyze_mnist.py` and
`analyze_asl.py` write the CSV, Markdown and LaTeX summaries. `run_all_asl.py`
also flashes the direct-flash int16 model and the optimised-kernel int16 model
(`build_reference.py`) so the reference rows are measured in the same session;
`--no-reference` skips them.

Status: Part A training, all 18 builds plus the recorded unsplit failure, Part B
exports, five runnable builds and the frontier sweep are done. No device
measurements exist yet. `REPORT.md` lists deviations and open questions;
`ATTRIBUTION.md` credits the paper and library; `results/replication_vs_paper.md`
holds the paper comparison with device cells pending.
