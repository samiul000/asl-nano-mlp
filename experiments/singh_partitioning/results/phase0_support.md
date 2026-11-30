# Phase 0: pinned library support matrix

Library: GiorgosXou `NeuralNetworks`, v2.3.1, commit
`92ae6118c11cee9afab3b3b1af336a7b545113ea` (`third_party/NeuralNetworks/`).
Everything below is read from `src/NeuralNetwork.h` and the shipped examples at
that commit, not from documentation.

| feature the plan needs | supported | how |
|---|---|---|
| single shared bias per layer | yes | default; one bias value per layer |
| per-neuron biases | yes | `#define MULTIPLE_BIASES_PER_LAYER` (example `Multiple_biases`) |
| no bias | yes | `#define NO_BIAS` (mutually exclusive with multiple biases) |
| ELU | yes | `ELU`, activation index 1; `LeakyELU` also present |
| sigmoid | yes | `Sigmoid` |
| ReLU | yes | `ReLU` |
| per-layer activations | yes | `#define ACTIVATION__PER_LAYER` (example `Any_Activation_Function_Per_Layer`) |
| PROGMEM-resident weights | yes | `#define USE_PROGMEM` / `_1_OPTIMIZE`, `isProgmem` constructor flag, `pgm_read_*` reads (example `FeedForward_double_Xor_PROGMEM`) |
| int-quantised weights | yes | quantisation macro path + example `Int_quantized_double_Xor_PROGMEM` |
| softmax | yes | `SoftmaxSum`, output-stage `exp` |
| backpropagation with PROGMEM | no | disabled by design when `USE_PROGMEM` is set; we only run forward passes, so this does not matter |

## Example build

`FeedForward_double_Xor` (the library's basic example), compiled with
`--libraries third_party`:

| sketch | flash B | static SRAM B | compiled | ran on board |
|---|---:|---:|:--:|:--:|
| `FeedForward_double_Xor` | 6,280 | 824 | yes | pending board |

Gate for Phase 0 is "compiles and runs". Only the compile half is done; the run
half needs the board and is recorded as open in `REPORT.md`.

## Consequences for our engine

The pinned commit indexes `ACTIVATION__PER_LAYER` from layer 0 for every network
object and quantises globally, which does not match the per-layer scale the plan
wants. Rather than patch the library, the partition is implemented in our own
`firmware/common/layer_engine.h`, which supports per-layer scales and a
per-layer bias scale. This is a recorded deviation, not a silent substitution;
see `README.md` and `REPORT.md`.
