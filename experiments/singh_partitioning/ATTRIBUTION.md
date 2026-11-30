# Attribution: Singh (2024) layer-wise partitioning

Part A replicates, and Part B applies, the method in:

- V. K. Singh, "Memory-Efficient Neural Network Deployment Methodology for
  Low-RAM Microcontrollers Using Quantization and Layer-Wise Model
  Partitioning", 2024 IEEE PuneCon.

The paper publishes no code (it says to contact the author), so **everything here
is re-implemented from the paper's description**. No result is presented as the
author's own code or numbers. Where the paper is silent, this work chooses, and
every choice is listed below and in `REPORT.md`.

## Third-party components

| component | use | version / commit |
|---|---|---|
| GiorgosXou `NeuralNetworks` | Arduino MLP library pinned in `third_party/NeuralNetworks/`; its own example is built in Phase 0, and it informed the engine's API | v2.3.1, commit `92ae6118c11cee9afab3b3b1af336a7b545113ea` |
| scikit-image | HOG feature extraction (`hog`, L2-Hys) | installed version, recorded in `results/features.log` |
| scikit-learn | PCA | installed version, recorded in `results/features.log` |
| PyTorch | training the model | CPU build, version in `results/train_mnist.log` |
| avr-libc / avr-gcc | AVR toolchain | via arduino-cli, versions in the run manifests |

The pinned library files are left untouched. The one capability the pinned
commit could not give us as needed (per-layer quantised scales indexed exactly
as the engine expects, plus a per-layer bias scale) is implemented in our own
`firmware/common/layer_engine.h`; the divergence is described in `README.md` and
`REPORT.md` and is not a silent substitution.

## Things the paper does not specify, and what we chose

| point | paper | our choice |
|---|---|---|
| HOG block normalisation | not stated | scikit-image default (L2-Hys), cell 4x4, block 3x3 cells, 10 bins |
| PCA fitting / standardisation | not stated | PCA fit on the training split only; no standardisation beyond scikit-image HOG's own |
| quantisation scheme | "int16 or int8 ... symmetric"; scale method not given | symmetric per-layer scale stored in flash, replicated per output neuron |
| bias quantisation | not stated | biases quantised with their own per-layer scale; float bias kept for the ASL model where the bias/weight-scale ratio overflowed int16 |
| delay between batches | "a fixed delay" | none is injected; the host waits for the previous response, which is documented as our reading |
| RAM totals | analytical sum | measured static SRAM from arduino-cli, plus peak stack by painting and peak heap from `__brkval` |

## Files

| path | status |
|---|---|
| `third_party/NeuralNetworks/` | pinned clone, unmodified |
| `experiments/singh_partitioning/` | all new code and results |
| `firmware/common/layer_engine.h` | our partitioned engine (the paper has no code) |
| `train_mnist.py`, `features_mnist.py`, `export_asl.py` | re-implemented training/export |
