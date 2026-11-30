<div align="center">
  <img src="assets/ml_nano_logo.png" width="40%" height="40%">
  <h1>Design-Space Characterization of Layer-Streamed Neural Network Inference on the ATmega328P for Resource-Constrained ASL Landmark Classification</h1>

  <h4>
    Resource-aware layer-streamed MLP inference on an Arduino Nano (ATmega328P)
    for ASL hand-landmark classification, with a controlled design-space study
    across weight precision, topology, and five-seed replication.
  </h4>
</div>

---

This repository contains the full experiment: landmark data collection, model
training, quantised export, AVR firmware for float32/int16/int8 inference, and the
host-side harnesses used to measure latency, memory and accuracy on real hardware.
Every number reported in the paper can be traced to a table in [`results/`](results).

## Repository layout

```
src/                    Training, export, streaming and plotting scripts
firmware/               Arduino sketches: float32 / int16 / int8 inference
dataset/                Landmark dataset (raw captures + train/val/test splits)
results/                Measured result tables (CSV / JSON) backing the paper
experiments/            Topology & seed sweeps, timing probes, checkpoints, notes
baselines/              Block-buffering, TinyMaix, LogNNet and NeuralNetworks comparisons
docs/                   Architecture, hardware, training, protocol, evidence map
assets/                 Logo and other static assets
```

## Hardware

```
Arduino Nano          SSD1306 OLED (I2C)
  A4 (SDA) ─────────── SDA
  A5 (SCL) ─────────── SCL
  5V       ─────────── VCC
  GND      ─────────── GND
```

Target: ATmega328P @ 16 MHz, 2,048 B SRAM, 30,720 B usable flash, no FPU.
A webcam and a host PC running Python are required for data collection and
streaming; inference itself runs entirely on the Nano.

## Setup

```bash
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Download the MediaPipe hand model (not committed) as described in
[`models/README.md`](models/README.md), then install the Arduino toolchain:

```powershell
Invoke-WebRequest -Uri "https://downloads.arduino.cc/arduino-cli/arduino-cli_latest_Windows_64bit.zip" -OutFile "$env:TEMP\arduino-cli.zip"
Expand-Archive -Path "$env:TEMP\arduino-cli.zip" -DestinationPath "$env:USERPROFILE\bin" -Force
arduino-cli core install arduino:avr
arduino-cli lib install "Adafruit SSD1306" "Adafruit GFX Library"
```

Run every command from the repository root so that the dataset, model and result
paths resolve as expected.

## Quick start

| Step | Command                                                                                        | Description                                          |
| ---- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 1    | `python src/collect_data.py`                                                                   | Collect landmarks (A–E, SPACE to record)             |
| 2    | `python src/train.py --epochs 100`                                                             | Train the MLP, writes `model.pt`                     |
| 3a   | `python src/export_float.py`                                                                   | Export float32 → `firmware/sign_language_nano_float` |
| 3b   | `python src/export.py`                                                                         | Export int16 → `firmware/sign_language_nano`         |
| 3c   | `python src/export_int8.py`                                                                    | Export int8 → `firmware/sign_language_nano_int8`     |
| 4    | `arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328 firmware/sign_language_nano`        | Compile a sketch                                     |
| 5    | `arduino-cli upload -p COMx --fqbn arduino:avr:nano:cpu=atmega328 firmware/sign_language_nano` | Flash the Nano                                       |
| 6    | `python src/stream.py --variant int16`                                                         | Stream landmarks and log timings                     |

`src/evaluate.py` reports classification metrics on the held-out split, and
`src/compare_models.py` produces the float/int16/int8 comparison table.

## Results

### Quantisation variants (42 → 32 → 16 → 5)

| Variant | Model size | Inference | Flash | SRAM | Free RAM | Accuracy |
| ------- | ---------- | --------- | ----- | ---- | -------- | -------- |
| Float32 | 7,956 B    | 49.25 ms  | 88 %  | 59 % | 826 B    | 89.58 %  |
| INT16   | 4,296 B    | 10.70 ms  | 77 %  | 53 % | 950 B    | 89.58 %  |
| INT8    | 2,360 B    | 10.26 ms  | 71 %  | 54 % | 930 B    | 88.45 %  |

### Design-space highlights

| Finding                                                                                                         | Evidence                                                                        |
| --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Conventional int16 SRAM staging is infeasible for all five topologies (869–4,997 parameters)                    | `results/dataset_b_ablation.csv`, `results/dataset_b_conventional_ablation.txt` |
| Block buffering (K = 1…8) is 17–20 % slower than the streaming design                                           | `baselines/block_buffer_baseline/results/`                                      |
| Direct-from-flash int16 inference: 10.67 ms instrumented, 9.65 ms plain C, 6.71 ms with a K = 3 assembly kernel | `results/dataset_d_timing*.csv`                                                 |
| TinyMaix int8: 12.52 ms, 10,262 B flash, 92.37 % accuracy                                                       | `baselines/tinymaix_baseline/results/`                                          |
| LogNNet re-implementation: 87.13 % accuracy                                                                     | `experiments/izotov_lognnet/`                                                   |
| Layer-wise partitioning: 3.7–6.5× slower than layer streaming                                                   | `experiments/singh_partitioning/`                                               |

## Serial protocol

Packet format: `<v1,v2,...,v42,CS>`

- 42 comma-separated int16 values (0–1000)
- `CS` = checksum (sum of the 42 values mod 100)
- Baud rate: 115200
- Response: `{sign,infer_us,confidence,fps,free_ram}\n`

## Collector controls

| Key   | Action                              |
| ----- | ----------------------------------- |
| A–E   | Select label                        |
| SPACE | Start/stop recording                |
| O     | Toggle sample count overlay         |
| Q     | Quit (writes train/val/test splits) |

Flags: `--target 2000` (samples per class), `--rate 7` (samples/sec),
`--conf 0.7` (minimum detection confidence), `--sim` (headless test).

## Architecture

```
42 inputs → 32 ReLU → 16 ReLU → 5 Softmax
```

95 neurons, 1,989 parameters (1,936 weights + 53 biases). Weights are read
directly from flash; accumulation is INT32, which prevents overflow in every
variant. See [`docs/architecture.md`](docs/architecture.md) for the streaming
schedule and memory layout.

## Reproducing the study

| Study                                           | Location                           | Entry point                                                                                                    |
| ----------------------------------------------- | ---------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Full pipeline (data → train → export → measure) | `src/`                             | see [Quick start](#quick-start)                                                                                |
| Topology and five-seed sweep                    | `experiments/`                     | `experiments/scripts/train_scaling.py`, `train_multiseed.py`, `export_scaling_firmware.py`, `bench_latency.py` |
| Streaming vs conventional (block buffering)     | `baselines/block_buffer_baseline/` | `REPRODUCIBILITY.md`                                                                                           |
| TinyMaix int8 comparison                        | `baselines/tinymaix_baseline/`     | `REPRODUCIBILITY.md`                                                                                           |
| LogNNet re-implementation                       | `experiments/izotov_lognnet/`      | `README.md`                                                                                                    |
| Layer-wise partitioning replication             | `experiments/singh_partitioning/`  | `README.md`                                                                                                    |
| Accuracy / quantisation cross-checks            | `crosscheck/`                      | `README.md`                                                                                                    |

Each experiment directory carries its own README, pinned upstream versions and,
where applicable, the firmware used on the device.

## Data

See [`dataset/README.md`](dataset/README.md) for the feature definition, class
counts and split sizes. The raw per-class captures are kept alongside the splits
so the train/val/test partition can be rebuilt.

## Citation

The accompanying paper is under review. A BibTeX entry will be added here on
publication.

## License

This project is licensed under the [CC BY-NC 4.0 License](LICENSE).
