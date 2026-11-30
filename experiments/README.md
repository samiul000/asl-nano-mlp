# Reviewer-requested baselines

Three experiment directories, one per spec. Nothing here replaces the shipped
firmware or the existing results. Every new sketch is serial-only and built for
`arduino:avr:nano:cpu=atmega328old`.

| directory | spec | host stages | builds | device data |
|---|---|---|---|---|
| `avr_baseline/` | `optimised_avr_baseline_exp.md` | K3 model check | 24/24 | none yet |
| `izotov_lognnet/` | `LogNNET_exp.md` | MNIST 0.8201, ASL 0.8135-0.8713 | 12/12 + debug gate | none yet |
| `singh_partitioning/` | `Singh_exp.md` | MNIST 0.9656 mean, ASL 0.8945 FP32, frontier 416/768/1536 | 18/19 + 5/8 ASL | none yet |

Each directory has its own `README.md` with the method, assumptions, sizes and
commands, and a `REPORT.md` with deviations and open questions. Singh and LogNNet
have an `ATTRIBUTION.md`; every run writes a `results/manifest*.json` with the
toolchain versions and the git/library commits.

## When the board is connected

Use the same port for all three runners (previously COM5):

```
python experiments/avr_baseline/run_all.py           --port COM5 --sessions 3 --n 300
python experiments/izotov_lognnet/debug_compare.py   --port COM5 --n 5
python experiments/izotov_lognnet/run_all.py         --port COM5 --sessions 3 --n 300
python experiments/singh_partitioning/run_all_mnist.py --port COM5 --sessions 3 --n 300
python experiments/singh_partitioning/run_all_asl.py   --port COM5 --sessions 3 --n 300
```

Each runner builds, uploads every runnable configuration, collects the full test
split for accuracy, then 300 latency requests per session, and repeats the
matrix in three shuffled sessions. Failures go to `results/errors*.txt`.
`run_all.py` for LogNNet and Singh Part B also flashes the direct-flash int16
model (and, for Singh, the inline-assembly kernel) so reference rows are measured
in the same session.

Accuracy gates before timing:

- AVR baselines: 100% argmax agreement with K0 on 1,507 samples.
- LogNNet: the `debug_compare.py` hidden/normalised diff within 1e-2 of the host
  reference first, then 1,507/1,507 agreement.
- Singh Part A: match the exported model's predictions on the MNIST test split.
- Singh Part B: match the FP32 run on the ASL test split.

The LogNNet L0/L1 variants at P=30 are slow (`sin` recomputed per weight), so
`run_bench.py` uses a 10 s deadline there. Expect that matrix to take longer
than the other two.

## Host tools

Python is `C:\Program Files\Python311\python.exe` (numpy, scipy, pyserial,
torch, scikit-image, scikit-learn). arduino-cli is
`%USERPROFILE%\bin\arduino-cli.exe`, with `arduino:avr` 1.8.8.
