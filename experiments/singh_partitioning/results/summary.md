# Part B: per-layer fit against the measured RAM frontier

Frontier (single staged layer, batch 1): 8-bit 1536 weights, 16-bit 768 weights, 32-bit 416 weights. Layer counts are weights only; each layer adds one bias per output neuron.

| topology | layer | weights | FP32 (<=416) | int16 (<=768) | int8 (<=1536) |
|---|---|---:|:--:|:--:|:--:|
| small1 | 42x16 | 672 | no | yes | yes |
| small1 | 16x8 | 128 | yes | yes | yes |
| small1 | 8x5 | 40 | yes | yes | yes |
| small2 | 42x24 | 1008 | no | no | yes |
| small2 | 24x12 | 288 | yes | yes | yes |
| small2 | 12x5 | 60 | yes | yes | yes |
| current | 42x32 | 1344 | no | no | yes |
| current | 32x16 | 512 | no | yes | yes |
| current | 16x5 | 80 | yes | yes | yes |
| large1 | 42x48 | 2016 | no | no | no |
| large1 | 48x24 | 1152 | no | no | yes |
| large1 | 24x5 | 120 | yes | yes | yes |
| large2 | 42x64 | 2688 | no | no | no |
| large2 | 64x32 | 2048 | no | no | no |
| large2 | 32x5 | 160 | yes | yes | yes |

## Singh-style ASL firmware, device measurements

Builds from `firmware/singh_asl` (42-32-16-5, per-layer shared biases, symmetric
per-layer scales). Full 1,507-sample test split per accuracy pass, n = 300
latency batches x 3 sessions.

| config | flash B | SRAM B | accuracy | vs host | median us | IQR us | spread us | L0 us | L1 us | L2 us | softmax us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32_flash | 14116 | 1051 | 0.8945 | 1.0000 | 35363 | 6 | 5.0 | 25596 | 7424 | 1208 | 1017.5 |
| int16_pn_flash | 10558 | 1051 | 0.8945 | 1.0000 | 61997 | 6 | 5.5 | 44088 | 14472 | 2300 | 1016.5 |
| int16_pl_flash | 10558 | 1051 | 0.8945 | 1.0000 | 62514 | 0.5 | 0.0 | 44564 | 14516 | 2304 | 1019.0 |
| int8_pn_flash | 8612 | 1051 | 0.8806 | 0.9788 | 61547 | 1 | 0.0 | 43764 | 14376 | 2284 | 1008.0 |
| int8_pl_flash | 8612 | 1051 | 0.9025 | 0.9781 | 61933 | 6 | 0.0 | 44008 | 14520 | 2288 | 1002.5 |
| reference_int16 | 11188 | 736 | 0.8905 | 0.9960 | 9646.5 | 6 | 0.0 | 6552 | 2620 | 464 | - |
| optimised_int16 | 11430 | 752 | 0.8905 | 0.9960 | 6713.0 | 6 | 0.0 | 4508 | 1844 | 348 | - |

The three RAM-staged variants (`*_ram`) do not link: 6,427 B static SRAM against a
2,048 B limit. Their failure is the intended result, not an omission.

The Singh-style path is 3.7x (fp32, 35.36 ms) to 6.4x (int16, 61.997 ms)
slower than the direct-flash reference (9.6465 ms) and 5.3x to 9.2x slower than
the optimised kernel (6.713 ms), because every weight is dequantised on the fly
from flash. It is a memory result, not a speed result. Quantisation to int8 does
not speed it up; the dequantisation dominates.

The int8 spread on 1,507 samples (0.8806 vs 0.9025, 1.8 pp) is noise-sized:
each differs from fp32 on 2.2% of samples, all near ties. Neither is a real
improvement over fp32 (0.8945).

Under Singh's FP32 RAM mode no topology has all layers fitting, so Phase 3 step 3 has no qualifying topology; this is recorded as the Part B result (step 5). Under int8 staged RAM, `small1`, `small2` and `current` fit every layer; the deployed `current` topology is built as the representative Singh-style firmware (`singh_asl.py`).
