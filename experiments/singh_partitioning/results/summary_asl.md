# Singh partitioning on the ASL task

Model: the deployed 42-32-16-5 int16 network, dequantised to FP32 and re-quantised with Singh's per-layer scheme. RAM staging loads the active layer as FP32 (the library's definition), so the 42x32 layer needs 5,376 B and cannot fit on the ATmega328P. `reference_int16` and `optimised_int16` are the direct-flash int16 rows measured in the same session; they are not Singh-style and have no heap allocation.

| config | flash B | SRAM B | runnable | accuracy | agreement | median µs | IQR µs | spread µs | peak stack B | total peak SRAM B | heap B | L0 µs | L1 µs | L2 µs | softmax µs |
|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32_flash | 14116 | 1051 | yes | 0.8945 | 1.0000 | 35363.00 | 6.00 | 5.00 | 111 | 1081 | 0 | 25596.00 | 7424.00 | 1208.00 | 1017.50 |
| fp32_ram | 14244 | 6427 | NO |  |  |  |  |  |  |  | 0 |  |  |  |  |
| int16_pn_flash | 10558 | 1051 | yes | 0.8945 | 1.0000 | 61997.00 | 6.00 | 5.50 | 114 | 1084 | 0 | 44088.00 | 14472.00 | 2300.00 | 1016.50 |
| int16_pl_flash | 10558 | 1051 | yes | 0.8945 | 1.0000 | 62514.00 | 0.50 | 0.00 | 114 | 1084 | 0 | 44564.00 | 14516.00 | 2304.00 | 1019.00 |
| int16_pl_ram | 10760 | 6427 | NO |  |  |  |  |  |  |  | 0 |  |  |  |  |
| int8_pn_flash | 8612 | 1051 | yes | 0.8806 | 0.9788 | 61547.00 | 1.00 | 0.00 | 114 | 1084 | 0 | 43764.00 | 14376.00 | 2284.00 | 1008.00 |
| int8_pl_flash | 8612 | 1051 | yes | 0.9025 | 0.9781 | 61933.00 | 6.00 | 0.00 | 114 | 1084 | 0 | 44008.00 | 14520.00 | 2288.00 | 1002.50 |
| int8_pl_ram | 8794 | 6427 | NO |  |  |  |  |  |  |  | 0 |  |  |  |  |
| reference_int16 | 11188 | 736 | yes | 0.8905 | 0.9960 | 9646.50 | 6.00 |  | 97 | 2048 | 0 | 6552.00 | 2620.00 | 464.00 |  |
| optimised_int16 | 11430 | 752 | yes | 0.8905 | 0.9960 | 6713.00 | 6.00 |  | 105 | 2048 | 0 | 4508.00 | 1844.00 | 348.00 |  |

Empty cells mean the run is missing. Flashed-but-not-fitting rows are marked NO and were not run. Total peak SRAM is 2,048 - min(free_ram) and therefore counts static data plus heap plus stack together.
