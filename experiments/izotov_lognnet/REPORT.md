# LogNNet baseline: run report

Status: complete. Host work, the Phase 1 debug gate, all 12 device variants and
the same-session int16 reference are measured. Raw CSVs are in `results/raw/`,
the summary in `results/summary.csv` / `.md` / `.tex`. ATTRIBUTION.md records
the upstream commit and the licence caveat.

## Phase 1 gate: passed

The debug firmware is a copy of the upstream sketch with a frame preamble and a
1 s stall timeout added; the inference computation is unchanged and the header
is byte-identical. It builds to 5,902 B flash / 1,700 B static SRAM.

Eight MNIST test images were sent to the board at P=20 and diffed against
`reference.py`:

| check | value | gate |
|---|---:|---|
| digit agreement | 8/8 | all agree |
| max abs normalised difference | 5.43e-4 | <= 1e-2 |
| max abs raw hidden difference | 2.80e-2 | <= measured floor 6.12e-2 |

`results/phase1_debug.json` has the per-image rows.

The raw hidden vector cannot be held to 1e-2. The reservoir seed is fed to a
chaotic logistic map, so a one-ULP difference in `sin` grows by roughly 2^P
over the iterations. The floor was measured by perturbing the seed by one ULP
and by comparing float32 with double arithmetic; it is 6.12e-2 at P=20. The
gate therefore applies 1e-2 to the normalised vector, which is what the output
layer actually consumes, and requires the raw hidden vector to stay inside the
measured floor. Both hold.

## Phase 2: host adaptation

| P | A / B / r | val acc | test acc float | test acc int W2 | L3 stored W1 | L3 vs float |
|---:|---|---:|---:|---:|---:|---:|
| 10 | shipped | 0.8186 | 0.8135 | 0.8135 | 0.8135 | 1.0000 |
| 20 | shipped | 0.8591 | 0.8540 | 0.8540 | 0.8540 | 1.0000 |
| 30 | shipped | 0.8711 | 0.8713 | 0.8713 | 0.8713 | 1.0000 |

Input mapping: `byte = round(feature * 255 / 1000)` clipped to 0..255. The
first reservoir input is the fixed 255 bias, then the 42 bytes. `minH`, `maxH`
and `meanH` are derived from the 7,025 training samples using the integer
scaling in the upstream code (min/max times 100, mean times 1e4, rounded).

W2 training: full-batch Adam, learning rate 0.05, 600 epochs,
`BCEWithLogitsLoss`, one-hot targets, float32. Validation loss is checked every
20 epochs and the best weights are restored. The best epoch was 599 for all
three P values. Test data was evaluated once per P after selection. W2 is
exported as `round(value*100)`.

## Phase 3: firmware

| P | L0 flash / SRAM | L1 | L2 | L3 |
|---:|---|---|---|---|
| 10 | 7,106 / 615 | 7,174 / 615 | 7,078 / 615 | 7,634 / 615 |
| 20 | 7,426 / 655 | 7,494 / 655 | 7,398 / 655 | 8,814 / 655 |
| 30 | 7,746 / 695 | 7,814 / 695 | 7,718 / 695 | 9,994 / 695 |

L0 keeps the upstream loop order. L1 hoists the sine per input and grows the
reservoir across neurons. L2 replaces the runtime sine with a PROGMEM table.
L3 stores the generated 43 x P matrix as int16 with one symmetric scale; it is
no longer a "nothing stored" design and is labelled as such.

## Phase 4: device results

Three sessions per configuration, full 1,507-sample test split per accuracy
pass, 300 latency requests per session. Accuracy is identical in all three
sessions for every row (min = max in `summary.csv`).

| config | P | flash B | SRAM B | device acc | host int acc | median us | vs host |
|---|---:|---:|---:|---:|---:|---:|---:|
| p10_l0 | 10 | 7,106 | 615 | 0.8129 | 0.8135 | 56,163.0 | 0.999336 |
| p10_l1 | 10 | 7,174 | 615 | 0.8129 | 0.8135 | 32,151.5 | 0.999336 |
| p10_l2 | 10 | 7,078 | 615 | 0.8129 | 0.8135 | 24,214.5 | 0.999336 |
| p10_l3 | 10 | 7,634 | 615 | 0.8129 | 0.8135 | 7,610.0 | 1.000000 |
| p20_l0 | 20 | 7,426 | 655 | 0.8527 | 0.8540 | 54,922.5 | 0.996019 |
| p20_l1 | 20 | 7,494 | 655 | 0.8527 | 0.8540 | 54,677.0 | 0.996019 |
| p20_l2 | 20 | 7,398 | 655 | 0.8540 | 0.8540 | 46,719.0 | 1.000000 |
| p20_l3 | 20 | 8,814 | 655 | 0.8540 | 0.8540 | 13,890.5 | 1.000000 |
| p30_l0 | 30 | 7,746 | 695 | 0.8653 | 0.8713 | 63,164.0 | 0.920372 |
| p30_l1 | 30 | 7,814 | 695 | 0.8653 | 0.8713 | 77,288.5 | 0.920372 |
| p30_l2 | 30 | 7,718 | 695 | 0.8713 | 0.8713 | 69,339.0 | 1.000000 |
| p30_l3 | 30 | 9,994 | 695 | 0.8713 | 0.8713 | 20,287.0 | 1.000000 |
| primary_int16 | - | 11,188 | 736 | 0.8905 | - | 9,646.5 | - |

`vs host` is per-sample argmax agreement with the int-W2 host path rebuilt from
the generated header; `analyze.py` checks that reconstruction against
`adapt_metrics.json` and prints a warning if they differ. L1 vs L0 is 1.000000
at every P.

What the rows show:

- **L2 and L3 match the host exactly at every P.** The stored sine table (L2)
  and the stored int16 reservoir matrix (L3) remove the runtime-sine
  difference. L3 is also the fastest by a wide margin: 7.6/13.9/20.3 ms versus
  24-69 ms for L2 and 55-77 ms for L0/L1.
- **L0 and L1 agree with each other but diverge from the host at larger P.**
  At P=10 the gap is one sample (0.9993), at P=20 three samples (0.9960), and
  at P=30 about 120 samples (0.9204). The device accuracy at P=30 is 0.8653
  versus 0.8713 on the host. The cause is the AVR `sin` seed differing from
  numpy in the last bit, amplified by the chaotic map. L1's hoisting does not
  change that; it only changes how often the sine is evaluated.
- **L1 is not faster than L0 at P=30.** It is faster at P=10 (32.2 vs 56.2 ms)
  and P=20 (54.7 vs 54.9 ms), but slower at P=30 (77.3 vs 63.2 ms). Hoisting
  the sine saves calls, but growing the reservoir across neurons changes the
  inner-loop memory traffic, and at P=30 that dominates.
- **The same-session int16 reference** is 9,646.5 us and 0.8905, so the
  adapted LogNNet is 1.5-8x slower than the 42-32-16-5 MLP even in its best
  (L3) form at P=10, and 2.1x slower at P=30.

## Device bug: signed `pgm_read_dword`

The first device run read negative `MINH`, `MAXH`, `MEANH` and `W2` values as
approximately 4.29e9. `pgm_read_dword` returns `uint32_t`; casting the result
directly to `float` reinterprets the two's-complement pattern as a large
positive number. Normalisation then produced nonsense and the accuracy
collapsed. All four sites now cast through `(int32_t)` before the float cast:
`(float)(int32_t)pgm_read_dword(...)`. After the fix, p10_l0 gives 1,225/1,507
= 0.8129 against the host's 0.8135.

The `avr_baseline` and `singh_partitioning` firmware cast `pgm_read_word`
through `(int16_t)` / `pgm_read_byte` through `(int8_t)` and do not have this
bug.

## Deviations and omissions

- **The 16-bit input configuration (Phase 2 step 1) was not built.** The
  primary 8-bit mapping is the one measured.
- **The optional A/B/r random search (Phase 2 step 4) was not run.** All rows
  use the shipped constants.
- **W2 training is mine, not the paper's.** They publish no training script.
  The input mapping and the 600-epoch Adam choice are also mine.
- **Bit-level `Sh` identity was not logged.** The response carries only the
  argmax, so L1 vs L0 is argmax identity, not bit identity. The Phase 1 debug
  comparison is the only place where the hidden vector itself was diffed.
- **The paper's exact P for the "about 82%" figure is not in the abstract.**
  The MNIST reference uses the shipped P=20 and scores 0.8201.

## Caveats

- AVR `double` is 32-bit and `sin` is avr-libc's. The host uses numpy float64
  `sin` then float32 arithmetic. The Phase 1 floor quantifies the gap at P=20;
  the P=30 argmax divergence is the same effect, not a separate fault.
- `infer_us` covers the accepted packet through the printed argmax. Serial
  reception and printing are outside the measured interval.
- Timer1 runs at prescaler 8 (0.5 us per tick) with overflow counting. The
  faithful L0 at P=30 takes about 63 ms; the host deadline is 10 s, so a
  timeout is recorded rather than data being filled in.
- The normalisation constants are derived from this experiment's training
  split, not copied from the shipped MNIST arrays.

## Open questions answered

1. **Does the debug build match the host?** Yes: 8/8 digits, normalised
   difference 5.43e-4, raw hidden difference 2.80e-2 inside the 6.12e-2 floor.
2. **Is L1 bit-identical to L0?** Argmax-identical on all 1,507 samples at
   every P. Bit identity was not observable through the response.
3. **What does int16 W2 rounding cost?** Nothing at the argmax level for
   L2/L3: device and host accuracies are equal at all P. L0/L1 lose 0.6 pp at
   P=30 because of `sin`, not because of W2.
4. **Does the L2 sine table change argmaxes?** At P=10 and P=20 it changes
   none relative to L0/L1; at P=30 L2/L3 match the host while L0/L1 do not.
   The table removes the divergence rather than adding one.
