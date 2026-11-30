# avr_baseline: run report

Status: complete. Phase 0 reproduces the stored reference exactly. All 24
optimised variants were built and measured on the board over three sessions,
with the full 1,507-sample test split for every accuracy pass and 300 latency
requests per variant per session. Raw CSVs are in `results/raw/`; the summary
is `results/summary.csv`, `results/summary.md` and `results/summary_table.tex`.

## Phase 0: the unchanged reference

The shipped direct-flash int16 firmware
(`block_buffer_baseline/firmware/reference`) was built unchanged, flashed, and
run through the same harness. It compiles to 22,486 B flash and 1,033 B static
SRAM, the same sizes as the stored build.

| session | accuracy | median infer_us | min | max |
|---|---:|---:|---:|---:|
| s1 | 0.890511 (1342/1507) | 10,668.0 | 10,664 | 10,672 |
| s2 | 0.890511 (1342/1507) | 10,668.0 | 10,664 | 10,676 |
| s3 | 0.890511 (1342/1507) | 10,668.0 | 10,664 | 10,676 |

The stored result was 10.66 ms median and 0.8905 accuracy. The gate is met:
the median is identical to the tick and the accuracy is identical on all 1,507
samples. Raw data: `results/phase0_reference/`.

**K0 in the matrix is not the unchanged reference.** It is the same arithmetic
in a serial-only sketch, with the weight access expressed as a pointer walk.
The compiler turns that into `lpm Z+`, which is why K0 runs at 9,646.5 us
rather than 10,668 us and why K0 and K1 compile to the same 11,188-byte
binary. The matrix's `k0` row is therefore an optimised baseline, useful for
isolating what each later change adds, but all "versus reference" ratios in
this report use the Phase 0 number (10,668 us), not K0.

## Headline results

All 24 variants return 0.890511 accuracy (1,342 of 1,507) and 100% argmax
agreement with K0 over all three sessions. Session-to-session spread is at most
6 us (0.1%) for every variant.

| variant | flash B | static SRAM B | peak stack B | median us | cycles/MAC | copy us |
|---|---:|---:|---:|---:|---:|---:|
| Phase 0, unchanged | 22,486 | 1,033 | - | 10,668.0 | 88.17 | 0 |
| k0 (serial-only) | 11,188 | 736 | 97 | 9,646.5 | 79.72 | 0 |
| k1 | 11,188 | 736 | 97 | 9,646.5 | 79.72 | 0 |
| k2u2 | 11,324 | 736 | 97 | 11,064.5 | 91.44 | 0 |
| k2u4 | 11,398 | 736 | 97 | 10,225.5 | 84.51 | 0 |
| k2u8 | 11,540 | 736 | 97 | 9,991.5 | 82.57 | 0 |
| k3 | 11,430 | 752 | 105 | 6,713.0 | 55.48 | 0 |
| k0_o2 | 11,722 | 736 | 100 | 9,565.5 | 79.05 | 0 |
| k0_o3 | 19,470 | 736 | 129 | 9,463.0 | 78.21 | 0 |
| k0_o3unroll | 22,426 | 736 | 129 | 9,239.0 | 76.36 | 0 |
| k3_o2 | 11,938 | 752 | 108 | 6,534.5 | 54.00 | 0 |
| k3_o3 | 16,484 | 752 | 137 | 6,448.5 | 53.29 | 0 |
| k3_o3unroll | 23,398 | 752 | 137 | 6,452.0 | 53.32 | 0 |
| b0_k8 | 11,392 | 1,408 | 97 | 11,727.0 | 96.92 | 2,228 |
| b1_k8 | 11,716 | 1,424 | 105 | 8,797.5 | 72.71 | 2,232 |
| b2_k8 | 11,704 | 1,424 | 105 | 8,302.0 | 68.61 | 1,740 |

The full 24-row table is in `results/summary.md`. `cycles/MAC` is Timer1 ticks
(0.5 us) times 16 MHz divided by the 1,936 multiply-accumulates of the model.

## What the variants show

- **Pointer walk (K1) changes nothing.** K0 and K1 are byte-identical in size
  and timing. GCC already emits the pointer form for K0.
- **Manual unrolling (K2) is not free.** Unroll by 2 is 14.7% slower than K0;
  unroll by 4 and 8 recover most of that but still do not beat K0. The extra
  moves cost more than the loop overhead they remove.
- **The asm kernel is the real win.** K3 is 6,713 us, 1.46x faster than K0 and
  1.59x faster than the unchanged reference, for 242 B more flash and 16 B more
  SRAM than K0. It replaces the compiler's 16x16 product with `mul`/`mulsu`/
  `muls` and reads weights with `lpm Z+`.
- **Block buffering still loses.** With the reference kernel, B0 is 11,727 us
  at K=8, 21.6% slower than K0, because the copy alone costs 2,228 us. B1 and
  B2 reduce the copy to 2,232 us and 1,740 us, so B2 at K=8 reaches 8,302 us,
  but that is still 23.7% slower than direct-flash K3. The buffers also cost
  672 B of static SRAM at K=8. This reproduces the earlier block-buffering
  result: for a 4.3 KB model on this part, copying weights into SRAM does not
  pay for itself.
- **-O3 buys little and costs flash.** On the reference kernel, -O3 saves 1.9%
  (9,463 us) for 8,282 B more flash; `-O3 -funroll-loops` saves 4.2% for
  11,238 B more. On K3, -O3 saves 3.9% (6,448.5 us) for 5,054 B more flash.
  -O3 with unrolling is slightly slower than -O3 alone on K3 (6,452.0 us), so
  the extra 6,914 B buys nothing.

## Two code-generation faults found on hardware

The first collection run exposed two faults that the host checks and the boot
self-test did not catch. Both were fixed before the final collection; the
first run's CSVs were deleted and every variant re-collected.

1. **The asm kernels left AVR-GCC's zero register dirty.** `mul`, `mulsu` and
   `muls` write the high byte of the product to r1. AVR-GCC treats r1 as
   permanently zero and does not re-zero it after inline asm. The caller's
   loop and pointer arithmetic then became data-dependent. `k3` answered some
   test rows and hung on others (rows 0, 2, 3 and 5 of the test split hung;
   rows 1 and 4 answered), and `b1`/`b2` with block > 1 scored about 20%
   (chance). The boot self-test still passed because its 8-pair vector did not
   exercise the corrupted path in the caller. Fixed by appending `clr r1` to
   `dot_flash_asm` and `dot_sram_asm`.

2. **The asm helpers were inlined.** With operands pinned to X (r26) and Z
   (r30), GCC's register allocator produced wrong code when the helpers were
   inlined. `k3_o3` disagreed with K0, and the block paths were wrong even at
   -Os. Marking `dot_flash_asm`, `dot_sram_asm` and `copy_weights`
   `__attribute__((noinline))` isolates their register use. The cost is one
   call per neuron, which is inside the noise at 42-32-16-5.

One transient upload failure remains in `results/errors.txt` (`k3`, session 3,
"programmer is not responding"). The same build uploaded and ran on retry, and
the row is complete.

A cosmetic defect was left in place: the boot self-test prints
`{selftest,...,1` without the closing brace. The host ignores lines whose
first field is `selftest`, so it does not affect any measurement; the source
was not changed after collection.

## Deviations and limits

- **K4 was not built.** It is optional in the plan.
- **Third-party adapters were not built.** Also an optional phase; nothing is
  claimed about emlearn or the `NeuralNetworks` library here.
- **The int32 accumulators are not exposed over serial.** The plan asks for
  bit-identical accumulators; the harness can only compare argmax. The boot
  self-test compares the asm result with the C kernel, but the full-split
  accumulator equality is not observable through the response. `agreement vs
  k0` is therefore argmax agreement.
- **K0 is a reimplementation, not the unchanged reference.** The unchanged
  reference was run separately (Phase 0 above) and is the number used for all
  speedup ratios.
- **Peak stack is a boot-paint bound** on the exercised path, not a worst-case
  over every branch.
- **Timer1, not `micros()`,** supplies the stage timings (0.5 us per tick,
  overflow-counted). The harness `infer_us` field is still `micros()`-based, as
  in the stored reference, so it can be compared with the 10.66 ms gate.
- **One board, one cable, uncontrolled temperature.** Three shuffled sessions
  expose run-to-run spread; they do not turn this into a multi-board result.

## Open questions answered

1. **Does the reference reproduce?** Yes. The unchanged firmware gives
   10,668.0 us and 0.890511 on every session, exactly the stored result.
2. **Do all variants agree with K0?** Yes, 100% argmax agreement on all 1,507
   samples for all 24 variants. The asm faults above were found and fixed
   before the final run.
3. **Does the block-buffering penalty reproduce?** Yes. B0 is 21.6% slower
   than K0 at K=8. The asm copy cuts the copy time from 2,228 us to 1,740 us,
   but block buffering is still 23.7% slower than direct-flash K3.
4. **Does -O3 matter?** It gives 1.9-4.2% for 8-11 KB of extra flash on the
   reference kernel and 3.9% for 5 KB on K3. It is a size counter-example, not
   a useful default for this part.
