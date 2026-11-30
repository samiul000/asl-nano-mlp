# Limitations and open items

Real limits and findings from the work. Nothing here is guessed.

## Configuration feasibility

- No configuration failed. K = 1, 2, 4, 8 all compile within 30,720 bytes of flash
  and all ran on the board.
- K=8 leaves 339 bytes of static SRAM and the toolchain prints `Low memory
  available, stability problems may occur`. It was not a runtime failure: the build
  completed 1,507 accuracy samples and 300 timing samples with no reset and no
  invalid output. It is classified feasible for this workload. Its measured stack
  high-water is 97 B, so static + stack is 1,806 B and the real headroom is 242 B.
  That is thin, and it does not cover paths outside the timed inference (a deeper
  serial parse or an interrupt storm), which were not exercised.
- Static SRAM is `1,033 + K*84 + 4`. The 4 bytes are the instrumentation's timers,
  present even at K=1.

## Reference-number provenance

The repository's published int16 accuracy (0.8958) is produced by
`compare_models.py` via dequantized-float matmul with continuous activations
(`w * scale`), not by the firmware's `int32 accumulate -> scale` path. The firmware
scores 0.8905, which the integer simulation reproduces exactly, and agrees with the
published predictions on 98.34 percent of samples. The published int16 row
therefore describes a float-dequantized model. Baseline C and the reference both run
the integer path, so their head-to-head comparison is unaffected; this note only
keeps the two numbers from being conflated.

## Reference layout quirks

- The bias arrays are declared at the layer input width (`bias0[42]`, `bias1[32]`,
  `bias2[16]`) but only the first `N_out` entries (32, 16, 5) are populated and
  read. The clearing tail is an exporter quirk and does not change results.
- Weights are output-neuron-major, so a K-block is K contiguous rows. This was
  verified before coding rather than assumed.

## Measurement caveats

- The copy-versus-compute split subtracts the `memcpy_P` time from `infer_us`. The
  copy timer wraps only the `memcpy_P` call, so a small amount of loop setup is
  attributed to compute. The direction of the result does not depend on this: the
  copy timers alone (2,228 to 2,428 us) exceed the total penalty at every K.
- Latency is one fixed input vector (`[500]*42`), sent 300 times, as in the
  reference bench. Other inputs shift the per-neuron work slightly but the
  architecture and block structure are unchanged.
- Two peak figures are reported separately and never combined. The loop-sampled
  `2048 - min free RAM` (the repository's definition) reads ~20 B above static SRAM
  and is an understatement: for the reference it reads 1,053 B where static + stack
  is 1,134 B. The stack-paint high-water (97-101 B) is the same boot-time
  measurement TinyMaix uses and covers the deepest in-inference call path. The
  meaningful headroom is `2048 - (static + stack)`.
- Latency ordering is stable (about 3 us of spread over 300 runs), but K=2 sits
  15 us above K=1, which is outside that band. The cause was not investigated; it
  is likely code-generation differences between the two builds (flash sizes differ
  by 178 bytes).
- Comparison is against the serial-only instrumented build
  (`block_buffer_baseline/firmware/reference/`, 22,486 B / 1,033 B), not the shipped
  full firmware (23,778 B / 1,098 B), so the display path is not part of the
  difference. Both firmwares keep the OLED library linked and call `display.begin`,
  matching the reference timing build. The 118 B / 6 B added over the plain
  serial-only timing build is the shared instrumentation.
- All results are from one board. K=8's behavior on a second unit is not known.
