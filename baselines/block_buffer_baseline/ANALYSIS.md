# Analysis

Baseline C changes one thing against the direct-flash reference: weights are
copied from flash into an SRAM buffer in blocks of K output-neuron rows before the
multiply-accumulate. Everything else is held constant. The independent variable is
K. The measured dependents are memory and latency; accuracy is a correctness
constraint.

## Method

- Boundary: `mlp_infer()`, all three layers, softmax excluded. Matching the
  TinyMaix probe. The flash-to-SRAM copy sits inside this boundary in Baseline C.
- The reference and Baseline C carry identical instrumentation: per-layer timers,
  a preprocessing timer, a softmax timer, free-RAM sampling, and a boot-time
  stack paint for the true stack high-water mark.
- The buffer is `int16_t wbuf[BLOCK_K * 42]`, one static array reused by every
  layer (42 is the widest input). Allocated bytes are `K * 42 * 2`.
- K is a compile-time constant, so the compiler lays out each build separately.
- The int16 model consumes the parsed features directly, so preprocessing is empty
  (`prep_us = 0`) for the reference and for Baseline C. This is reported, not
  hidden, so the end-to-end boundary is explicit.
- Same FQBN, flags, board, checkpoint, dataset split, and arithmetic as the
  reference. The reference was re-run in the same session under the same
  instrumentation.

## Memory (compiler reports)

| Build | K | Buffer B | Flash B | Static SRAM B | Stack HWM B | Static+stack B | Loop-sampled peak B |
|---|---|---|---|---|---|---|---|
| reference | - | 0 | 22,486 | 1,033 | 101 | 1,134 | 1,053 |
| block | 1 | 84 | 22,620 | 1,121 | 97 | 1,218 | 1,137 |
| block | 2 | 168 | 22,798 | 1,205 | 97 | 1,302 | 1,221 |
| block | 4 | 336 | 22,800 | 1,373 | 97 | 1,470 | 1,389 |
| block | 8 | 672 | 22,800 | 1,709 | 97 | 1,806 | 1,725 |

Static SRAM is `1,033 + K*84 + 4`. The 4 bytes are the timer set the instrumentation
adds; the buffer is the only new allocation. Flash and static SRAM are the
`arduino-cli compile` reports.

Three peak figures appear, and they are not the same measurement:

- **Stack HWM** is the boot-time stack paint, the same routine TinyMaix uses:
  `paint_stack` fills the free RAM above the heap with a sentinel, and
  `measure_stack` finds the deepest byte the stack overwrote. It covers the
  deepest in-inference call path because the sentinel is only erased where the
  stack actually reached. For every build it is 97 to 101 B.
- **Static + stack** is the implied worst case the workload can touch, static SRAM
  plus the measured stack high-water. This is the number with meaning for headroom.
- **Loop-sampled peak** (`2048 - min free RAM`, the repository's definition) reads
  about 20 B above static SRAM because free RAM is sampled at loop level after the
  stack has unwound. It is kept only for continuity. It is *not* a verified maximum
  stack requirement: for the reference it reads 1,053 B while static + stack is
  1,134 B, an 81 B understatement.

Real headroom is `2048 - (static + stack)`: 914 B for the reference, 242 B for K=8.

Flash grows from code, not data: the weights are byte-identical across every build
(`model_flash_bytes` is 4,296 for all). K=1 adds 134 bytes over the reference; K=2,
4, and 8 settle around +314 bytes as the block loop stops unrolling.

K=8 leaves 339 bytes of static SRAM and the toolchain raises its low-memory
warning. Under the full workload (1,507 accuracy samples plus 300 timing samples)
it ran without a reset, and its measured stack high-water is the same 97 B as every
other K. It is feasible at this workload with 242 B of measured headroom, thin but
real. That does not cover paths outside the timed inference (a deeper serial parse
or an interrupt storm), which were not exercised.

## Correctness (measured, host and device)

`validate_block.py` parses the same `model.h` the firmware compiles and runs both
forward passes over all 1,507 test samples with the AVR arithmetic (int32
accumulate, float32 scale/bias, int16 hidden saturation). Every K produced
identical logits to direct flash on every sample.

On the device, every build scored 0.8905 (1,342 / 1,507) and agreed with the
reference's predicted class on all 1,507 samples. The reference itself scored
0.8905, matching the firmware-faithful simulation exactly.

### A note on the published int16 accuracy

The repository's published int16 accuracy is 0.8958. The firmware scores 0.8905,
which the integer simulation reproduces to the sample. The difference is expected:
`compare_models.py` computes its int16 number by dequantizing the weights to float
(`w * scale`) and running a float matmul with continuous activations, while the
firmware accumulates in int32 and then scales, with int16 hidden activations. The
0.8958 figure describes the dequantized-float model; 0.8905 is what the integer
firmware does. The float model itself scores 0.8958; the firmware-faithful int16
path scores 0.8905. Both the reference and Baseline C run the integer path, so their
head-to-head comparison is unaffected.

## Latency (300 inferences, copy included)

| Build | K | Infer mean us | Median | Std | Min | Max | vs ref |
|---|---|---|---|---|---|---|---|
| reference | - | 10,668.8 | 10,668 | 3.3 | 10,664 | 10,676 | - |
| block | 1 | 12,824.6 | 12,824 | 3.4 | 12,820 | 12,832 | +20.2% |
| block | 2 | 12,839.4 | 12,840 | 3.5 | 12,834 | 12,846 | +20.3% |
| block | 4 | 12,626.1 | 12,626 | 3.3 | 12,620 | 12,632 | +18.3% |
| block | 8 | 12,510.8 | 12,510 | 3.0 | 12,508 | 12,516 | +17.3% |

The spread is about 3 us over 300 runs, so the ordering is real. Block buffering
is slower than direct flash at every K.

### End-to-end (preprocessing + inference + softmax)

`prep_us` is 0 for both builds, so end-to-end is `infer + softmax`. Softmax costs
982.9 us on the reference and 985.1 to 985.5 us on every block build:

| Build | K | End-to-end mean us | vs ref |
|---|---|---|---|
| reference | - | 11,651.7 | - |
| block | 1 | 13,809.8 | +18.5% |
| block | 2 | 13,824.9 | +18.5% |
| block | 4 | 13,611.2 | +16.8% |
| block | 8 | 13,496.2 | +15.8% |

Both boundaries tell the same story: block buffering is slower. The reference and
Baseline C share a preprocessing step of zero, so the end-to-end gap is smaller
than the TinyMaix comparison (TinyMaix adds 2,812 us of int8 input quantization)
but has the same sign.

Per-layer and copy means (us):

| Build | K | L0 | L1 | L2 | Copy | Copy share |
|---|---|---|---|---|---|---|
| reference | - | 7,219 | 2,904 | 534 | - | - |
| block | 1 | 8,682 | 3,478 | 648 | 2,428 | 18.9% |
| block | 2 | 8,687 | 3,482 | 654 | 2,341 | 18.2% |
| block | 4 | 8,555 | 3,416 | 639 | 2,269 | 18.0% |
| block | 8 | 8,489 | 3,383 | 623 | 2,229 | 17.8% |

### Why it is slower

The copy is measured on its own. Subtracting it from `infer_us` leaves the time
spent computing from the buffered weights:

| Build | K | Compute (infer - copy) us |
|---|---|---|
| reference | - | 10,668.8 (no copy) |
| block | 1 | 10,398 |
| block | 2 | 10,499 |
| block | 4 | 10,357 |
| block | 8 | 10,281 |

The buffered MAC is cheaper than the direct-flash MAC, by 170 to 387 us. The copy
costs 2,229 to 2,428 us. The copy is larger than the entire penalty, so the result
is a net loss: the gain from reading SRAM during the MAC is more than cancelled by
the cost of moving the data out of flash first.

That fits AVR: flash and RAM are separate address spaces, so the weights are read
through `LPM` either way, once during `memcpy_P` and again from SRAM during the
MAC. Direct flash reads them once. Block buffering adds a second pass over the same
bytes.

Latency drops as K grows (except K=2, which is 15 us above K=1, outside the 3 us
noise band). Larger blocks copy the same total bytes in fewer, larger `memcpy_P`
calls and set up the block loop less often, which trims the copy overhead. It never
closes the gap.

## Conclusion

Block buffering did not improve latency at any tested block size. It is 17 to 20
percent slower than direct flash at the inference call, 16 to 19 percent slower end
to end, and costs 84 to 672 bytes of SRAM. The mechanism is clear from the copy-time
breakdown: the buffered MAC is faster, but the copy dominates. The smallest buffer
is not the best trade-off either, since K=1 is both the slowest and gives up
nothing in accuracy or size relative to the larger K. If buffering is to pay off,
the copy has to be avoided or overlapped; on this MCU with these weights it is pure
overhead.

This tests one execution strategy. It does not rank TinyML runtimes or other
buffering methods.
