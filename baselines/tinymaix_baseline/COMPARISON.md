# Comparison: TinyMaix int8 vs the direct-flash reference

Same board, same task, same checkpoint origin, same session. The two firmwares
differ in precision and in how the multiply-accumulate runs, so the latency
difference is not runtime-only.

## What is held constant

| Item | Value |
|------|-------|
| MCU | ATmega328P, 16 MHz (Arduino Nano) |
| Feature set | 42 hand-landmark features, raw 0-1000 integers |
| Topology | 42-32-16-5 |
| Training checkpoint | `model.pt` (`weights.npz` reproduced it exactly) |
| Test split | `dataset/test.csv`, 1507 samples |
| Inferences timed | 300 (latency), 1507 (accuracy) |
| Timing boundary | the inference call only: `tm_run()` for TinyMaix, `mlp_infer()` for the reference |
| Instrumentation | per-layer timers, preprocessing, softmax, free RAM, boot-time stack paint |
| Serial output | outside the timed region in both |

Both firmwares run the same architecture. The reference sends int16 inputs and
consumes them directly. TinyMaix takes the same raw features and quantizes them on
device with `TMPP_FP2INT`; that step is excluded from `tm_run()` but included in
the end-to-end figure.

## Accuracy

Three quantities, same held-out split, kept separate:

| Quantity | Accuracy |
|---|---|
| Floating-point model | 0.8958 |
| Firmware-faithful INT16 (the reference) | 0.8905 |
| TinyMaix INT8 | 0.9237 |

The **primary device-to-device comparison is 0.8905 vs 0.9237**, the two paths
that actually run. The float figure is a different implementation and is not the
reference firmware's accuracy.

The earlier published int16 row of 0.8958 was the repository's `compare_models.py`
result, which dequantizes int16 weights to float and runs a float matmul: it is
the float model, not the integer firmware. The integer firmware scores 0.8905,
which the integer simulation reproduces to the sample.

Agreement on the same split:

| | float | int16 firmware | int8 TinyMaix |
|---|---|---|---|
| float | 1.0000 | 0.9834 | 0.9536 |
| int16 firmware | 0.9834 | 1.0000 | 0.9516 |
| int8 TinyMaix | 0.9536 | 0.9516 | 1.0000 |

Accuracy and agreement are different statements. TinyMaix int8 is more accurate
than the int16 firmware but agrees with the float model less often. Its own
software reference (the integer simulation of the same `.tmdl`, 0.9224) agrees
with the device on 0.9881 of samples (18 mismatches, listed in
`../crosscheck/accuracy_crosscheck.json`).

## Memory

| | TinyMaix int8 | Reference int16 (serial-only) | Reference int16 (full, published) |
|---|---|---|---|
| Firmware flash | 10,262 B (33%) | 22,486 B (73%) | 23,778 B (77%) |
| Model data | 2,624 B | 4,296 B | 4,296 B |
| Static SRAM | 1,016 B (49%) | 1,033 B (50%) | 1,098 B (54%) |
| Stack high-water | 129 B | 101 B | not measured |
| Static + stack | 1,145 B | 1,134 B | - |
| Loop-sampled peak (`2048 - min free RAM`) | 1,064 B | 1,053 B | 1,098 B |

Flash and static SRAM are compiler reports. The stack high-water is the same
boot-time stack-paint measurement in both firmwares and covers the deepest
in-inference path. The loop-sampled peak is the repository's `2048 - min free RAM`
read at loop level; it understates the true peak because the stack has already
unwound (reference: 1,053 B sampled vs 1,134 B static + stack). Both are reported
so neither is read as more precise than it is. Real headroom is 903 B (TinyMaix)
and 914 B (reference).

TinyMaix saves 12,224 B of flash. Its static SRAM is 17 B below the serial-only
reference, so the SRAM difference is small, not large.

The full reference column is the shipped `sign_language_nano` firmware with OLED
display code. The serial-only build is the primary comparison; the full firmware
was not re-measured.

## Latency

| Metric | TinyMaix int8 | Reference int16 | vs reference |
|---|---|---|---|
| Inference call | 12,524.2 us | 10,668.8 us | +17.4% |
| Preprocessing | 2,812.0 us | 0 us | - |
| Softmax | 992.5 us | 982.9 us | +1.0% |
| End-to-end | 16,328.7 us | 11,651.7 us | +40.1% |

The reference figures here are re-measured in this session with the same
instrumentation, not the published 10,710 us. That published number was the full
OLED firmware and is not used as a fresh measurement.

The inference-call difference is 17.4%. That compares the timed model calls, not
the pipelines: TinyMaix must quantize raw features to int8 on device (2,812 us of
float math with no FPU), while int16 consumes them directly. End-to-end, from the
raw features in RAM to the predicted class (softmax included, serial excluded),
TinyMaix is 40.1% slower.

### Why the inference call is slower

Not because int8 arithmetic is slow. The AVR port reads every weight byte out of
PROGMEM with `pgm_read_byte`, one per multiply, and uses 32-bit float for each
per-layer requantize, where the reference keeps weights in a RAM array. Per-layer
means, TinyMaix: layer 0 (42x32) 8,173 us, layer 1 (32x16) 3,406 us, layer 2
(16x5) 849 us. This is an AVR port cost, not a TinyMaix property on hardware with
an FPU or faster flash access.

## Why the int8 model is more accurate

The int8 model scores 2.8 points above the int16 firmware. A controlled comparison
(`../crosscheck/quant_granularity.py`) changes one variable at a time on the same
split and calibration set:

| Weights | Evaluation | Accuracy |
|---|---|---|
| float | float matmul | 0.8958 |
| int8 per-row | dequantised-float matmul | 0.8845 |
| int8 per-tensor | dequantised-float matmul | 0.9210 |
| int8 per-tensor | full-integer (TinyMaix path) | 0.9224 |

Per-tensor weight granularity alone accounts for most of the gain (0.8845 to
0.9210); the activation quantization adds about 0.0014. So the advantage is a
property of the quantization scheme on this split, not evidence that TinyMaix is a
more accurate runtime. It is one split and one calibration set, and it does not
establish that per-tensor quantization generalizes.

Calibration used `dataset/train.csv` only; no test sample was used to fit the
quantization.

## Summary

At equal topology and test split, TinyMaix int8 is 3.3 points more accurate than
the int16 firmware (0.9237 vs 0.8905), uses 54% less flash, fits in 17 B less
static SRAM, and is 17% slower at the inference call or 40% slower end to end. The
accuracy edge traces to per-tensor weight quantization in a controlled comparison,
not to the runtime. Nothing here is estimated: memory is from `arduino-cli
compile`, accuracy is the on-device 1507-sample run, and latency is 300 device
timings.
