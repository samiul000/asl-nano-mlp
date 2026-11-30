# Reference implementation (direct-flash, int16)

Established before writing Baseline C. All values below come from reading the
code and from compiler output, not from an estimate.

## Files

- Firmware: `firmware/sign_language_nano/sign_language_nano.ino` (shipped, with
  OLED) and `experiments/firmware/sign_language_nano_timing/sign_language_nano_timing.ino`
  (serial-only copy with `micros()` probes). Baseline C is compared against a
  serial-only build because both exclude the display path. For the re-measurement
  the timing probe is copied to `block_buffer_baseline/firmware/reference/` and
  given the same instrumentation as the TinyMaix probe (stack paint and a
  `total_us` field); the inference arithmetic is unchanged.
- Weights: `firmware/sign_language_nano/model.h`, SHA-256
  `212ec3dee50604313c69dd4427d4ccd8c1fcb463f053cd6e1919f4f61bcbe2d2`, 13,941 B.
  The timing build's `model.h` is byte-identical.

## Checkpoint and build

- Checkpoint: `model.pt`, topology 42-32-16-5, about 1,989 parameters.
- Commit at the start of this work: `26a236ec017fc1bfc92811fe2183fc13aab758d5`.
  Working tree had `.gitignore` modified and the baseline directories untracked.
- Build: arduino-cli 1.5.2-rc.1, core `arduino:avr` 1.8.8, avr-gcc 7.3.0,
  `-Os` default, FQBN `arduino:avr:nano:cpu=atmega328` (or `atmega328old` to
  upload to this board).

## Numerical behavior

- Precision: INT16 weights in `PROGMEM`. Per-neuron `float` weight scale and
  `float` bias. Accumulator `int32_t`.
- Activation and output: hidden layers apply ReLU then saturate to int16,
  `z > 0 ? (int16_t)min(z, 32767.0f) : 0`. The output layer writes raw `float`
  logits with no activation.
- Softmax: max-subtract, `exp()`, normalize. Runs after `mlp_infer()`.

### Weight layout

Weights are output-neuron-major, one contiguous row per output neuron:

| Array | Shape | Index | Bytes/row |
|---|---|---|---|
| `W0` | 32 x 42 | `W0[j*42 + i]` | 84 |
| `W1` | 16 x 32 | `W1[j*32 + i]` | 64 |
| `W2` | 5 x 16  | `W2[j*16 + i]` | 32 |

Accumulation runs `i` from 0 to `N_in - 1` in order, int32.

### Scales and biases

Per-neuron, `float`, in `PROGMEM`: `W0_scale[32]`, `bias0[42]`, `W1_scale[16]`,
`bias1[32]`, `W2_scale[5]`, `bias2[16]`. The bias arrays are declared at the
layer's input width (42/32/16) but only the first `N_out` entries (32/16/5) are
populated and read; the loops index `j < N_out`. The clearing tail is an exporter
quirk and does not affect results.

### Per-neuron operation

```
acc = sum over i of input[i] * W[j*N_in + i]
z   = (float)acc * W_scale[j] + bias[j]
out = z > 0 ? (int16_t)min(z, 32767.0f) : 0     // hidden layers
out = z                                          // output layer, float logits
```

## Timing boundaries

- `mlp_infer()` (the three layers) is the primary boundary. Serial and softmax
  are outside it. `t_l0`, `t_l1`, `t_l2` are per-layer; `t_sm` is softmax.
  `lastInferUs` is `micros()` around the whole call.
- Response from the instrumented timing build (`block_buffer_baseline/firmware/reference/`):
  `{sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,peak_stack}`.
  `total_us` equals `infer_us` because the int16 input needs no preprocessing
  (`prep_us = 0`); it is reported anyway so the end-to-end boundary is explicit.

## Measured reference values

These were measured on the board in this session under the same instrumentation as
Baseline C and TinyMaix, rather than reused from a published run.

- Instrumented build: 22,486 B flash (73%), static SRAM 1,033 B (50%), 1,015 B free
  at compile. The un-instrumented serial-only build
  (`experiments/firmware/sign_language_nano_timing`) is 22,368 B / 1,027 B; the
  stack-paint and `total_us` code add 118 B flash and 6 B SRAM.
- Latency, 300 inferences: mean `infer_us` 10,668.8, median 10,668, std 3.3, min
  10,664, max 10,676. Per-layer means 7,219 / 2,904 / 534; softmax 983.
- End-to-end (`total_us + sm_us`): 11,651.7 us. Preprocessing is 0.
- Stack high-water (boot-time paint): 101 B. Static + stack = 1,134 B.
- Loop-sampled `2048 - min free RAM`: 1,053 B (minimum free 995 B). This reads
  ~81 B below static + stack because free RAM is sampled after the stack unwinds;
  it is not a verified maximum stack.
- Accuracy on `dataset/test.csv`: 0.8905 (1,342 / 1,507), which matches the
  firmware-faithful integer simulation to the sample. Agreement with the float
  model is 0.9834.
- Published full-OLED row (`results/model_comparison_all.csv`): 23,778 B flash,
  1,098 B SRAM, `infer_us` 10,710, accuracy 0.8958. This is not a freshly measured
  reference: 10,710 was the shipped firmware timing, and 0.8958 is the
  dequantized-float simulation (`compare_models.py`), not the integer firmware's
  0.8905.
