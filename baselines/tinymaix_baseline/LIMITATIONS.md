# Limitations and failed attempts

Everything here is a real limit hit during the work, not a hypothetical. Phases
1-5 are complete; the items below are the caveats on those results and the
things that still are not verified.

## Firmware bugs found on first bring-up (fixed)

The first on-device run predicted class D for every input at ~96% confidence,
while the software gate said 0.9224. Two bugs, both in the sketch:

1. `in_f` (the float input matrix) never had its `h/w/c` set. `tm_preprocess`
   computed `in_size = h*w*c = 0`, wrote nothing, and the first layer read the
   zero-initialized `mdl_buf`. Constant input, constant output. Fix: copy the
   dims from `in` after `tm_load` (`in_f = in; in_f.data = feat_in;`).
2. `infer_us` was measured with the same anchor the per-layer callback
   overwrites, so it reported only the post-processing tail (96 us) while the
   layers actually took ~13 ms. Fix: a separate start variable for `tm_run`, and
   re-anchor the callback at that point.

Both fixes are in `firmware/tinymaix_asl/tinymaix_asl.ino` (adapter code, not
upstream). The corrected device accuracy is 0.9237, matching the gate.

The bench harness had a third bug: it imported `stream.py` (which pulls in
OpenCV and mediapipe) just to find a serial port, so it failed in an environment
without the CV stack. It now uses its own `serial.tools.list_ports` lookup.

## Not run

- The Phase 2 MNIST gateway was compiled (12,174 B flash, 1,682 B SRAM, 82%,
  with the toolchain's low-memory warning) but not uploaded or run. It is
  firmware compatibility evidence, not a device result.
- `experiments/firmware/arch_current_conventional` does not build: 3,430 B
  static SRAM against 2,048 B available (167%), data section exceeds board
  space. Recorded so the repo's own failed build is not mistaken for a TinyMaix
  result.
- The reference latency used for comparison is re-measured in this session with
  the same instrumentation as TinyMaix (`block_buffer_baseline/firmware/reference`),
  giving 10,668.8 us at the `mlp_infer()` boundary. The previously published
  10,710 us belongs to the full OLED firmware and is not used as a fresh
  measurement.
- The int8 model is not bit-identical to its software reference. The integer
  simulation of the deployed `.tmdl` scores 0.9224 and the device scores 0.9237;
  they disagree on 18 of 1507 samples (agreement 0.9881). The simulator uses
  float64 for the requantize step where the AVR uses float32. The exact samples
  are in `../crosscheck/accuracy_crosscheck.json`.
- The accuracy advantage was traced with a controlled comparison
  (`../crosscheck/quant_granularity.py`): per-tensor weight quantization alone
  moves 0.8845 to 0.9210 on the same split, and the activation path adds about
  0.0014. This is one split and one calibration set; it does not establish that
  per-tensor quantization generalizes.

## Model and conversion limits

- INT16 is not loadable by TinyMaix: `upstream/tools/tflite2tmdl.py` asserts it
  unsupported at lines 280 and 352. The model was requantized to int8. It is
  labeled int8 everywhere, never as the original INT16 model.
- TFLite folds the hidden-layer ReLU into the preceding `FULLY_CONNECTED`, and
  upstream `pack_fc` writes zeros into the FC body's spare `reserve` word and
  ignores it, so a stock pack silently drops both ReLUs. Evidence: packing with
  and without the extension differs in exactly two bytes, offsets 124 and 1788.
  Fix: `convert/tmdl_pack.py` stores the activation in `reserve`; the on-device
  `tml_fc_progmem` reads it. Upstream files under `tinymaix_baseline/upstream/`
  are unchanged.
- The numpy fallback model (`convert/asl_int8_numpy.*`) differs from the TFLite
  model in 5 of 2,624 bytes but predicts identically on the test split. Only the
  TFLite artifact is wired into the firmware.

## Port and measurement limits

- The vendored AVR example copies each whole layer body into a fixed 360 B RAM
  buffer; ASL FC0 is 1664 B, so that path overflows. The adapter keeps only the
  64-byte model head and a 64-byte layer head in RAM and reads weights, bias,
  and scales straight from PROGMEM. It implements only `TML_FC` and
  `TML_RESHAPE` (the only types in this model); `tm_layers.cpp` is not
  compiled. Any model with conv or pool would need those cases added and would
  not fit the 64-byte layer head.
- The per-multiply `pgm_read_byte` and the float requantize are why TinyMaix is
  17% slower than the reference. This is an AVR-specific cost of the port, not a
  property of the TinyMaix runtime on hardware with an FPU or faster flash
  access.
- Input quantization differs from the reference: TinyMaix takes raw 0-1000
  features and quantizes on device (input scale 3.92157, zero point -128,
  round-half-away); the reference consumes the parsed features directly as int16.
  This is preprocessing: it is excluded from `tm_run()` and carried in `total_us`,
  and it is the reason the end-to-end comparison is 40% rather than the 17% seen
  at the inference call alone.
- Two peak figures are reported separately. `peak_sram_bytes` uses the repo's
  `2048 - min free RAM` definition, sampled at loop level, which understates the
  true peak because free RAM is read after the stack unwinds (1,053 B sampled
  vs 1,134 B static + stack for the reference). The stack-paint high-water mark
  (129 B for TinyMaix, 101 B for the reference) is the same boot-time
  measurement in both firmwares and covers the deepest in-inference call path.
  The two are never combined into one number.
- The int8 model was calibrated on `dataset/train.csv` only (`build_tflite.py`,
  `quantize_int8.py`); no test sample was used to fit the quantization.
- All results are from one board and one calibration set. The paper defaults
  (16 MHz, 2,048 B SRAM) are nominal; a second Nano has not been measured.
