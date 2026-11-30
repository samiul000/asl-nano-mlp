# Paste-ready text for the paper (avr_baseline)

Measured text. Every number below is from `results/summary.csv` or
`results/phase0_reference/`; the unchanged reference is kept separate from the
serial-only K0 row.

> We re-implemented the same 42-32-16-5 int16 network on the same ATmega328P
> with a set of optimised kernels, keeping the weights, feature encoding,
> serial protocol and 1,507-sample test split fixed. The unchanged shipped
> firmware was run first as a gate and reproduced its stored result exactly:
> 10,668.0 us median inference and 0.890511 accuracy (1,342/1,507) in each of
> three sessions. All 24 variants then matched that accuracy and agreed with
> the reference on every sample.
>
> A pointer-walk rewrite (K1) produced the same binary as the reference loop
> (K0), so it changed nothing. Manual unrolling (K2) was slower than K0 at
> every factor tried (11.06 ms at 2, 9.99 ms at 8). The inline-assembly kernel
> (K3), which uses `lpm Z+` and the hardware multiplier for the 16x16 product,
> reduced median inference to 6.71 ms (1.59x against the unchanged reference)
> for 242 B more flash and 16 B more static SRAM than K0. Compiling K3 at -O3
> reached 6.45 ms (1.65x) for 5,054 B more flash; -O3 with unrolling was
> slightly slower at 6.45 ms and 6,914 B larger again.
>
> Block buffering did not pay for itself. With the reference kernel, the K=8
> block build took 11.73 ms, 21.6% slower than direct flash, because copying
> weights into SRAM cost 2.23 ms per inference and 672 B of static SRAM. A
> hand-written copy loop cut the copy to 1.74 ms and the total to 8.30 ms, but
> that is still 23.7% slower than direct-flash K3. For a 4.3 KB model on this
> part, the copy dominates.

Method paragraph (for the paper's experimental section):

> The baseline firmware is a single parameterised sketch compiled per
> configuration for `arduino:avr:nano:cpu=atmega328old`; flash and static SRAM
> are read from the compiler's own report, and peak stack is measured by
> painting the free RAM at boot. Inference is timed with Timer1 at prescaler 8
> (0.5 us per tick, overflow-counted); `micros()` is not used for stage timing
> because its resolution is 4 us. Each variant is flashed and run in three
> sessions with the variant order shuffled between sessions. Every variant is
> checked for argmax agreement with the reference on the full test split
> before it is timed. The unchanged shipped firmware is built from its own
> source tree and run through the same harness as the Phase 0 gate.
