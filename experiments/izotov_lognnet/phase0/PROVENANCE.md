# Phase 0 provenance

The sketch in `phase0/LogNNet_Arduino/` is a byte-identical copy of the pinned
upstream repository, renamed only by its containing folder so arduino-cli can
find the sketch (arduino-cli requires `<folder>/<folder>.ino`; upstream ships
`izotov_LogNNet_Arduino/LogNNet_Arduino.ino`).

| item | value |
|---|---|
| upstream | https://github.com/izotov93/LogNNet_Arduino |
| commit | `d4088176f1f493964b1fce04ec9d87ab25aef359` |
| `LogNNet_Arduino.ino` SHA-256 | `D6FD74BC60E59DD5EEF1B071FC594EC27B917B7FD664A6D3C337A88D7BEE8F61` |
| `LogNNet.h` SHA-256 | `246EF3B23BD0B11ECDC3707AB4784120F88B36240A934C12B6D9A8F7E2CF2595` |

Nothing in the copied files was edited. Evidence that the copy is identical:
the hashes above were recomputed on both files after copying.

Over-clocking note: the sketch compiles to 5,934 B flash / 1,605 B static SRAM
(78% of SRAM) on the Nano target. arduino-cli emits the
`Low memory available` warning; that is upstream's design, reported as-is.
