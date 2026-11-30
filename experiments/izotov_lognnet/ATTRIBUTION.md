# Attribution: Izotov et al. LogNNet

The reservoir network, its constants, the generator `w = A*sin(i/S*pi/B)` followed
by `w = 1 - r*w*w`, the normalisation formula and the sigmoid output layer come
from:

- Izotov, Y., Velichko, A., Boriskov, P. "LogNNet: A Lightweight Neural Network
  for Resource-Limited Devices." arXiv:2105.02953.
- Repository: https://github.com/izotov93/LogNNet_Arduino
- Commit used: `d4088176f1f493964b1fce04ec9d87ab25aef359`
  (cloned to `third_party/izotov_LogNNet_Arduino/`; their files are untouched).

No licence file was present in the repository listing at that commit. The
licence is therefore unconfirmed. Do not redistribute their files as part of a
published repository without checking with the authors.

## Files copied or derived

| path | status |
|---|---|
| `third_party/izotov_LogNNet_Arduino/` | upstream clone, unmodified |
| `experiments/izotov_lognnet/phase0/LogNNet_Arduino/` | byte-identical copy, renamed folder so arduino-cli accepts the sketch; hashes in `phase0/PROVENANCE.md` |
| `experiments/izotov_lognnet/phase1_debug/LogNNet_Arduino_Debug/` | copy with print statements added; `LogNNet.h` byte-identical to upstream |
| `experiments/izotov_lognnet/firmware/lognnet_asl/` | new firmware; reproduces their L0 loop and adds L1-L3, the ASL input mapping and the timing harness |

The training side is a re-implementation, not theirs: they publish no training
script. `reference.py`, `validate_constants.py`, `train_adapt.py` and
`export_headers` (inside `train_adapt.py`) were written for this work.

## Changes to the copied sketch

Phase 1 debug build, relative to `phase0/LogNNet_Arduino/`:

1. Added `#include`-visible `ShRaw[P+1]` and copied `Sh` into it before
   normalisation.
2. After the 784th byte, print `H:` (raw hidden values), `N:` (normalised values)
   and `D:` (digit), each on its own line.
3. No arithmetic, loop order, constant or type was changed.

The adaptation firmware differs by design: S=42, M=5, int16 W2, integer
normalisation, per-stage timing, and the serial request protocol. It does not
copy their input loop verbatim; L0 keeps their loop order and float operations.
