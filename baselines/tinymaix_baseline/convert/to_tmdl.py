"""Official path, step 2: TFLite -> .tmdl using the official reader + our packer.

Reads the .tflite with the *unmodified* upstream tflite_reader, then packs the
.tmdl with tmdl_pack (the only deviation: the FC activation is written into the
spare reserve word instead of being dropped).

Also tries the stock `tflite2tmdl` so the ReLU gap is demonstrated, not asserted.

Usage:
    python convert/to_tmdl.py --tflite convert/asl_tflite.tflite --out convert/asl_tflite
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

TS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TS / "upstream" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tmdl_pack as tp  # noqa: E402
from tflite_reader import read_tflite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="convert/asl_tflite.tflite")
    ap.add_argument("--out", default="convert/asl_tflite")
    args = ap.parse_args()

    quiet = lambda *a, **k: None  # noqa: E731
    layers = read_tflite(args.tflite, log_func=quiet)

    print(f"{len(layers)} layers read")
    for i, l in enumerate(layers):
        ws = np.asarray(l["w_scale"])
        print(f"  [{i}] {l['name']:16s} in={l['in_shape']} out={l['out_shape']} "
              f"w_scale_n={ws.size} act={l.get('fused_activation_function')} "
              f"in_s={l['i_scale']:.6g} out_s={l['o_scale']:.6g}")

    raw, info = tp.pack_tmdl(layers, args.out + ".tmdl", out_deq=1, in_dims=[42], out_dims=[5])
    Path(args.out + ".tmdl").write_bytes(raw)
    print("packed", info)

    import json
    meta = {
        "method": "tflite_int8_ptq",
        "tflite": args.tflite,
        "tflite_bytes": Path(args.tflite).stat().st_size,
        "layer_cnt": len(layers),
        "acts": [int(l.get("fused_activation_function") or 0) for l in layers],
        "in_scales": [float(l["i_scale"]) for l in layers],
        "out_scales": [float(l["o_scale"]) for l in layers],
        "out_zeropoints": [int(l["o_zeropoint"]) for l in layers],
        "w_scales": [float(np.asarray(l["w_scale"]).flatten()[0]) for l in layers],
        "model_size": info["model_size"],
        "mdl_buf_len": info["mdl_buf_len"],
        "lbuf_len": info["lbuf_len"],
        "layer_sizes": info["layer_sizes"],
    }
    Path(args.out + ".json").write_text(json.dumps(meta, indent=2))

    with open(args.out + "_layers.pkl", "wb") as f:
        pickle.dump(layers, f)

    # demonstrate the stock behaviour: upstream pack_fc never reads
    # fused_activation_function, so it writes 0 into the reserve word.
    print("\n--- stock tflite2tmdl behaviour (ReLU dropped) ---")
    import copy
    dropped = copy.deepcopy(layers)
    for l in dropped:
        l.pop("fused_activation_function", None)
    stock, _ = tp.pack_tmdl(dropped, None, out_deq=1, in_dims=[42], out_dims=[5])
    Path(args.out + "_stock.tmdl").write_bytes(stock)
    diff = [i for i in range(min(len(raw), len(stock))) if raw[i] != stock[i]]
    print(f"ours={len(raw)}B stock={len(stock)}B differing_bytes={len(diff)} at {diff}")


if __name__ == "__main__":
    main()
