"""Round-trip check for tmdl_pack + verify_int.parse_tmdl.

Packs a small FC/ReLU/FC spec, parses it back, and asserts the byte layout,
offsets, scales, weights, bias fusion and the reserve->activation extension all
survive. This is the smallest thing that fails if the packer drifts from the
TinyMaix format.

    python convert/test_tmdl_pack.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tmdl_pack as tp  # noqa: E402
import verify_int as vi  # noqa: E402


def make_fc(in_c, out_c, in_s, in_zp, out_s, out_zp, act, seed, is_output=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(-127, 128, size=(out_c, in_c)).astype(np.int8)
    ws = float(rng.uniform(0.001, 0.02))
    b = rng.integers(-1000, 1000, size=(out_c,)).astype(np.float32)
    return {
        "name": "FULLY_CONNECTED",
        "is_keep": 0,
        "is_output": is_output,
        "in_shape": [1, in_c],
        "out_shape": [1, out_c],
        "i_scale": in_s,
        "i_zeropoint": in_zp,
        "o_scale": out_s,
        "o_zeropoint": out_zp,
        "weight": w.astype(np.float32),
        "w_scale": np.array([ws], dtype=np.float32),
        "w_zeropoint": np.array([0]),
        "bias": b,
        "fused_activation_function": act,
    }


def main():
    layers = [
        make_fc(42, 32, 1000 / 255, -128, 0.05, -128, 1, 1),
        make_fc(32, 5, 0.05, -128, 0.1, -20, 0, 2, is_output=1),
    ]
    raw, info = tp.pack_tmdl(layers, None, out_deq=1, in_dims=[42], out_dims=[5])

    assert len(raw) == info["model_size"]
    assert len(raw) % 8 == 0, "model not 8-byte aligned"

    m = vi.parse_tmdl(raw)
    assert m["layer_cnt"] == 2
    assert m["mdl_type"] == 0
    assert list(m["in_dims"]) == [1, 1, 1, 42], m["in_dims"]
    assert list(m["out_dims"]) == [1, 1, 1, 5], m["out_dims"]

    l0, l1 = m["layers"]
    # activation extension survived
    assert l0["act"] == 1 and l1["act"] == 0, (l0["act"], l1["act"])
    # scales rounded through float32 survive
    assert abs(l0["in_s"] - 1000 / 255) < 1e-4
    assert l0["in_zp"] == -128 and l1["out_zp"] == -20
    # weights byte-identical
    assert np.array_equal(l0["w"], layers[0]["weight"].astype(np.int64))
    assert np.array_equal(l1["w"], layers[1]["weight"].astype(np.int64))
    # bias got the -in_zp*sum(w) fusion, rounded to int32
    mzp = layers[0]["i_zeropoint"]
    expect = np.round(layers[0]["bias"] + (-mzp) * layers[0]["weight"].sum(axis=1)).astype(np.int64)
    assert np.array_equal(l0["b"], expect), "bias fusion mismatch"
    # first layer reads its input from offset 0
    assert l0["in_oft"] == 0
    # output layer reserves float space and is flagged
    assert l1["is_out"] == 1

    # end-to-end: a random feature vector produces 5 in-range logits
    logits = vi.run_one(m, np.zeros(42) + 500.0)
    assert logits.shape == (5,)
    assert np.all(logits >= -128) and np.all(logits <= 127)

    print("OK: tmdl_pack round-trip (%d B, buf=%d, lbuf=%d)" %
          (info["model_size"], info["mdl_buf_len"], info["lbuf_len"]))


if __name__ == "__main__":
    main()
