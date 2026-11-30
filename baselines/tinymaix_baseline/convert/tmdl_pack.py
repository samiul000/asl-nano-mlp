"""Pack a TinyMaix .tmdl (INT8) file from a parsed TFLite layer list.

This is a faithful, self-contained re-implementation of the parts of upstream
``tools/tflite2tmdl.py`` that the ASL model needs (FULLY_CONNECTED + RESHAPE).
It exists for two reasons:

1. Fallback: the official tool needs TensorFlow to read the .tflite. If that
   stack is unavailable we can still pack a .tmdl from a plain layer spec.
2. Deliberate extension: upstream ``pack_fc`` ignores
   ``fused_activation_function`` and always writes 0 into the FC layer's
   ``reserve`` field. The ASL MLP needs ReLU on its hidden layers. We write the
   activation into ``reserve`` (0 none / 1 relu) and the on-device runtime reads
   it back. See tinymaix_baseline/LIMITATIONS.md.

Byte layout is byte-for-byte identical to upstream except for that one field, so
the model still loads with `tm_load` and runs with the stock layer code when the
activation is not used.

Input is the layer list produced by ``tflite_reader.read_tflite`` (a list of
dicts, one per op, with keys like name, in_shape, out_shape, in/out scale+zero
point, weight, bias, w_scale ...).
"""
import struct

import numpy as np

# --- constants (mirror tinymaix.h / tflite2tmdl.py) ---
TM_MDL_INT8 = 0
MDLBINHEAD_SIZE = 64
LAYERHEAD_SIZE = 48

TML_CONV2D = 0
TML_GAP = 1
TML_FC = 2
TML_SOFTMAX = 3
TML_RESHAPE = 4
TML_DWCONV2D = 5
TML_ADD = 6

LAYERNAME2TYPE = {
    "CONV_2D": TML_CONV2D,
    "DEPTHWISE_CONV_2D": TML_DWCONV2D,
    "MEAN": TML_GAP,
    "FULLY_CONNECTED": TML_FC,
    "SOFTMAX": TML_SOFTMAX,
    "RESHAPE": TML_RESHAPE,
    "ADD": TML_ADD,
}

TM_MDL_MAGIC = b"MAIX"


def align8(x):
    return (x + 7) // 8 * 8


def shape2dims(shape):
    dims = [len(shape)] + [1] * (3 - len(shape))
    dims.extend(shape)
    return dims


def cal_buf_size(layers, out_deq):
    """Port of upstream cal_buf_size for INT8."""
    buf_sizes = []
    keep_sizes = [0]
    for l in layers:
        if l["is_output"] and out_deq:
            buf_size = (align8(int(np.prod(l["in_shape"])))
                        + align8(int(np.prod(l["out_shape"])))
                        + align8(int(np.prod(l["out_shape"])) * 4))
        elif l["name"] == "SOFTMAX":
            buf_size = (align8(int(np.prod(l["in_shape"])))
                        + align8(int(np.prod(l["out_shape"])) * 4))
        else:
            buf_size = (align8(int(np.prod(l["in_shape"])))
                        + align8(int(np.prod(l["out_shape"]))))
        if l["name"] == "RESHAPE":
            buf_size -= align8(int(np.prod(l["in_shape"])))
        buf_sizes.append(buf_size)
    return max(buf_sizes), max(keep_sizes)


def pack_fc(l, endian):
    """Port of upstream pack_fc with the reserve->activation extension."""
    lbody = b""
    mzp = int(l["i_zeropoint"])
    mi_c = int(l["in_shape"][-1])
    mo_c = int(l["out_shape"][-1])
    w = np.asarray(l["weight"]).flatten()  # co,ci  (matches w + c*in->c)
    b = np.asarray(l["bias"]).copy() if "bias" in l else np.zeros((mo_c,), np.float32)
    tmp = np.array([np.sum(w[c * mi_c:(c + 1) * mi_c]) for c in range(mo_c)])
    b = b.astype(np.float64) + (-mzp * tmp)

    ws_oft = LAYERHEAD_SIZE + len(lbody) + 16
    ws = np.asarray(l["w_scale"], dtype=np.float32).flatten()
    ws_size = align8(mo_c * 4)
    w_oft = ws_oft + ws_size
    w_size = align8(w.size)
    b_oft = w_oft + w_size
    b_size = align8(b.size * 4)

    lbody += struct.pack(endian + "I", ws_oft)
    lbody += struct.pack(endian + "I", w_oft)
    lbody += struct.pack(endian + "I", b_oft)
    # EXTENSION: activation in the spare reserve word (upstream writes 0).
    act = int(l.get("fused_activation_function", 0) or 0)
    lbody += struct.pack(endian + "I", act)
    assert len(lbody) % 8 == 0

    lbody += struct.pack(endian + "%df" % ws.size, *ws)
    if ws_size != ws.size * 4:
        lbody += bytes(ws_size - ws.size * 4)
    assert len(lbody) % 8 == 0

    lbody += w.astype(np.int8).tobytes()
    if w_size != w.size:
        lbody += bytes(w_size - w.size)
    assert len(lbody) % 8 == 0

    # bias is int32: round to nearest, matching TFLite's int32 accumulation.
    b = np.round(b).astype(np.int32)
    lbody += struct.pack(endian + "%di" % b.size, *b)
    if b_size != b.size * 4:
        lbody += bytes(b_size - b.size * 4)
    assert len(lbody) % 8 == 0
    return lbody


def _pack_body(l, endian):
    if l["name"] == "FULLY_CONNECTED":
        return pack_fc(l, endian)
    if l["name"] == "RESHAPE":
        return b""
    raise NotImplementedError("tmdl_pack only implements FULLY_CONNECTED/RESHAPE, got %s" % l["name"])


def pack_tmdl(layers, mdl_name, out_deq, in_dims, out_dims, endian="<", write_c_header=True):
    """Port of upstream pack_tmdl for INT8. Returns (model_bytes, info dict)."""
    buf_size, keep_size = cal_buf_size(layers, out_deq)
    in_dims = shape2dims(in_dims)
    out_dims = shape2dims(out_dims)
    layer_cnt = len(layers)

    head = b"MAIX"
    head += struct.pack(endian + "B", TM_MDL_INT8)
    head += struct.pack(endian + "B", out_deq)
    head += struct.pack(endian + "H", 1)  # input_cnt
    head += struct.pack(endian + "H", 1)  # output_cnt
    head += struct.pack(endian + "H", layer_cnt)
    head += struct.pack(endian + "I", buf_size + keep_size)
    head += struct.pack(endian + "I", 0)  # sub_size
    head += struct.pack(endian + "4H", *in_dims)
    head += struct.pack(endian + "4H", *out_dims)
    head += bytes(28)
    assert len(head) == MDLBINHEAD_SIZE

    out = bytearray(head)
    out_oft = 0
    out_flag = 0
    out_size = int(np.prod(in_dims[1:])) * 1
    layer_sizes = []
    keep_flag = 0
    out_oft_virt = 0

    for index, l in enumerate(layers):
        assert l["name"] in LAYERNAME2TYPE
        tmp = l["in_shape"][1:]
        ld_in = [len(tmp)] + [1] * (3 - len(tmp))
        ld_in.extend(tmp)
        tmp = l["out_shape"][1:]
        ld_out = [len(tmp)] + [1] * (3 - len(tmp))
        ld_out.extend(tmp)

        if l["is_output"]:
            assert out_flag == 0, "only 1 output supported"
            out_flag = 1
        if l["is_keep"]:
            assert keep_flag == 0
            keep_flag = 1

        in_size = out_size
        if l["is_output"] and out_deq:
            out_size = align8(int(np.prod(ld_out[1:]))) + align8(int(np.prod(ld_out[1:])) * 4)
        elif l["name"] == "SOFTMAX":
            out_size = align8(int(np.prod(ld_out[1:])) * 4)
        else:
            out_size = align8(int(np.prod(ld_out[1:])))

        in_oft = out_oft
        if l["name"] == "RESHAPE":
            out_oft = in_oft
        else:
            if out_oft != buf_size:
                if l["is_keep"] == 0:
                    out_oft = 0 if out_oft != 0 else buf_size - out_size
                else:
                    out_oft_virt = 0 if out_oft != 0 else buf_size - out_size
                    out_oft = buf_size
            else:
                out_oft = 0 if out_oft_virt != 0 else buf_size - out_size

        in_s = float(l["i_scale"])
        in_zp = int(l["i_zeropoint"])
        out_s = float(l["o_scale"])
        out_zp = int(l["o_zeropoint"])

        lh = bytearray(0)
        lh += struct.pack(endian + "H", LAYERNAME2TYPE[l["name"]])
        lh += struct.pack(endian + "H", l["is_output"])
        lh += struct.pack(endian + "I", 0)  # layer_size filled later
        lh += struct.pack(endian + "I", in_oft)
        lh += struct.pack(endian + "I", out_oft)
        lh += struct.pack(endian + "4H", *ld_in)
        lh += struct.pack(endian + "4H", *ld_out)
        lh += struct.pack(endian + "f", in_s)
        lh += struct.pack(endian + "i", in_zp)
        lh += struct.pack(endian + "f", out_s)
        lh += struct.pack(endian + "i", out_zp)
        assert len(lh) == LAYERHEAD_SIZE

        lbody = _pack_body(l, endian)
        layer_size = len(lh) + len(lbody)
        lh[4:8] = struct.pack(endian + "I", layer_size)
        layer_sizes.append(layer_size)

        out += lh
        out += lbody

    model_bytes = bytes(out)
    info = {
        "buf_size": buf_size + keep_size,
        "mdl_buf_len": buf_size,
        "lbuf_len": MDLBINHEAD_SIZE + max(layer_sizes),
        "layer_sizes": layer_sizes,
        "model_size": len(model_bytes),
        "layer_cnt": layer_cnt,
    }

    if mdl_name is not None:
        with open(mdl_name, "wb") as f:
            f.write(model_bytes)
        if write_c_header:
            hmdl = ".".join(mdl_name.split(".")[:-1]) + ".h"
            lines = ["#ifndef __MODEL_FILE__H\n", "#define __MODEL_FILE__H\n\n",
                     "#include <stdint.h>\n",
                     "#ifndef PROGMEM\n#define PROGMEM\n#endif\n"
                     "#define MDL_BUF_LEN (%d)\n" % buf_size,
                     "#define LBUF_LEN (%d)\n" % (MDLBINHEAD_SIZE + max(layer_sizes)),
                     "const uint8_t mdl_data[%d] PROGMEM={\\\n\t" % len(model_bytes)]
            for i, byte in enumerate(model_bytes):
                lines.append("0x%02x, " % byte)
                if i % 16 == 15:
                    lines.append("\n\t")
            lines.append("};\n\n#endif\n")
            with open(hmdl, "w", encoding="utf-8") as f:
                f.writelines(lines)

    return model_bytes, info
