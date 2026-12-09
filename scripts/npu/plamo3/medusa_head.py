"""The LM head with Medusa draft heads in one NPU graph (`plamo3_npu.py run --medusa`).

hidden [1, R, H] -> the final RMSNorm -> hn; draft head k: y_k = hn + silu(hn W_k + b_k), W_k int4 per column (the
three heads' W side by side, one MatMul); the LM head on [hn; y_1 (R rows); ..; y_K (R rows)] -> logits
[1, R (K + 1), V]. Rows 0 .. R - 1 are the pass's own logits, row R (k + 1) + r the guess of draft head k after row r.
The LM head's time is its weights' (16 rows cost what 4 do): a 4-row head with 3 draft heads runs 3.92 ms against
3.73 ms.

  medusa_head.py DIR HEADS.npz [--rows 4]    # DIR/head.onnx (an int4 head of plamo3_npu.py export) ->
                                              # DIR/head_med_kK_rR.blob; HEADS.npz from medusa_train.py train
"""

import argparse
import os
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto
from onnx import helper as oh
from onnx import numpy_helper as nh

HERE = os.path.dirname(os.path.abspath(__file__))


def int4_initializer(name, W):
    """W [K, N] float -> (an INT4 initializer of per-column symmetric codes, its fp32 scales [N]), packed two a byte in
    ONNX's order (the first in the low nibble)."""
    s = np.abs(W).max(0) / 7.0
    s[s == 0] = 1
    q = np.clip(np.round(W / s), -8, 7).astype(np.int16)
    flat = (q & 0xF).astype(np.uint8).ravel()
    t = TensorProto()
    t.name, t.data_type = name, TensorProto.INT4
    t.dims.extend(W.shape)
    t.raw_data = (flat[0::2] | (flat[1::2] << 4)).tobytes()
    return t, s.astype(np.float32)


def build(head_onnx, out_onnx, W, b, R):
    """head.onnx (RMSNorm, then MatMul by the dequantized LM head into `logits`) with the draft heads W [K, H, H]
    (torch Linear layout: y = h + silu(h W_k^T + b_k)) and b [K, H], for R rows a run."""
    K, H, _ = W.shape
    proto = onnx.load(head_onnx, load_external_data=False)  # the LM head's weights stay in head.onnx.data
    g = proto.graph
    nodes = list(g.node)
    mm = nodes[-1]
    if mm.op_type != "MatMul" or mm.output[0] != "logits":
        raise ValueError("%s does not end in the LM head's MatMul" % head_onnx)
    hn, lm = mm.input
    q4, s = int4_initializer("med_q4", np.concatenate([W[k].T for k in range(K)], 1))  # [H, K H]
    g.initializer.extend([
        q4,
        nh.from_array(s, "med_s"),
        nh.from_array(b.reshape(-1).astype(np.float32), "med_b"),
        nh.from_array(np.array([1, R, K, H], np.int64), "med_shape4"),
        nh.from_array(np.array([1, R * K, H], np.int64), "med_shape3"),
    ])
    del g.node[:]
    g.node.extend(nodes[:-1] + [
        oh.make_node("DequantizeLinear", ["med_q4", "med_s"], ["med_w"], axis=1),
        oh.make_node("MatMul", [hn, "med_w"], ["med_mm"]),
        oh.make_node("Add", ["med_mm", "med_b"], ["med_x"]),
        oh.make_node("Sigmoid", ["med_x"], ["med_sig"]),
        oh.make_node("Mul", ["med_x", "med_sig"], ["med_silu"]),  # [1, R, K H]
        oh.make_node("Reshape", ["med_silu", "med_shape4"], ["med_rk"]),  # [1, R, K, H]
        oh.make_node("Transpose", ["med_rk"], ["med_kr"], perm=[0, 2, 1, 3]),  # [1, K, R, H]
        oh.make_node("Reshape", ["med_kr", "med_shape3"], ["med_flat"]),  # [1, K R, H]
        oh.make_node("Concat", [hn] * K, ["med_hn"], axis=1),
        oh.make_node("Add", ["med_flat", "med_hn"], ["med_y"]),
        oh.make_node("Concat", [hn, "med_y"], ["med_rows"], axis=1),  # [1, (K + 1) R, H]
        oh.make_node("MatMul", ["med_rows", lm], ["logits"]),
    ])
    for vi, rows in ((g.input[0], R), (g.output[0], R * (K + 1))):  # [1, rows, n]: a leading 1 as the batch
        dims = vi.type.tensor_type.shape.dim
        n = dims[-1].dim_value
        del dims[:]
        for v in (1, rows, n):
            dims.add().dim_value = v
    del g.value_info[:]
    onnx.save(proto, out_onnx)


def compile_onnx(path):
    sys.path.insert(0, os.path.join(HERE, ".."))
    import ov_ir
    import zenpu

    xml, weights, io = ov_ir.to_ir(onnx.load(path))
    graph = zenpu.Device().compile(xml, weights, ov_ir.build_flags(io))
    with open(path[:-5] + ".blob", "wb") as f:
        f.write(graph.native())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("heads")
    ap.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()
    w = np.load(a.heads)
    W, b = w["W"], w["b"]
    out = os.path.join(a.dir, "head_med_k%d_r%d.onnx" % (len(W), a.rows))
    build(os.path.join(a.dir, "head.onnx"), out, W, b, a.rows)
    t = time.time()
    compile_onnx(out)
    print("%s compiled in %.1f s" % (out[:-5] + ".blob", time.time() - t))


if __name__ == "__main__":
    main()
