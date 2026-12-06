"""One decode-step matmul [1, K] x [K, N] (PLaMo 3's gate/up projection) with int8 or int4 weights, written as ONNX
DequantizeLinear and compiled by the NPU driver's compiler (../zenpu.py): blob size, median launch time and error against
the dequantized weights.

Usage: python w4_probe.py   (writes its graphs under $W4_PROBE_DIR, default ./w4_probe)
"""
import os
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

K, N = 2560, 20480


def build(kind, B, work):
    """(path, dequantized weights) of the graph with `kind` weights: int8 per column, int4 per column, int4 in groups."""
    inits, nodes = [], []
    if kind == "int8":
        s = np.abs(B).max(0) / 127
        q = np.clip(np.round(B / s), -127, 127).astype(np.int8)
        inits += [nh.from_array(q, "q"), nh.from_array(s.astype(np.float32), "s")]
        nodes.append(h.make_node("DequantizeLinear", ["q", "s"], ["w"], axis=1))
        deq = q * s
    else:
        G = K if kind == "int4col" else 128
        Bg = B.reshape(K // G, G, N)
        s = np.abs(Bg).max(1) / 7
        q = np.clip(np.round(Bg / s[:, None]), -8, 7).reshape(K, N)
        deq = (q.reshape(K // G, G, N) * s[:, None]).reshape(K, N)
        inits += [h.make_tensor("q", T.INT4, [K, N], q.astype(np.int8).flatten().tolist()),
                  nh.from_array(s.astype(np.float32), "s")]
        nodes.append(h.make_node("DequantizeLinear", ["q", "s"], ["w"], axis=0, block_size=G))
    nodes.append(h.make_node("MatMul", ["x", "w"], ["y"]))
    g = h.make_graph(nodes, kind, [h.make_tensor_value_info("x", T.FLOAT, [1, K])],
                     [h.make_tensor_value_info("y", T.FLOAT, [1, N])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 21)])
    m.ir_version = 10
    path = os.path.join(work, kind + ".onnx")
    onnx.save(m, path)
    return path, deq


def main():
    work = os.environ.get("W4_PROBE_DIR", "w4_probe")
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(0)
    B = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
    x = rng.standard_normal((1, K)).astype(np.float32)
    core = zenpu.Core()
    for kind in ("int8", "int4col", "int4g128"):
        path, deq = build(kind, B, work)
        compiled = core.compile_model(path, "NPU", {"NPU_TURBO": "YES"})
        blob = len(compiled.export_model().getvalue())
        r = compiled.create_infer_request()
        for _ in range(5):
            r.infer({"x": x})
        ts = []
        for _ in range(50):
            t = time.perf_counter()
            y = np.array(r.infer({"x": x})["y"])
            ts.append(time.perf_counter() - t)
        ref = x @ deq
        print("%-9s blob %6.1f MB  median %.3f ms  error against the dequantized weights %.4f" % (
            kind, blob / 2**20, 1e3 * np.median(ts), np.abs(y - ref).max() / np.abs(ref).max()), flush=True)


if __name__ == "__main__":
    main()
