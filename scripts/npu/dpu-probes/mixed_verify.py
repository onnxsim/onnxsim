"""Device check of blob_sched.linear(..., pre=...): RMSNorm on the SHAVE units and an fp16 x int8 linear layer on the DPU in
one program of ours, against numpy and the compiler's blob of the same graph (error and interleaved timing).

The template is the compiler's blob of RMSNorm (a constant gain, so the compiler keeps it one SHAVE kernel) followed by
one chunk of the layer ([4, 2560] x [2560, 160]). The compiler folds `Cast(int8) * scale` to fp16 weights and quantizes
them again itself, so its blob is compared by error, not bit for bit.

Usage: NPU_COMPILER_SRC=... python mixed_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile
import time

import blob_sched as B
import chain_decode as C
import linear_block as LB
import numpy as np
import shave_task as ST
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

K, GAIN, EPS = 2560, 1.5, 1e-6
CASES = [(4, 2560, 2), (16, 2560, 4), (4, 20480, 1), (16, 20480, 8)]  # tokens, outputs, tokens a SHAVE invocation


def compile_graph(work, S, N_, Wq, ws):
    """x -> RMSNorm (gain GAIN) -> MatMul with Cast(Wq) * ws, fp16 in and out."""
    vi = lambda n, s: h.make_tensor_value_info(n, T.FLOAT16, s)  # noqa: E731
    nodes = [h.make_node("Mul", ["x", "x"], ["sq"]), h.make_node("ReduceMean", ["sq"], ["m"], axes=[-1]),
             h.make_node("Add", ["m", "eps"], ["me"]), h.make_node("Sqrt", ["me"], ["r"]), h.make_node("Div", ["x", "r"], ["n"]),
             h.make_node("Mul", ["n", "g"], ["xn"]), h.make_node("Cast", ["Wq"], ["Wf"], to=T.FLOAT16),
             h.make_node("Mul", ["Wf", "ws"], ["W"]), h.make_node("MatMul", ["xn", "W"], ["y"])]
    graph = h.make_graph(nodes, "g", [vi("x", [1, S, K])], [vi("y", [1, S, N_])],
                         [nh.from_array(np.asarray([EPS], np.float16), "eps"), nh.from_array(np.full(K, GAIN, np.float16), "g"),
                          nh.from_array(Wq, "Wq"), nh.from_array(ws.reshape(1, N_), "ws")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, "rmslin_%d_%d.onnx" % (S, N_))
    save(model, path)
    return zenpu.compile_tool(path, path[:-5] + ".blob", "FP16", "FP16")


def timed(blobs, x, rounds=200):
    """Median ms of each blob, run alternately."""
    graphs = [zenpu.default_device().graph(b) for b in blobs]
    for g in graphs:
        name = next(iter(g.inputs))
        np.copyto(g.inputs[name], x.reshape(g.inputs[name].shape))
        g.run()
    times = [[] for _ in graphs]
    for _ in range(rounds):
        for g, ts in zip(graphs, times):
            t = time.perf_counter()
            g.run()
            ts.append(time.perf_counter() - t)
    for g in graphs:
        g.close()
    return [1e3 * np.median(ts) for ts in times]


def main():
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="mixed_")
    rng = np.random.default_rng(3)
    tq = rng.integers(-127, 128, (K, 160)).astype(np.int8)
    template = compile_graph(work, 4, 160, tq, (rng.uniform(0.5, 1.5, 160) * 0.01).astype(np.float16))
    kernel = ST.TokenKernel(template, layouts, alone=False)
    for S, N_, tile in CASES:
        Wq = rng.integers(-127, 128, (K, N_)).astype(np.int8)
        ws = (rng.uniform(0.5, 1.5, N_) * 0.01).astype(np.float16)
        q = {"weights": Wq.T.reshape(N_, K, 1, 1).copy(), "w_scale": ws.astype(np.float32), "bias": None}
        ours = B.linear(template, S, layouts, q, pre=dict(kernel=kernel, tile=tile, constants=[np.full(K, GAIN, np.float16)]))
        theirs = open(compile_graph(work, S, N_, Wq, ws), "rb").read()
        x = (rng.standard_normal((1, S, K)) * 2).astype(np.float16)
        xf = x.astype(np.float32).reshape(S, K)
        ref = (xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS) * GAIN) @ (Wq.astype(np.float32) * ws.astype(np.float32))
        try:
            a = zenpu.infer_tool(ours, x, timeout=20)[0].astype(np.float32).reshape(S, N_)
        except zenpu.ZeError as e:
            sys.exit("%d x %d: DEVICE ERROR in our blob: %s" % (S, N_, e))
        b = zenpu.infer_tool(theirs, x)[0].astype(np.float32).reshape(S, N_)
        rel = lambda y: np.abs(y - ref).max() / np.abs(ref).max()  # noqa: E731
        print("%2d tokens, %5d outputs (%d DPU tasks, %d SHAVE invocations): relative error ours %.5f, compiler's %.5f | "
              "%.3f ms, compiler's %.3f ms" % (S, N_, N_ // LB.chunk(K, N_), S // tile, rel(a), rel(b), *timed([ours, theirs], x)),
              flush=True)


if __name__ == "__main__":
    main()
