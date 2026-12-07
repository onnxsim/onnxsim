"""Device check of layer_program.Program: a PLaMo-style MLP block as one program of ours, RMSNorm (SHAVE) -> gate/up
(DPU, its output written on chip as the gates of all tokens, then the ups) -> Swish, then the product (SHAVE, two
stages) -> down (DPU) -> the graph's output (past LB.MAX_K, PLaMo's F = 10240, down in two halves of K and an add); against numpy and the compiler's blob of the same graph (error and
interleaved timing).

Usage: NPU_COMPILER_SRC=... python mlp_verify.py [F ...]   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile

import chain_decode as C
import layer_program as LP
import linear_block as LB
import mixed_verify as MV
import numpy as np
import shave_task as ST
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

K, EPS = 2560, 1e-6
vi = lambda n, s: h.make_tensor_value_info(n, TP.FLOAT16, s)  # noqa: E731


def compile_model(work, name, nodes, ins, outs, inits):
    m = h.make_model(h.make_graph(nodes, name, ins, outs, inits), opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 9
    p = os.path.join(work, name + ".onnx")
    save(m, p)
    return zenpu.compile_tool(p, p[:-5] + ".blob", "FP16", "FP16")


def linear_template(work, S, Kin, c, rng):
    """The compiler's blob of [S, Kin] x Cast(int8 [Kin, c]) * scale, fp16."""
    Wq = rng.integers(-127, 128, (Kin, c)).astype(np.int8)
    ws = (rng.uniform(0.5, 1.5, c) * 0.01).astype(np.float16)
    nodes = [h.make_node("Cast", ["Wq"], ["Wf"], to=TP.FLOAT16), h.make_node("Mul", ["Wf", "ws"], ["W"]),
             h.make_node("MatMul", ["x", "W"], ["y"])]
    return compile_model(work, "lin_%d_%d" % (Kin, c), nodes, [vi("x", [1, S, Kin])], [vi("y", [1, S, c])],
                         [nh.from_array(Wq, "Wq"), nh.from_array(ws.reshape(1, c), "ws")])


def linear_template4(work, S, Kin, c, rng):
    """The compiler's blob of [S, Kin] x DequantizeLinear(int4 [Kin, c], per-column scale), fp16 (opset 21): a palette
    task whose weights are 4-bit indices (linear_block.Template.int4)."""
    Wq = rng.integers(-8, 8, (Kin, c)).astype(np.int8).reshape(-1)
    packed = ((Wq[0::2] & 15) | ((Wq[1::2] & 15) << 4)).astype(np.uint8)
    nodes = [h.make_node("DequantizeLinear", ["Wq4", "ws"], ["W32"], axis=1), h.make_node("Cast", ["W32"], ["W"], to=TP.FLOAT16),
             h.make_node("MatMul", ["x", "W"], ["y"])]
    g = h.make_graph(nodes, "lin4_%d_%d" % (Kin, c), [vi("x", [1, S, Kin])], [vi("y", [1, S, c])],
                     [h.make_tensor("Wq4", TP.INT4, [Kin, c], packed.tobytes(), raw=True),
                      nh.from_array((rng.uniform(0.5, 1.5, c) * 0.01).astype(np.float32), "ws")])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 21)])
    m.ir_version = 10
    p = os.path.join(work, "lin4_%d_%d.onnx" % (Kin, c))
    save(m, p)
    return zenpu.compile_tool(p, p[:-5] + ".blob", "FP16", "FP16")


def mlp_graph(work, S, F, g, Wgu, sgu, Wd, sd):
    nodes = [h.make_node("Mul", ["x", "x"], ["sq"]), h.make_node("ReduceMean", ["sq"], ["m"], axes=[-1]),
             h.make_node("Add", ["m", "eps"], ["me"]), h.make_node("Sqrt", ["me"], ["r"]), h.make_node("Div", ["x", "r"], ["n"]),
             h.make_node("Mul", ["n", "g"], ["xn"]),
             h.make_node("Cast", ["Wgu"], ["Wguf"], to=TP.FLOAT16), h.make_node("Mul", ["Wguf", "sgu"], ["Wg"]),
             h.make_node("MatMul", ["xn", "Wg"], ["gu"]),
             h.make_node("Slice", ["gu", "z", "f", "ax"], ["a"]), h.make_node("Slice", ["gu", "f", "f2", "ax"], ["b"]),
             h.make_node("Sigmoid", ["a"], ["s"]), h.make_node("Mul", ["a", "s"], ["sw"]), h.make_node("Mul", ["sw", "b"], ["hh"]),
             h.make_node("Cast", ["Wd"], ["Wdf"], to=TP.FLOAT16), h.make_node("Mul", ["Wdf", "sd"], ["Wdd"]),
             h.make_node("MatMul", ["hh", "Wdd"], ["y"])]
    i64 = lambda n, a: nh.from_array(np.asarray(a, np.int64), n)  # noqa: E731
    inits = [nh.from_array(np.asarray([EPS], np.float16), "eps"), nh.from_array(g, "g"), nh.from_array(Wgu, "Wgu"),
             nh.from_array(sgu.reshape(1, -1), "sgu"), nh.from_array(Wd, "Wd"), nh.from_array(sd.reshape(1, -1), "sd"),
             i64("z", [0]), i64("f", [F]), i64("f2", [2 * F]), i64("ax", [-1])]
    return compile_model(work, "mlp_%d_%d" % (S, F), nodes, [vi("x", [1, S, K])], [vi("y", [1, S, K])], inits)


def swiglu_kernels(work):
    """Swish and the elementwise product, from the compiler's blob of SiLU(a) * b on [4, 10240] (the kernels do not
    depend on the size)."""
    F = 10240
    nodes = [h.make_node("Sigmoid", ["a"], ["s"]), h.make_node("Mul", ["a", "s"], ["sw"]), h.make_node("Mul", ["sw", "b"], ["y"])]
    blob = compile_model(work, "swiglu_k", nodes, [vi("a", [1, 4, F]), vi("b", [1, 4, F])], [vi("y", [1, 4, F])], [])
    ks = [ST.Kernel(blob, layouts, 0, i) for i in range(2)]
    return next(k for k in ks if len(k.tensors) == 2), next(k for k in ks if len(k.tensors) == 3)


def program(skeleton, S, F, g, q_gu, q_d, t_gu, t_d, rms, swish, mul):
    e = 2
    p = LP.Program(skeleton, layouts)
    p.buffer("x", S * K * e, "input")
    p.buffer("g", K * e, "constant", g)
    for name, size in (("xn", S * K * e), ("gu", 2 * S * F * e), ("t", S * F * e), ("hh", S * F * e)):
        p.buffer(name, size)
    half = S // 2 if S > 1 else 1
    tiles = range(0, S, half)
    p.shave([(rms, u % 2, [("x", s0 * K * e, (K, half), None), ("g", 0, (K, 1), None), ("xn", s0 * K * e, (K, half), None)], None)
             for u, s0 in enumerate(tiles)])
    p.linear(t_gu, q_gu, "xn", lambda col: ("gu", (0 if col < F else S * F * e) + (col % F) * e, F * e))
    n = S * F // 2  # SwiGLU in two token halves (or column halves of one token), packed
    cuts = [(u * n * e, (n,)) for u in range(2)]
    p.shave([(swish, u, [("gu", off, dims, None), ("t", off, dims, None)], None) for u, (off, dims) in enumerate(cuts)])
    p.shave([(mul, u, [("t", off, dims, None), ("gu", S * F * e + off, dims, None), ("hh", off, dims, None)], None)
             for u, (off, dims) in enumerate(cuts)])
    p.linear(t_d, q_d, "hh", "output")
    return p.build(S, (S, K), (S, K))


def add_task(work, S):
    """The compiler's fp16 Add of two [S, K] tensors (one DPU task)."""
    nodes = [h.make_node("Add", ["a", "b"], ["y"])]
    blob = compile_model(work, "add_%d" % S, nodes, [vi("a", [1, S, K]), vi("b", [1, S, K])], [vi("y", [1, S, K])], [])
    return LP.AddTask(blob, layouts)


def program_split(skeleton, S, F, g, Wd, sd, q_gu, t_gu, t_dh, rms, swish, mul, add):
    """The MLP with F > LB.MAX_K: the down layer's K cut in two by hand. gate/up writes each of the gates and the ups as
    two packed halves of F / 2 columns; SwiGLU runs in place over the gates; two layers of K = F / 2 write fp16 partial
    sums p0 and p1, which one DPU add sums into y, stored to the graph's output."""
    e, Fh = 2, F // 2
    p = LP.Program(skeleton, layouts)
    p.buffer("x", S * K * e, "input")
    p.buffer("g", K * e, "constant", g)
    for name, size in (("xn", S * K * e), ("gu", 2 * S * F * e), ("p0", S * K * e), ("p1", S * K * e), ("y", S * K * e)):
        p.buffer(name, size)
    half = S // 2 if S > 1 else 1
    p.shave([(rms, u % 2, [("x", s0 * K * e, (K, half), None), ("g", 0, (K, 1), None), ("xn", s0 * K * e, (K, half), None)], None)
             for u, s0 in enumerate(range(0, S, half))])

    def gu_dst(col):
        region, cc = (0 if col < F else S * F * e), col % F
        return "gu", region + (cc // Fh) * S * Fh * e + (cc % Fh) * e, Fh * e
    p.linear(t_gu, q_gu, "xn", gu_dst)
    n = S * F // 2
    cuts = [(u * n * e, (n,)) for u in range(2)]
    p.shave([(swish, u, [("gu", off, dims, None), ("gu", off, dims, None)], None) for u, (off, dims) in enumerate(cuts)])
    p.shave([(mul, u, [("gu", off, dims, None), ("gu", S * F * e + off, dims, None), ("gu", off, dims, None)], None)
             for u, (off, dims) in enumerate(cuts)])
    q = lambda W: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": sd.astype(np.float32), "bias": None}  # noqa: E731
    p.linear(t_dh, q(Wd[:Fh]), ("gu", 0), lambda col: ("p0", col * e, K * e))
    p.linear(t_dh, q(Wd[Fh:]), ("gu", S * Fh * e), lambda col: ("p1", col * e, K * e))
    p.add(add, "p0", "p1", "y")
    p.store("y")
    return p.build(S, (S, K), (S, K))


def main():
    work = tempfile.mkdtemp(prefix="mlp_")
    rng = np.random.default_rng(5)
    skeleton = MV.compile_graph(work, 4, 160, rng.integers(-127, 128, (K, 160)).astype(np.int8),
                                (rng.uniform(0.5, 1.5, 160) * 0.01).astype(np.float16))
    rms = ST.Kernel(skeleton, layouts, 0, 0)
    Fs = [int(a) for a in sys.argv[1:]] or [2048, 4096]
    for F in Fs:
        swish, mul = swiglu_kernels(work)
        split = F > LB.MAX_K
        Kd = F // 2 if split else F  # the down layer's K, a half of it when split
        c_gu, c_d = LB.chunk(K, 2 * F), LB.chunk(Kd, K)
        t_gu, t_d = linear_template(work, 4, K, c_gu, rng), linear_template(work, 4, Kd, c_d, rng)
        for S in (4, 16):
            g = rng.uniform(0.5, 1.5, K).astype(np.float16)
            Wgu = rng.integers(-127, 128, (K, 2 * F)).astype(np.int8)
            sgu = (rng.uniform(0.5, 1.5, 2 * F) / np.sqrt(K) / 64).astype(np.float16)
            Wd = rng.integers(-127, 128, (F, K)).astype(np.int8)
            sd = (rng.uniform(0.5, 1.5, K) / np.sqrt(F) / 64).astype(np.float16)
            q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(),  # noqa: E731
                              "w_scale": s.astype(np.float32), "bias": None}
            if split:
                ours = program_split(skeleton, S, F, g, Wd, sd, q(Wgu, sgu), t_gu, t_d, rms, swish, mul, add_task(work, S))
            else:
                ours = program(skeleton, S, F, g, q(Wgu, sgu), q(Wd, sd), t_gu, t_d, rms, swish, mul)
            theirs = open(mlp_graph(work, S, F, g, Wgu, sgu, Wd, sd), "rb").read()
            x = (rng.standard_normal((1, S, K)) * 2).astype(np.float16)
            xf = x.astype(np.float32).reshape(S, K)
            xn = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS) * g.astype(np.float32)
            gu = xn @ (Wgu.astype(np.float32) * sgu.astype(np.float32))
            a, b = gu[:, :F], gu[:, F:]
            ref = (a / (1 + np.exp(-a)) * b) @ (Wd.astype(np.float32) * sd.astype(np.float32))
            try:
                y = zenpu.infer_tool(ours, x, timeout=20)[0].astype(np.float32).reshape(S, K)
            except zenpu.ZeError as err:
                sys.exit("S %d F %d: DEVICE ERROR in our blob: %s" % (S, F, err))
            z = zenpu.infer_tool(theirs, x)[0].astype(np.float32).reshape(S, K)
            rel = lambda v: np.abs(v - ref).max() / np.abs(ref).max()  # noqa: E731
            print("S %2d F %d (%d + %d DPU tasks%s): relative error ours %.5f, compiler's %.5f | %.3f ms, compiler's %.3f ms" % (
                S, F, 2 * F // c_gu, (2 if split else 1) * K // c_d, " + add" if split else "", rel(y), rel(z), *MV.timed([ours, theirs], x)), flush=True)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
