"""Device check of shave_task.ShaveProgram: SHAVE programs we lay out ourselves from kernels of the compiler's blobs, for
PLaMo 3's SwiGLU (two kernels in two stages), RoPE and Softmax, on packed tensors; against numpy and the compiler's blob of the same graph.

Usage: NPU_COMPILER_SRC=... python shave_multi_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile
import time

import chain_decode as C
import numpy as np
import shave_task as ST
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
work = tempfile.mkdtemp(prefix="shave_multi_")
rng = np.random.default_rng(0)
vi = lambda n, s: h.make_tensor_value_info(n, TP.FLOAT16, s)  # noqa: E731
i64 = lambda n, a: nh.from_array(np.asarray(a, np.int64), n)  # noqa: E731
f16 = lambda n, a: nh.from_array(np.asarray(a, np.float16), n)  # noqa: E731


def compile_graph(name, nodes, ins, outs, inits=()):
    p = os.path.join(work, name + ".onnx")
    m = h.make_model(h.make_graph(nodes, name, ins, outs, list(inits)), opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 9
    save(m, p)
    return zenpu.compile_tool(p, p[:-5] + ".blob", "FP16", "FP16")


def rms_template():
    H = 2560
    nodes = [h.make_node("Mul", ["x", "x"], ["sq"]), h.make_node("ReduceMean", ["sq"], ["m"], axes=[-1]),
             h.make_node("Add", ["m", "eps"], ["me"]), h.make_node("Sqrt", ["me"], ["r"]), h.make_node("Div", ["x", "r"], ["n"]),
             h.make_node("Mul", ["n", "g"], ["y"])]
    return compile_graph("rms_template", nodes, [vi("x", [1, 4, H])], [vi("y", [1, 4, H])],
                         [f16("eps", [1e-6]), f16("g", np.full(H, 1.5))])


def swiglu_graph(S, F, packed=False):
    """silu(gate) * up; the input is [S, 2F] (gate | up per token) or, packed, [2S, F] (all gates, then all ups)."""
    ax, lo, hi, shape = (1, S, 2 * S, [1, 2 * S, F]) if packed else (-1, F, 2 * F, [1, S, 2 * F])
    nodes = [h.make_node("Slice", ["gu", "z", "f", "ax"], ["a"]), h.make_node("Slice", ["gu", "f", "f2", "ax"], ["b"]),
             h.make_node("Sigmoid", ["a"], ["s"]), h.make_node("Mul", ["a", "s"], ["sw"]), h.make_node("Mul", ["sw", "b"], ["y"])]
    return compile_graph("swiglu_%d_%d%s" % (S, F, "_p" if packed else ""), nodes, [vi("gu", shape)], [vi("y", [1, S, F])],
                         [i64("z", [0]), i64("f", [lo]), i64("f2", [hi]), i64("ax", [ax])])


def rope_graph(name, S, Hn, D, cos, sin, token_major):
    """RoPE (rotate half) on [1, Hn, S, D]; with token_major the graph's input and output are [1, S, Hn * D]."""
    half = D // 2
    nodes, ins, outs = [], [vi("x", [1, Hn, S, D])], [vi("y", [1, Hn, S, D])]
    src, dst = "x", "y"
    if token_major:
        ins, outs, src, dst = [vi("xt", [1, S, Hn * D])], [vi("yt", [1, S, Hn * D])], "xh", "yh"
        nodes += [h.make_node("Reshape", ["xt", "s4"], ["xr"]), h.make_node("Transpose", ["xr"], ["xh"], perm=[0, 2, 1, 3])]
    nodes += [h.make_node("Slice", [src, "z", "hf", "ax"], ["x1"]), h.make_node("Slice", [src, "hf", "d", "ax"], ["x2"]),
              h.make_node("Neg", ["x2"], ["nx2"]), h.make_node("Concat", ["nx2", "x1"], ["rot"], axis=-1),
              h.make_node("Mul", [src, "cos"], ["p"]), h.make_node("Mul", ["rot", "sin"], ["q"]), h.make_node("Add", ["p", "q"], [dst])]
    if token_major:
        nodes += [h.make_node("Transpose", ["yh"], ["yr"], perm=[0, 2, 1, 3]), h.make_node("Reshape", ["yr", "s3"], ["yt"])]
    inits = [i64("z", [0]), i64("hf", [half]), i64("d", [D]), i64("ax", [-1]), i64("s4", [1, S, Hn, D]),
             i64("s3", [1, S, Hn * D]), f16("cos", cos.reshape(1, 1, S, D)), f16("sin", sin.reshape(1, 1, S, D))]
    return compile_graph(name, nodes, ins, outs, inits)


def softmax_graph(R, L):
    return compile_graph("softmax_%d_%d" % (R, L), [h.make_node("Softmax", ["x"], ["y"], axis=-1)], [vi("x", [1, R, L])],
                         [vi("y", [1, R, L])])


def bench(blob, x):
    gr = zenpu.default_device().graph(blob)
    np.copyto(gr.inputs[next(iter(gr.inputs))], x.reshape(gr.inputs[next(iter(gr.inputs))].shape))
    gr.run()
    ts = []
    for _ in range(50):
        t = time.perf_counter()
        gr.run()
        ts.append(time.perf_counter() - t)
    gr.close()
    return np.median(ts) * 1e3


def check(name, ours, theirs, x, ref):
    try:
        a = zenpu.infer_tool(ours, x, timeout=20)[0].astype(np.float32).reshape(-1)
    except zenpu.ZeError as e:
        print(name, "DEVICE ERROR", e, flush=True)
        sys.exit(1)
    b = zenpu.infer_tool(theirs, x)[0].astype(np.float32).reshape(-1)
    ref = ref.reshape(-1)
    scale = np.abs(ref).max()
    print("%-28s ours max err %.5f, compiler's %.5f (of max %.2f), equal %s | %.3f ms vs %.3f ms" % (
        name, np.abs(a - ref).max(), np.abs(b - ref).max(), scale, np.array_equal(a, b), bench(ours, x), bench(theirs, x)),
        flush=True)


base = ST.TokenKernel(rms_template(), layouts)

# SwiGLU: silu(gate) * up -> [S, F]. The kernels take packed tensors only (strides other than the packed ones give wrong
# results beyond the first token), so the input is [2S, F]: the gates of all tokens, then the ups (the gate/up
# projection can write its two halves so). Stage 0 Swish of the gates, stage 1 the product with the ups; each unit takes
# token tiles, or column tiles of a single token.
sw_blob = swiglu_graph(4, 10240)
kernels = [ST.Kernel(sw_blob, layouts, 0, i) for i in range(2)]
swish = next(k for k in kernels if len(k.tensors) == 2)
mul = next(k for k in kernels if len(k.tensors) == 3)
print("swish tensors", swish.dims, "| mul tensors", mul.dims)
for S, F, cuts in [(1, 10240, 2), (4, 10240, 2), (4, 10240, 4), (16, 10240, 8), (16, 10240, 2)]:
    p = ST.ShaveProgram(base, layouts)
    p.buffer("gu", S * 2 * F * 2, "input")
    p.buffer("t", S * F * 2)
    p.buffer("y", S * F * 2, "output")
    if S == 1:  # columns
        tiles = [(c * F // cuts * 2, (F // cuts, 1)) for c in range(cuts)]
    else:  # tokens
        tiles = [(c * S // cuts * F * 2, (F * S // cuts,)) for c in range(cuts)]
    for c, (off, dims) in enumerate(tiles):
        u = c % 2
        p.call(swish, u, 0, [("gu", off, dims, None), ("t", off, dims, None)])
        p.call(mul, u, 1, [("t", off, dims, None), ("gu", S * F * 2 + off, dims, None), ("y", off, dims, None)])
    ours = p.build((2 * S, F), (S, F))
    x = (rng.standard_normal((1, 2 * S, F)) * 2).astype(np.float16)
    xf = x.astype(np.float32)
    a, b = xf[:, :S], xf[:, S:]
    check("swiglu S %d F %d, %d tiles" % (S, F, cuts), ours, open(swiglu_graph(S, F, True), "rb").read(), x,
          a / (1 + np.exp(-a)) * b)

# RoPE on head-major [Hn, S, 128] (packed; the kernel's x is (D, tokens, heads)), cos and sin (D, tokens) constants;
# each unit takes half of the heads.
D = 128
for S, Hn in [(1, 16), (4, 16), (16, 16), (4, 4)]:
    pos = np.arange(S)[:, None] + 7
    inv = 1.0 / (10000 ** (np.arange(0, D, 2) / D))
    ang = np.concatenate([pos * inv, pos * inv], -1)
    cos, sin = np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)
    theirs = rope_graph("rope_t_%d_%d" % (S, Hn), S, Hn, D, cos, sin, False)
    rope = ST.Kernel(theirs, layouts)
    p = ST.ShaveProgram(base, layouts)
    p.buffer("x", S * Hn * D * 2, "input")
    p.buffer("y", S * Hn * D * 2, "output")
    p.buffer("cos", S * D * 2, "constant", cos)
    p.buffer("sin", S * D * 2, "constant", sin)
    half = Hn // 2
    for u in range(2):
        off = u * half * S * D * 2
        p.call(rope, u, 0, [("x", off, (D, S, half), None), ("cos", 0, (D, S, 1), None),
                            ("sin", 0, (D, S, 1), None), ("y", off, (D, S, half), None)])
    ours = p.build((Hn * S, D), (Hn * S, D))
    x = (rng.standard_normal((1, Hn, S, D)) * 2).astype(np.float16)
    xf = x.astype(np.float32)[0]
    rot = np.concatenate([-xf[..., D // 2:], xf[..., :D // 2]], -1)
    ref = xf * cos.astype(np.float32) + rot * sin.astype(np.float32)
    check("rope S %d heads %d" % (S, Hn), ours, open(theirs, "rb").read(), x, ref)

# Softmax over the last axis of [R, L] (attention rows: heads x tokens, over the cache length); units take halves of R
sm = ST.Kernel(softmax_graph(384, 271), layouts)
print("softmax tensors", sm.dims)
for R, L in [(16, 271), (64, 512), (384, 271), (32, 2048)]:
    p = ST.ShaveProgram(base, layouts)
    p.buffer("x", R * L * 2, "input")
    p.buffer("y", R * L * 2, "output")
    half = R // 2
    for u in range(2):
        p.call(sm, u, 0, [("x", u * half * L * 2, (L, half), None), ("y", u * half * L * 2, (L, half), None)],
               ST.softmax_scalars(L, half))
    ours = p.build((R, L), (R, L))
    x = (rng.standard_normal((1, R, L)) * 3).astype(np.float16)
    xf = x.astype(np.float32)
    e = np.exp(xf - xf.max(-1, keepdims=True))
    check("softmax %d x %d" % (R, L), ours, open(softmax_graph(R, L), "rb").read(), x, e / e.sum(-1, keepdims=True))
