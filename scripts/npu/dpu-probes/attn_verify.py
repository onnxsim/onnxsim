"""Device check of attention's core as one program of ours (layer_program.TableTask): for each of PLaMo 3's 4 KV heads
q x k^T (6 query heads x S tokens a KV head, over C cached positions, the 1 / sqrt(hd) scale and a mask as the weight
table's scale and bias), Softmax (SHAVE), then p x v (v held transposed, [hd, C]); against numpy and the compiler's
blob of the same graph (error and interleaved timing).

Our program's input is one fp16 tensor [nkv, R hd + 2 C hd]: per KV head its queries [R, hd] (R = 6 S), keys [C, hd]
and values transposed [hd, C]; its output [nkv, R, hd].

Usage: NPU_COMPILER_SRC=... python attn_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile
import time

import chain_decode as C
import layer_program as LP
import mixed_verify as MV
import numpy as np
import shave_task as ST
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

NKV, G, HD = 4, 6, 128  # PLaMo 3: 24 query heads in 4 groups, head size 128
vi = lambda n, s: h.make_tensor_value_info(n, TP.FLOAT16, s)  # noqa: E731


def compile_model(work, name, nodes, ins, outs, inits=()):
    m = h.make_model(h.make_graph(nodes, name, ins, outs, list(inits)), opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 9
    p = os.path.join(work, name + ".onnx")
    save(m, p)
    return zenpu.compile_tool(p, p[:-5] + ".blob", "FP16", "FP16")


def product_template(work, R, K, N_):
    """The compiler's blob of a [NKV, R, K] x Transpose(b [NKV, N, K])."""
    nodes = [h.make_node("Transpose", ["b"], ["bt"], perm=[0, 2, 1]), h.make_node("MatMul", ["a", "bt"], ["y"])]
    blob = compile_model(work, "prod_%d_%d_%d" % (R, K, N_), nodes, [vi("a", [NKV, R, K]), vi("b", [NKV, N_, K])], [vi("y", [NKV, R, N_])])
    return LP.TableTask(blob, layouts)


def attention_graph(work, R, Cn):
    """The compiler's attention core: q [NKV, R, HD], k, v [NKV, C, HD], mask [1, C]."""
    nodes = [h.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]), h.make_node("MatMul", ["q", "kt"], ["s0"]),
             h.make_node("Mul", ["s0", "sc"], ["s1"]), h.make_node("Add", ["s1", "m"], ["s2"]),
             h.make_node("Softmax", ["s2"], ["p"], axis=-1), h.make_node("MatMul", ["p", "v"], ["o"])]
    return compile_model(work, "attn_%d_%d" % (R, Cn), nodes,
                         [vi("q", [NKV, R, HD]), vi("k", [NKV, Cn, HD]), vi("v", [NKV, Cn, HD]), vi("m", [1, Cn])],
                         [vi("o", [NKV, R, HD])], [nh.from_array(np.asarray(1 / np.sqrt(HD), np.float16), "sc")])


def program(skeleton, R, Cn, qk, pv, softmax, bias):
    """Our attention core; `bias` [C] fp32 added to every row's scores (0, or -inf for positions masked out)."""
    e = 2
    Hs = (R * HD + 2 * Cn * HD) * e  # bytes of one KV head's input
    p = LP.Program(skeleton, layouts)
    at = p.buffer("in", NKV * Hs, "input")
    kt = LP.TableTask.table([at + hh * Hs + R * HD * e + c * HD * e for hh in range(NKV) for c in range(Cn)], 1 / np.sqrt(HD),
                            np.tile(bias, NKV))
    vt = LP.TableTask.table([at + hh * Hs + (R + Cn) * HD * e + d * Cn * e for hh in range(NKV) for d in range(HD)])
    p.buffer("tk", len(kt), "constant", kt)
    p.buffer("tv", len(vt), "constant", vt)
    for name, size in (("s", NKV * R * Cn * e), ("pr", NKV * R * Cn * e), ("o", NKV * R * HD * e)):
        p.buffer(name, size)
    for hh in range(NKV):
        p.task(qk, ("in", hh * Hs), ("tk", hh * Cn * 16), ("s", hh * R * Cn * e))
    half = NKV * R // 2
    p.shave([(softmax, u, [(n, u * half * Cn * e, (Cn, half), None) for n in ("s", "pr")], ST.softmax_scalars(Cn, half))
             for u in range(2)])
    for hh in range(NKV):
        p.task(pv, ("pr", hh * R * Cn * e), ("tv", hh * HD * 16), ("o", hh * R * HD * e))
    p.store("o")
    return p.build(NKV, (NKV, Hs // e), (NKV, R * HD))


def timed(runs, rounds=200):
    """Median ms of each (blob, inputs), run alternately."""
    graphs = []
    for blob, xs in runs:
        g = zenpu.default_device().graph(bytes(blob))
        for name, x in zip(g.inputs, xs):
            np.copyto(g.inputs[name], np.asarray(x).reshape(g.inputs[name].shape))
        g.run()
        graphs.append(g)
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
    work = tempfile.mkdtemp(prefix="attn_")
    rng = np.random.default_rng(7)
    skeleton = MV.compile_graph(work, 4, 160, rng.integers(-127, 128, (2560, 160)).astype(np.int8),
                                (rng.uniform(0.5, 1.5, 160) * 0.01).astype(np.float16))
    softmax = ST.Kernel(compile_model(work, "softmax_k", [h.make_node("Softmax", ["x"], ["y"], axis=-1)], [vi("x", [1, 384, 271])],
                                      [vi("y", [1, 384, 271])]), layouts)
    for S, Cn in ((1, 128), (4, 128), (16, 256)):
        R = G * S
        qk, pv = product_template(work, R, HD, Cn), product_template(work, R, Cn, HD)
        for masked, value in ((0, 0), (Cn // 4, -np.inf), (Cn // 4, -30000.0)):
            bias = np.zeros(Cn, np.float32)
            bias[Cn - masked:] = value  # the last `masked` positions masked out (unused cache slots)
            q = rng.standard_normal((NKV, R, HD)).astype(np.float16)
            k = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
            v = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
            s = q.astype(np.float32) @ k.astype(np.float32).transpose(0, 2, 1) / np.sqrt(HD) + bias
            pr = np.exp(s - s.max(-1, keepdims=True))
            ref = (pr / pr.sum(-1, keepdims=True)) @ v.astype(np.float32)
            x = np.concatenate([q.reshape(NKV, -1), k.reshape(NKV, -1), v.transpose(0, 2, 1).reshape(NKV, -1)], 1)
            ours = program(skeleton, R, Cn, qk, pv, softmax, bias)
            theirs = open(attention_graph(work, R, Cn), "rb").read()
            m = np.maximum(bias, -65504).astype(np.float16).reshape(1, Cn)
            try:
                y = zenpu.infer_tool(ours, x, timeout=20)[0].astype(np.float32).reshape(NKV, R, HD)
            except zenpu.ZeError as err:
                sys.exit("S %d C %d: DEVICE ERROR in our blob: %s" % (S, Cn, err))
            z = zenpu.infer_tool(theirs, q, k, v, m)[0].astype(np.float32).reshape(NKV, R, HD)
            err = lambda a: np.abs(a - ref).max()  # noqa: E731
            t = timed([(ours, [x]), (theirs, [q, k, v, m])])
            print("S %2d C %3d masked %3d by %g: max error ours %.4f, compiler's %.4f | %.3f ms, compiler's %.3f ms" % (
                S, Cn, masked, value, err(y), err(z), *t), flush=True)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
