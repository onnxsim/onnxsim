"""Device check: the attention half of a PLaMo 3 decoder layer as one program of ours (layer_program.Program), against
numpy and the compiler's blob of the same graph (error and interleaved timing).

    x -> RMSNorm -> qkv (2560 -> 24 q heads, 4 k, 4 v heads of 128) -> q / k RMSNorm (per head) -> RoPE
      -> attention over the step's S tokens and C cached positions (4 KV heads, 6 query heads each) -> o (3072 -> 2560)
      -> RMSNorm -> + x

The program's input is one tensor holding x, cos and sin [S, 128] of the step's positions, the caches k and v [4, C, 128]
(k after RoPE), the mask [6 S, S + C] (when S > 1) and the weight table of q x k^T; its output h1 [S, 2560], then the step's
k (after RoPE) and v [4, S, 128], for the caches. Inside:

- qkv writes each head's 128 columns head-major ([24, S, 128] q, [4, S, 128] k and v): the layout the per-head norm and
  RoPE kernels read, and q's rows of a KV head (its 6 heads x S tokens) are packed, the input of q x k^T.
- Keys need not be in order: the table of q x k^T points at the step's k rows where RoPE wrote them, then at the cache's.
  A bias of -inf per position masks unused cache slots; when S > 1 an add of the mask (causality among the step's
  tokens) follows q x k^T (one DPU add a KV head).
- p x v reads v transposed: one product a KV head of the identity [128, 128] with v's rows (the step's, then the
  cache's, through a table) writes v^T [128, S + C], exactly.
- The attention output ([24, S, 128]) goes to o's input [S, 3072] by 24 on-chip transfers.

Usage: NPU_COMPILER_SRC=... python attn_layer_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile

import attn_verify as AV
import chain_decode as C
import layer_program as LP
import linear_block as LB
import mixed_verify as MV
import mlp_verify as MLP
import numpy as np
import shave_task as ST
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh

H, NH, NKV, G, HD, EPS = 2560, 24, 4, 6, 128, 1e-6
QKV = (NH + 2 * NKV) * HD
ALIGN = 0x400
vi = lambda n, s: h.make_tensor_value_info(n, TP.FLOAT16, s)  # noqa: E731
i64 = lambda n, a: nh.from_array(np.asarray(a, np.int64), n)  # noqa: E731
f16 = lambda n, a: nh.from_array(np.asarray(a, np.float16), n)  # noqa: E731


def rms(x, g):
    x = x.astype(np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g.astype(np.float32)


def rope(x, cos, sin):
    rot = np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)
    return x * cos.astype(np.float32) + rot * sin.astype(np.float32)


def reference(w, x, cos, sin, kc, vc, mask):
    """numpy, fp32: (h1 [S, H], k [NKV, S, HD] after RoPE, v [NKV, S, HD]); mask [S, S + C] (0 or -inf)."""
    S = x.shape[0]
    qkv = rms(x, w["g_pre"]) @ (w["Wqkv"].astype(np.float32) * w["sqkv"].astype(np.float32))
    q = qkv[:, :NH * HD].reshape(S, NH, HD).transpose(1, 0, 2)
    k = qkv[:, NH * HD:(NH + NKV) * HD].reshape(S, NKV, HD).transpose(1, 0, 2)
    v = qkv[:, (NH + NKV) * HD:].reshape(S, NKV, HD).transpose(1, 0, 2)
    q, k = rope(rms(q, w["g_q"]), cos, sin), rope(rms(k, w["g_k"]), cos, sin)
    kall = np.concatenate([k, kc.astype(np.float32)], 1)
    vall = np.concatenate([v, vc.astype(np.float32)], 1)
    s = q.reshape(NKV, G * S, HD) @ kall.transpose(0, 2, 1) / np.sqrt(HD) + np.tile(mask, (G, 1))
    p = np.exp(s - s.max(-1, keepdims=True))
    att = (p / p.sum(-1, keepdims=True)) @ vall
    att = att.reshape(NH, S, HD).transpose(1, 0, 2).reshape(S, NH * HD)
    o = att @ (w["Wo"].astype(np.float32) * w["so"].astype(np.float32))
    return x.astype(np.float32) + rms(o, w["g_post"]), k, v


def compiler_graph(work, w, S, Cn, mlp=False):
    """The same graph for the compiler: inputs x, cos, sin, kc, vc, mask [S, S + C]; outputs h1, k, v. With `mlp` the
    whole layer: then the MLP half (w's Wgu, sgu, Wd, sd, g_mpre, g_mpost) and h2 in place of h1."""
    nodes, n = [], [0]

    def node(op, ins, **kw):
        n[0] += 1
        out = "t%d" % n[0]
        nodes.append(h.make_node(op, ins, [out], **kw))
        return out

    def norm(x, g):
        m = node("ReduceMean", [node("Mul", [x, x])], axes=[-1])
        return node("Mul", [node("Div", [x, node("Sqrt", [node("Add", [m, "eps"])])]), g])

    def rot(x):
        x1, x2 = node("Slice", [x, "z", "hf", "ax"]), node("Slice", [x, "hf", "d", "ax"])
        return node("Add", [node("Mul", [x, "cos"]), node("Mul", [node("Concat", [node("Neg", [x2]), x1], axis=-1), "sin"])])

    def linear(x, W, s):
        return node("MatMul", [x, node("Mul", [node("Cast", [W], to=TP.FLOAT16), s])])

    qkv = linear(norm("x", "g_pre"), "Wqkv", "sqkv")
    q, k, v = (node("Slice", [qkv, a, b, "ax"]) for a, b in (("z", "eq"), ("eq", "ek"), ("ek", "ev")))
    q = node("Transpose", [node("Reshape", [q, "sq"])], perm=[1, 0, 2])
    k = node("Transpose", [node("Reshape", [k, "skv"])], perm=[1, 0, 2])
    v = node("Transpose", [node("Reshape", [v, "skv"])], perm=[1, 0, 2])
    q, k = rot(norm(q, "g_q")), rot(norm(k, "g_k"))
    nodes.append(h.make_node("Identity", [k], ["k"]))
    nodes.append(h.make_node("Identity", [v], ["v"]))
    kall, vall = node("Concat", [k, "kc"], axis=1), node("Concat", [v, "vc"], axis=1)
    s = node("Mul", [node("MatMul", [node("Reshape", [q, "sg"]), node("Transpose", [kall], perm=[0, 2, 1])]), "sc"])
    p = node("Softmax", [node("Add", [s, node("Reshape", [node("Concat", ["mask"] * G, axis=0), "sm"])])], axis=-1)
    att = node("Reshape", [node("Transpose", [node("Reshape", [node("MatMul", [p, vall]), "sq2"])], perm=[1, 0, 2]), "sa"])
    on = norm(linear(att, "Wo", "so"), "g_post")
    nodes.append(h.make_node("Add", ["x", on], ["h1"]))
    L = S + Cn
    extra = []
    if mlp:
        F = w["Wd"].shape[0]
        gu = linear(norm("h1", "g_mpre"), "Wgu", "sgu")
        a, b = node("Slice", [gu, "z", "fF", "ax"]), node("Slice", [gu, "fF", "f2F", "ax"])
        mo = linear(node("Mul", [node("Mul", [a, node("Sigmoid", [a])]), b]), "Wd", "sd")
        nodes.append(h.make_node("Add", ["h1", norm(mo, "g_mpost")], ["h2"]))
        extra = [i64("fF", [F]), i64("f2F", [2 * F]), nh.from_array(w["Wgu"], "Wgu"), f16("sgu", w["sgu"].reshape(1, -1)),
                 nh.from_array(w["Wd"], "Wd"), f16("sd", w["sd"].reshape(1, -1)), f16("g_mpre", w["g_mpre"]), f16("g_mpost", w["g_mpost"])]
    inits = [f16("eps", [EPS]), f16("sc", 1 / np.sqrt(HD)), i64("z", [0]), i64("hf", [HD // 2]), i64("d", [HD]), i64("ax", [-1]),
             i64("eq", [NH * HD]), i64("ek", [(NH + NKV) * HD]), i64("ev", [QKV]), i64("sq", [S, NH, HD]), i64("skv", [S, NKV, HD]),
             i64("sg", [NKV, G * S, HD]), i64("sm", [1, G * S, L]), i64("sq2", [NH, S, HD]), i64("sa", [S, NH * HD]),
             nh.from_array(w["Wqkv"], "Wqkv"), f16("sqkv", w["sqkv"].reshape(1, -1)), nh.from_array(w["Wo"], "Wo"),
             f16("so", w["so"].reshape(1, -1))] + [f16(name, w[name]) for name in ("g_pre", "g_q", "g_k", "g_post")]
    ins = [vi("x", [S, H]), vi("cos", [S, HD]), vi("sin", [S, HD]), vi("kc", [NKV, Cn, HD]), vi("vc", [NKV, Cn, HD]), vi("mask", [S, L])]
    outs = [vi("h2" if mlp else "h1", [S, H]), vi("k", [NKV, S, HD]), vi("v", [NKV, S, HD])]
    return MLP.compile_model(work, "%s_%d_%d" % ("layer" if mlp else "attn_layer", S, Cn), nodes, ins, outs, inits + extra)


def softmax_kernel(work):
    return ST.Kernel(MLP.compile_model(work, "softmax_k", [h.make_node("Softmax", ["x"], ["y"], axis=-1)], [vi("x", [1, 384, 271])],
                                       [vi("y", [1, 384, 271])], []), layouts)


def rope_kernel(work, S):
    """The compiler's RoPE kernel (rotate half), from its blob of RoPE on [1, 16, S, 128] (as shave_multi_verify.py)."""
    nodes = [h.make_node("Slice", ["x", "z", "hf", "ax"], ["x1"]), h.make_node("Slice", ["x", "hf", "d", "ax"], ["x2"]),
             h.make_node("Neg", ["x2"], ["nx2"]), h.make_node("Concat", ["nx2", "x1"], ["rot"], axis=-1),
             h.make_node("Mul", ["x", "cos"], ["a"]), h.make_node("Mul", ["rot", "sin"], ["b"]), h.make_node("Add", ["a", "b"], ["y"])]
    pos = np.arange(S)[:, None] + 7
    inv = 1.0 / (10000 ** (np.arange(0, HD, 2) / HD))
    ang = np.concatenate([pos * inv, pos * inv], -1)
    inits = [i64("z", [0]), i64("hf", [HD // 2]), i64("d", [HD]), i64("ax", [-1]), f16("cos", np.cos(ang).reshape(1, 1, S, HD)),
             f16("sin", np.sin(ang).reshape(1, 1, S, HD))]
    return ST.Kernel(MLP.compile_model(work, "rope_k_%d" % S, nodes, [vi("x", [1, 16, S, HD])], [vi("y", [1, 16, S, HD])], inits), layouts)


def add_template(work, R, L):
    """The compiler's fp16 Add of two [R, L] tensors (one DPU task)."""
    blob = MLP.compile_model(work, "add_%d_%d" % (R, L), [h.make_node("Add", ["a", "b"], ["y"])], [vi("a", [1, R, L]), vi("b", [1, R, L])],
                             [vi("y", [1, R, L])], [])
    return LP.AddTask(blob, layouts)


def layout(S, Cn):
    """Byte offsets of the parts of our input, and its size."""
    e, L = 2, S + Cn
    parts = [("x", S * H * e), ("cos", S * HD * e), ("sin", S * HD * e), ("kc", NKV * Cn * HD * e), ("vc", NKV * Cn * HD * e),
             ("tk", NKV * L * 16)] + ([("mask", G * S * L * e)] if S > 1 else [])
    at, offs = 0, {}
    for name, size in parts:
        offs[name] = at
        at += -(-size // ALIGN) * ALIGN
    return offs, at


class Cut(Exception):
    """attention() stops here (attn_bisect.py): write out buffer `name`, `nbytes` of it."""

    def __init__(self, name, nbytes):
        super().__init__(name)
        self.name, self.nbytes = name, nbytes


def tiles(rows, units=2):
    """(unit, first row, rows) of `rows` cut among the SHAVE units."""
    n = max(1, rows // units)
    return [(u, r0, min(n, rows - r0)) for u, r0 in enumerate(range(0, rows, n))]


def tables(p, S, Cn, offs):
    """Declare p x v's and v^T's weight tables (constants: v^T's rows; the step's v rows, then the cache's) once "vt" and
    "vn" are placed; return the host's maker of q x k^T's table (tk_table(bias)), which points at the step's k rows
    ("kr"), then the cache's."""
    e, L, places = 2, S + Cn, p.sp.places
    at = places["in"]
    tp = LP.TableTask.table([places["vt"] + (hh * HD + d) * L * e for hh in range(NKV) for d in range(HD)])
    tv = LP.TableTask.table([places["vn"] + (hh * S + j) * HD * e if j < S else at + offs["vc"] + (hh * Cn + j - S) * HD * e
                             for hh in range(NKV) for j in range(L)])
    p.buffer("tp", len(tp), "constant", tp)
    p.buffer("tv", len(tv), "constant", tv)

    def tk_table(bias):
        return LP.TableTask.table([places["kr"] + (hh * S + j) * HD * e if j < S else at + offs["kc"] + (hh * Cn + j - S) * HD * e
                                   for hh in range(NKV) for j in range(L)], 1 / np.sqrt(HD), np.tile(bias, NKV))
    return tk_table


def attention(p, S, Cn, k, offs, h1, upto=None, core=None):
    """The attention half's items, on buffers already placed: "in" (the input, parts at `offs`), the constants g_pre,
    g_post, g_q, g_k, eye, tp, tv, and xn, q, kn, vn, qn, kn2, kr, vt, s, pr, o, oc, op, on; x + the half's output goes
    to `h1` (a name or (name, offset)). With `upto`, raises Cut after that many steps. `core`, if given, adds the items
    from the RoPE'd q and k ("q", "kr") and the step's v ("vn") to the attention output "o" ([24, S, 128]) in place of
    the ones here (v^T, q x k^T, the mask, Softmax, p x v)."""
    e = 2
    p.shave([(k["rms"], u, [("in", offs["x"] + r0 * H * e, (H, n), None), ("g_pre", 0, (H, 1), None), ("xn", r0 * H * e, (H, n), None)], None)
             for u, r0, n in tiles(S)])

    def qkv_dst(col):
        head = col // HD
        if head < NH:
            return "q", head * S * HD * e, HD * e
        if head < NH + NKV:
            return "kn", (head - NH) * S * HD * e, HD * e
        return "vn", (head - NH - NKV) * S * HD * e, HD * e
    p.linear(k["qkv"], k["q_qkv"], "xn", qkv_dst)
    if upto == 1:
        raise Cut("q", NH * S * HD * e)
    p.shave([(k["rms"], u, [(src, r0 * HD * e, (HD, n), None), (g, 0, (HD, 1), None), (dst, r0 * HD * e, (HD, n), None)], None)
             for src, g, dst, rows in (("q", "g_q", "qn", NH * S), ("kn", "g_k", "kn2", NKV * S)) for u, r0, n in tiles(rows)])
    p.shave([(k["rope"], u, [(src, h0 * S * HD * e, (HD, S, n), None), ("in", offs["cos"], (HD, S, 1), None),
                             ("in", offs["sin"], (HD, S, 1), None), (dst, h0 * S * HD * e, (HD, S, n), None)], None)
             for src, dst, heads in (("qn", "q", NH), ("kn2", "kr", NKV)) for u, h0, n in tiles(heads)])
    if upto == 2:
        raise Cut("q", NH * S * HD * e)
    if core:
        core(p)
    else:
        core_items(p, S, Cn, k, offs, upto)
    p.copy([(("o", hh * S * HD * e), ("oc", hh * HD * e), S * HD * e, (S, NH * HD * e) if S > 1 else None) for hh in range(NH)])
    if upto == 7:
        raise Cut("oc", NH * S * HD * e)
    p.linear(k["o"], k["q_o"], "oc", lambda col: ("op", col * e, H * e))
    if upto == 8:
        raise Cut("op", S * H * e)
    p.shave([(k["rms"], u, [("op", r0 * H * e, (H, n), None), ("g_post", 0, (H, 1), None), ("on", r0 * H * e, (H, n), None)], None)
             for u, r0, n in tiles(S)])
    p.add(k["add"], ("in", offs["x"]), "on", h1)


def core_items(p, S, Cn, k, offs, upto=None):
    """Attention's core with the caches on chip (in the input): v^T, q x k^T, the mask, Softmax, p x v."""
    e, L, R = 2, S + Cn, G * S
    for hh in range(NKV):
        p.task(k["vt"], "eye", ("tv", hh * L * 16), ("vt", hh * HD * L * e))
    if upto == 3:
        raise Cut("vt", NKV * HD * L * e)
    for hh in range(NKV):
        p.task(k["qk"], ("q", hh * R * HD * e), ("in", offs["tk"] + hh * L * 16), ("s", hh * R * L * e))
    if S > 1:
        for hh in range(NKV):
            p.add(k["mask"], ("s", hh * R * L * e), ("in", offs["mask"]), ("s", hh * R * L * e))
    if upto == 4:
        raise Cut("s", NKV * R * L * e)
    p.shave([(k["softmax"], u, [(name, r0 * L * e, (L, n), None) for name in ("s", "pr")], ST.softmax_scalars(L, n))
             for u, r0, n in tiles(NKV * R)])
    if upto == 5:
        raise Cut("pr", NKV * R * L * e)
    for hh in range(NKV):
        p.task(k["pv"], ("pr", hh * R * L * e), ("tp", hh * HD * 16), ("o", hh * R * HD * e))
    if upto == 6:
        raise Cut("o", NH * S * HD * e)


def program(skeleton, S, Cn, w, k, upto=None):
    """Our program, the host's maker of the table of q x k^T (tk_table(bias)) and the end of on-chip memory used. With
    `upto` the program stops after that many steps and writes out the buffer the last one wrote (attn_bisect.py)."""
    e, L, R = 2, S + Cn, G * S
    offs, size = layout(S, Cn)
    p = LP.Program(skeleton, layouts)
    p.buffer("in", size, "input")
    for name in ("g_pre", "g_post", "g_q", "g_k"):
        p.buffer(name, len(w[name]) * e, "constant", w[name])
    p.buffer("eye", HD * HD * e, "constant", np.eye(HD, dtype=np.float16))
    for name, nbytes in (("xn", S * H * e), ("q", NH * S * HD * e), ("kn", NKV * S * HD * e), ("vn", NKV * S * HD * e),
                         ("qn", NH * S * HD * e), ("kn2", NKV * S * HD * e), ("kr", NKV * S * HD * e), ("vt", NKV * HD * L * e),
                         ("s", NKV * R * L * e)):
        p.buffer(name, nbytes)
    tk_table = tables(p, S, Cn, offs)
    # buffers whose use begins after another's ends: Softmax's output where q's norm was (q x k^T has read it), p x v's
    # where the scores were, o's input where q was, o's output where x's norm was, the last norm's where v^T was, h1
    # where Softmax's output was
    if S * H > NKV * HD * L:
        raise ValueError("the last norm's output does not fit where v^T was")
    for name, other in (("pr", "qn"), ("o", "s"), ("oc", "q"), ("op", "xn"), ("on", "vt"), ("h1", "qn")):
        p.alias(name, other)
    try:
        attention(p, S, Cn, k, offs, "h1", upto)
    except Cut as c:
        p.store(c.name, 0, c.nbytes)
        return p.build(S, (S, size // (S * e)), (S, c.nbytes // (S * e))), tk_table, p.sp.at
    p.store("h1", 0, S * H * e)
    p.store("kr", S * H * e, NKV * S * HD * e)
    p.store("vn", S * H * e + NKV * S * HD * e, NKV * S * HD * e)
    blob = p.build(S, (S, size // (S * e)), (S, H + 2 * NKV * HD))
    return blob, tk_table, p.sp.at


L, POS0 = 128, 40  # keys a step attends over (the step's S, then C = L - S cache slots), and the step's first position


def setup(work, rng):
    """The skeleton, random weights and the kernels and templates that do not depend on S."""
    skeleton = MV.compile_graph(work, 4, 160, rng.integers(-127, 128, (H, 160)).astype(np.int8),
                                (rng.uniform(0.5, 1.5, 160) * 0.01).astype(np.float16))
    kern = {"rms": ST.Kernel(skeleton, layouts, 0, 0), "softmax": softmax_kernel(work)}
    w = {"Wqkv": rng.integers(-127, 128, (H, QKV)).astype(np.int8), "sqkv": (rng.uniform(0.5, 1.5, QKV) / np.sqrt(H) / 64).astype(np.float16),
         "Wo": rng.integers(-127, 128, (NH * HD, H)).astype(np.int8), "so": (rng.uniform(0.5, 1.5, H) / np.sqrt(NH * HD) / 64).astype(np.float16)}
    for name, n in (("g_pre", H), ("g_q", HD), ("g_k", HD), ("g_post", H)):
        w[name] = rng.uniform(0.5, 1.5, n).astype(np.float16)
    q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731
    kern["q_qkv"], kern["q_o"] = q(w["Wqkv"], w["sqkv"]), q(w["Wo"], w["so"])
    if LB.chunk(H, QKV) != HD:
        raise ValueError("qkv's chunk is not one head")
    kern["qkv"] = MLP.linear_template(work, 4, H, HD, rng)
    # o's chunk: 128 columns (20 tasks); its weights take 2 x 394 KB (LB.chunk()'s 160 would take 2 x 494 KB)
    kern["o"] = MLP.linear_template(work, 4, NH * HD, 128, rng)
    return skeleton, w, kern


def shaped(work, kern, S):
    """Add the kernels and templates of S tokens to `kern`."""
    R = G * S
    kern["rope"] = rope_kernel(work, S)
    kern["vt"], kern["qk"], kern["pv"] = (AV.product_template(work, HD, HD, L), AV.product_template(work, R, HD, L),
                                          AV.product_template(work, R, L, HD))
    if S > 1:
        kern["mask"] = add_template(work, R, L)
    kern["add"] = MLP.add_task(work, S)


def inputs(rng, S, tk_table):
    """A step's inputs: (x, cos, sin, kc, vc, mask [S, L] of 0 and -inf) and our program's input built from them."""
    Cn = L - S
    x = (rng.standard_normal((S, H)) * 2).astype(np.float16)
    pos = np.arange(S)[:, None] + POS0
    inv = 1.0 / (10000 ** (np.arange(0, HD, 2) / HD))
    ang = np.concatenate([pos * inv, pos * inv], -1)
    cos, sin = np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)
    kc = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
    vc = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
    mask = np.zeros((S, L), np.float32)
    mask[:, S + POS0:] = -np.inf  # POS0 cache slots in use, the rest masked out
    mask[:, :S][np.triu(np.ones((S, S), bool), 1)] = -np.inf
    offs, size = layout(S, Cn)
    raw = bytearray(size)
    for name, arr in (("x", x), ("cos", cos), ("sin", sin), ("kc", kc), ("vc", vc)):
        b = np.ascontiguousarray(arr).tobytes()
        raw[offs[name]:offs[name] + len(b)] = b
    if S > 1:  # causality by the add; the table's bias stays 0
        b = np.tile(np.maximum(mask, -65504), (G, 1)).astype(np.float16).tobytes()
        raw[offs["mask"]:offs["mask"] + len(b)] = b
        t = tk_table(np.zeros(L, np.float32))
    else:  # one token: the mask is the same for every row, the table's bias
        t = tk_table(mask[0])
    raw[offs["tk"]:offs["tk"] + len(t)] = t
    return (x, cos, sin, kc, vc, mask), np.frombuffer(bytes(raw), np.float16)


def main():
    work = tempfile.mkdtemp(prefix="attn_layer_")
    rng = np.random.default_rng(11)
    skeleton, w, kern = setup(work, rng)
    for S in (1, 4, 16):
        Cn = L - S
        shaped(work, kern, S)
        ours, tk_table, end = program(skeleton, S, Cn, w, kern)
        theirs = open(compiler_graph(work, w, S, Cn), "rb").read()
        (x, cos, sin, kc, vc, mask), xin = inputs(rng, S, tk_table)
        ref = reference(w, x, cos, sin, kc, vc, mask)
        try:
            y = MLP.zenpu.infer_tool(ours, xin, timeout=20)[0].astype(np.float32)
        except MLP.zenpu.ZeError as err:
            sys.exit("S %d: DEVICE ERROR in our blob: %s" % (S, err))
        theirs_in = [x, cos, sin, kc, vc, np.maximum(mask, -65504).astype(np.float16)]
        z = MLP.zenpu.infer_tool(theirs, *theirs_in)
        ours_out = [y[:S * H].reshape(S, H), y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD), y[S * H + NKV * S * HD:].reshape(NKV, S, HD)]
        rel = lambda a, r: np.abs(a.astype(np.float32) - r).max() / np.abs(r).max()  # noqa: E731
        errs = ["%s %.5f / %.5f" % (n, rel(a, r), rel(b.reshape(r.shape), r)) for n, a, b, r in zip(("h1", "k", "v"), ours_out, z, ref)]
        t = AV.timed([(ours, [xin]), (theirs, theirs_in)])
        print("S %2d C %3d (on chip to 0x%x): relative error ours / compiler's: %s | %.3f ms, compiler's %.3f ms" % (
            S, Cn, end, ", ".join(errs), *t), flush=True)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
