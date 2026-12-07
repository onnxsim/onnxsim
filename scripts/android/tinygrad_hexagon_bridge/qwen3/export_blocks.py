#!/usr/bin/env python3
"""Export Qwen3 (HF checkpoint) as row-block ONNX programs for onnx-remote's Hexagon worker: one graph per group of
consecutive decoder layers, over a block of ROWS token positions, with the KV caches kept on the device.

The graph form is the one ../plamo3 uses (plamo3_onnx.build_block): inputs hidden [rows, H], position_ids int64 [rows],
attn_mask [rows, C + rows], wsel [C, rows], wmask [C, 1], past_k_{i} / past_v_{i} [nkv, C, hd] (recurrent state: outputs
next_past_k_{i} / next_past_v_{i}), output hidden_out [rows, H]. The layer matrices are group-wise int4 (128 rows per group,
round to nearest) in plamo3_onnx._qconst4_grouped's form, which the tinygrad fork lowers to its HMX int4 GEMM
(ONNX_Q4_HMX=1). The host keeps the embedding, the final norm and the (tied) LM head.

  export_blocks.py CHECKPOINT_DIR OUT_DIR [--chunk 4] [--rows 32] [--cache-len 256] [--layers 0-27] [--terms 1|2|0] [--qdir GPTQ_DIR] [--weights-dir AWQ_DIR] [--fuse-terms]
"""

import argparse
import os
import sys

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "axera"))

import llm_reference as R  # noqa: E402
import plamo3_onnx as P  # noqa: E402

GROUP = 128
Q4_MAX_K = 10240  # the fork's HMX int4 GEMM (nn/onnx.py _matmul_q4)
MAX_POS = 4096


def quant_g128(B, search=False):
    """B [K, N] -> int4 codes [K, N] in [-8, 7] and fp32 scales [K / 128, N] (symmetric). With search, each (group,
    column) takes the scale absmax / d (d in 7..12) with the least squared weight error, instead of absmax / 7."""
    K, N = B.shape
    g = B.reshape(K // GROUP, GROUP, N)
    amax = np.abs(g).max(axis=1)
    amax[amax == 0] = 1.0
    best_s, best_e = amax / 7.0, None
    for d in np.linspace(7.0, 12.0, 21) if search else (7.0,):
        s = amax / d
        e = (
            (np.clip(np.round(g / s[:, None, :]), -8, 7) * s[:, None, :] - g) ** 2
        ).sum(axis=1)
        if best_e is None:
            best_e = e
            continue
        better = e < best_e
        best_s, best_e = np.where(better, s, best_s), np.where(better, e, best_e)
    q = np.clip(np.round(g / best_s[:, None, :]), -8, 7).astype(np.int8).reshape(K, N)
    return q, best_s.astype(np.float32)


def dequant_g128(q, s):
    K, N = q.shape
    return (q.reshape(K // GROUP, GROUP, N).astype(np.float32) * s[:, None, :]).reshape(
        K, N
    )


def layer_body(
    b,
    m,
    c,
    i,
    hidden,
    cos_p,
    sin_p,
    past_k,
    past_v,
    mask,
    rows,
    terms,
    qdir=None,
    fuse_terms=False,
):
    """One Qwen3 decoder layer over `rows` positions; the block's K/V go after the cache. Returns (hidden, k, v)."""
    nh, nkv, hd = m.nh, m.nkv, m.hd
    g = nh // nkv
    lw = m.layer_weights(i)

    def mm(x, name, w):
        """x @ w.T for an HF weight [out, in]: fp32 (terms 0), or a sum of `terms` group-int4 MatMuls, each term
        quantizing what the earlier ones left (two terms: about int8 accuracy, on the same HMX int4 kernel). fuse_terms: one
        MatMul of [x, x, ...] with the terms' codes stacked along K, the same sum with one output instead of one per term
        (where the stacked K fits the HMX int4 kernel's 10240: not down_proj, whose output is small anyway)."""
        B = np.ascontiguousarray(w.T, dtype=np.float32)
        fuse = fuse_terms and terms > 1 and terms * B.shape[0] <= Q4_MAX_K
        if not terms:
            return b.node("MatMul", [x, b.const(name, B)])
        y, qs, ss = None, [], []
        z = np.load(os.path.join(qdir, f"{i:02d}.npz")) if qdir else None
        for t in range(terms):
            if (
                t == 0 and z is not None
            ):  # precomputed codes (gptq.py): [out, in] -> [in, out]
                key = name.split("_w_")[1]
                q, s = z[key + "_q"].T.astype(np.int8), z[key + "_s"].astype(np.float32)
            else:
                q, s = quant_g128(B)
            B = B - dequant_g128(q, s)
            if fuse:
                qs.append(q)
                ss.append(s)
                continue
            p = b.node(
                "MatMul",
                [x, P._qconst4_grouped(b, f"{name}_t{t}" if t else name, q, s)],
            )
            y = p if y is None else b.node("Add", [y, p])
        if fuse:
            xs = b.node("Concat", [x] * terms, axis=-1)
            return b.node(
                "MatMul",
                [
                    xs,
                    P._qconst4_grouped(b, name, np.concatenate(qs), np.concatenate(ss)),
                ],
            )
        return y

    rms = lambda x, gain: b.rms(x, b.const(f"l{i}_{gain}", lw[gain]), c["eps"])  # noqa: E731
    shape_q = b.const(f"l{i}_rq", np.array([rows, nh, hd], np.int64))
    shape_kv = b.const(f"l{i}_rkv", np.array([rows, nkv, hd], np.int64))
    shape_qg = b.const(f"l{i}_rqg", np.array([nkv, g, rows, hd], np.int64))
    shape_att = b.const(f"l{i}_ratt", np.array([rows, nh * hd], np.int64))

    # q/k norm and RoPE run on [rows, heads, hd] (hd contiguous), before the transpose to [heads, rows, hd]: after it the
    # DSP compile made the q kernel scalar (1 ms per layer on the Q8B)
    cos3 = b.node("Unsqueeze", [cos_p, c["ax1"]])  # [rows, 1, hd]
    sin3 = b.node("Unsqueeze", [sin_p, c["ax1"]])

    def rope(x):
        x1 = b.node("Slice", [x, c["s0"], c["sh"], c["axl"]])
        x2 = b.node("Slice", [x, c["sh"], c["shd"], c["axl"]])
        rot = b.node("Concat", [b.node("Neg", [x2]), x1], axis=-1)
        return b.node("Add", [b.node("Mul", [x, cos3]), b.node("Mul", [rot, sin3])])

    x = rms(hidden, "n1")
    q = mm(x, f"l{i}_w_q", lw["q"])
    k = mm(x, f"l{i}_w_k", lw["k"])
    v = mm(x, f"l{i}_w_v", lw["v"])
    q = b.node(
        "Transpose", [rope(rms(b.node("Reshape", [q, shape_q]), "qn"))], perm=[1, 0, 2]
    )
    k = b.node(
        "Transpose", [rope(rms(b.node("Reshape", [k, shape_kv]), "kn"))], perm=[1, 0, 2]
    )
    v = b.node("Transpose", [b.node("Reshape", [v, shape_kv])], perm=[1, 0, 2])
    kall = b.node("Concat", [past_k, k], axis=1)  # [nkv, C + rows, hd]
    vall = b.node("Concat", [past_v, v], axis=1)
    qg = b.node("Reshape", [q, shape_qg])  # [nkv, g, rows, hd]
    kt = b.node("Transpose", [b.node("Unsqueeze", [kall, c["ax1"]])], perm=[0, 1, 3, 2])
    vg = b.node("Unsqueeze", [vall, c["ax1"]])
    s = b.node("Add", [b.node("Mul", [b.node("MatMul", [qg, kt]), c["scale"]]), mask])
    att = b.node("MatMul", [b.node("Softmax", [s], axis=-1), vg])  # [nkv, g, rows, hd]
    att = b.node("Reshape", [b.node("Transpose", [att], perm=[2, 0, 1, 3]), shape_att])
    h1 = b.node("Add", [hidden, mm(att, f"l{i}_w_o", lw["o"])])
    x = rms(h1, "n2")
    gate = mm(x, f"l{i}_w_gate", lw["gate"])
    up = mm(x, f"l{i}_w_up", lw["up"])
    a = b.node("Mul", [b.node("Mul", [gate, b.node("Sigmoid", [gate])]), up])
    out = b.node("Add", [h1, mm(a, f"l{i}_w_down", lw["down"])])
    return out, k, v


def build_block(
    m, layers, out_path, cache_len, rows, terms=1, qdir=None, fuse_terms=False
):
    layers = list(layers)
    b = P._Builder()
    c = P._common(b, m)  # eps 1e-6 and 1/sqrt(hd), as in Qwen3's config
    assert m.eps == 1e-6, f"rms_norm_eps {m.eps}: _common's eps is 1e-6"
    cos, sin = m.rope_cos_sin(np.arange(MAX_POS))
    cos_p = b.node("Gather", [b.const("cos_tab", cos), "position_ids"], axis=0)
    sin_p = b.node("Gather", [b.const("sin_tab", sin), "position_ids"], axis=0)
    nkv, hd, H = m.nkv, m.hd, m.H
    inputs = [
        h.make_tensor_value_info("hidden", T.FLOAT, [rows, H]),
        h.make_tensor_value_info("position_ids", T.INT64, [rows]),
        h.make_tensor_value_info("attn_mask", T.FLOAT, [rows, cache_len + rows]),
        h.make_tensor_value_info("wsel", T.FLOAT, [cache_len, rows]),
        h.make_tensor_value_info("wmask", T.FLOAT, [cache_len, 1]),
    ]
    keep_m = b.node("Sub", [b.const("one_c", np.array(1.0, np.float32)), "wmask"])
    outputs = []
    hidden = "hidden"
    for i in layers:
        pk, pv = f"past_k_{i}", f"past_v_{i}"
        for n in (pk, pv):
            inputs.append(h.make_tensor_value_info(n, T.FLOAT, [nkv, cache_len, hd]))
        hidden, k, v = layer_body(
            b,
            m,
            c,
            i,
            hidden,
            cos_p,
            sin_p,
            pk,
            pv,
            "attn_mask",
            rows,
            terms,
            qdir,
            fuse_terms,
        )
        for past, new in ((pk, k), (pv, v)):
            kept = b.node("Mul", [past, keep_m])
            written = b.node("MatMul", ["wsel", new])  # [nkv, C, hd]
            b.nodes.append(h.make_node("Add", [kept, written], [f"next_{past}"]))
            outputs.append(
                h.make_tensor_value_info(f"next_{past}", T.FLOAT, [nkv, cache_len, hd])
            )
    b.nodes.append(h.make_node("Identity", [hidden], ["hidden_out"]))
    outputs.insert(0, h.make_tensor_value_info("hidden_out", T.FLOAT, [rows, H]))
    graph = h.make_graph(
        b.nodes, f"qwen3_block_{layers[0]}_{layers[-1]}", inputs, outputs, b.inits
    )
    proto = h.make_model(graph, opset_imports=[h.make_opsetid("", P.OPSET)])
    proto.ir_version = 9
    return P._save(proto, out_path, external=False)


def override_weights(m, wdir):
    """m.layer_weights(li) with the tensors in <wdir>/<li>.npz (fp32, llm_reference's layer keys) in place of the checkpoint's"""
    orig = m.layer_weights

    def layer_weights(li):
        path = os.path.join(wdir, f"{li:02d}.npz")
        if not os.path.exists(path):
            return orig(li)
        z = np.load(path)
        return {**orig(li), **{k: z[k].astype(np.float32) for k in z.files}}

    m.layer_weights = layer_weights


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--cache-len", type=int, default=256)
    ap.add_argument("--layers", default=None, help="first-last layer, default all")
    ap.add_argument(
        "--terms",
        type=int,
        default=1,
        help="group-int4 terms per matrix (2: the second quantizes the first's residual), 0 for fp32 weights",
    )
    ap.add_argument(
        "--qdir",
        help="int4 codes and group scales per layer from gptq.py (<qdir>/<layer>.npz)",
    )
    ap.add_argument(
        "--weights-dir",
        help="per-layer fp32 tensors that replace the checkpoint's (<dir>/<layer>.npz with llm_reference layer keys, e.g. awq.py's)",
    )
    ap.add_argument(
        "--fuse-terms",
        action="store_true",
        help="one MatMul per matrix: [x, x] times the terms' codes stacked along K (one output instead of one per term)",
    )
    a = ap.parse_args()
    m = R.Model.load(a.checkpoint, cache_bytes=0)
    if a.weights_dir:
        override_weights(m, a.weights_dir)
    if m.model_type != "qwen3":
        sys.exit(f"model_type {m.model_type}: this exporter is for qwen3")
    os.makedirs(a.out, exist_ok=True)
    lo, hi = (0, m.L - 1) if a.layers is None else map(int, a.layers.split("-"))
    for start in range(lo, hi + 1, a.chunk):
        end = min(start + a.chunk - 1, hi)
        path = os.path.join(a.out, f"chunk_{start:02d}_{end:02d}.onnx")
        build_block(
            m,
            range(start, end + 1),
            path,
            a.cache_len,
            a.rows,
            a.terms,
            a.qdir,
            a.fuse_terms,
        )
        print(
            "chunk", start, end, path, f"{os.path.getsize(path) >> 20} MB", flush=True
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
