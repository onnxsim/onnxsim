"""A tiny decoder-only LM written in ONNX text, for the PocketRL demo/tests.

Pre-LN transformer blocks (LayerNormalization -> multi-head causal attention
-> residual, LayerNormalization -> ReLU MLP -> residual), a learned token
embedding read with ``Gather`` and a final ``lm_head`` MatMul -- the same
layout as the decoder layers PocketRL trains (every ``MatMul`` weight inside a
block is ActGRA-projected; the embedding and ``lm_head`` stay frozen).
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import numpy_helper, parser


def _block(i: int, heads: int, d: int) -> str:
    dh = d // heads
    p = f"l{i}"
    h_in = "h0" if i == 0 else f"h{i}"
    return f"""
    {p}_a = LayerNormalization <axis = -1> ({h_in}, layers{i}_ln1_scale, layers{i}_ln1_bias)
    {p}_q = MatMul ({p}_a, layers{i}_wq)
    {p}_k = MatMul ({p}_a, layers{i}_wk)
    {p}_v = MatMul ({p}_a, layers{i}_wv)
    {p}_q4 = Reshape ({p}_q, heads_shape)
    {p}_k4 = Reshape ({p}_k, heads_shape)
    {p}_v4 = Reshape ({p}_v, heads_shape)
    {p}_qt = Transpose <perm = [0, 2, 1, 3]> ({p}_q4)
    {p}_kt = Transpose <perm = [0, 2, 3, 1]> ({p}_k4)
    {p}_vt = Transpose <perm = [0, 2, 1, 3]> ({p}_v4)
    {p}_s = MatMul ({p}_qt, {p}_kt)
    {p}_ss = Mul ({p}_s, attn_scale)
    {p}_sm = Add ({p}_ss, causal_mask)
    {p}_p = Softmax <axis = -1> ({p}_sm)
    {p}_o = MatMul ({p}_p, {p}_vt)
    {p}_ot = Transpose <perm = [0, 2, 1, 3]> ({p}_o)
    {p}_o3 = Reshape ({p}_ot, model_shape)
    {p}_att = MatMul ({p}_o3, layers{i}_wo)
    {p}_r1 = Add ({h_in}, {p}_att)
    {p}_m = LayerNormalization <axis = -1> ({p}_r1, layers{i}_ln2_scale, layers{i}_ln2_bias)
    {p}_f1 = MatMul ({p}_m, layers{i}_w1)
    {p}_g = Relu ({p}_f1)
    {p}_f2 = MatMul ({p}_g, layers{i}_w2)
    h{i + 1} = Add ({p}_r1, {p}_f2)
"""


def build_tiny_lm(
    vocab: int,
    seq: int,
    d_model: int = 32,
    n_layer: int = 2,
    heads: int = 2,
    seed: int = 0,
) -> onnx.ModelProto:
    """``tokens`` int64 ``[B, seq]`` -> ``logits`` float ``[B, seq, vocab]``."""
    if d_model % heads:
        raise ValueError("d_model must be divisible by heads")
    dh = d_model // heads
    body = "\n".join(_block(i, heads, d_model) for i in range(n_layer))
    text = f"""
    <ir_version: 8, opset_import: ["" : 17]>
    tiny_lm (int64[B, {seq}] tokens) => (float[B, {seq}, {vocab}] logits)
    <int64[4] heads_shape = {{0, 0, {heads}, {dh}}},
     int64[3] model_shape = {{0, 0, {d_model}}},
     float attn_scale = {{{1.0 / np.sqrt(dh)}}}>
    {{
        e = Gather (wte, tokens)
        h0 = Add (e, wpe)
        {body}
        hf = LayerNormalization <axis = -1> (h{n_layer}, lnf_scale, lnf_bias)
        logits = MatMul (hf, lm_head)
    }}
    """
    model = parser.parse_model(text)
    rng = np.random.default_rng(seed)

    def w(*shape, scale=None):
        scale = scale if scale is not None else 1.0 / np.sqrt(shape[0])
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    inits = {
        "wte": w(vocab, d_model, scale=0.5),
        "wpe": w(seq, d_model, scale=0.1),
        "causal_mask": np.triu(np.full((seq, seq), -1e9, np.float32), k=1),
        "lnf_scale": np.ones(d_model, np.float32),
        "lnf_bias": np.zeros(d_model, np.float32),
        "lm_head": w(d_model, vocab),
    }
    for i in range(n_layer):
        p = f"l{i}"
        inits.update(
            {
                f"layers{i}_ln1_scale": np.ones(d_model, np.float32),
                f"layers{i}_ln1_bias": np.zeros(d_model, np.float32),
                f"layers{i}_wq": w(d_model, d_model),
                f"layers{i}_wk": w(d_model, d_model),
                f"layers{i}_wv": w(d_model, d_model),
                f"layers{i}_wo": w(d_model, d_model),
                f"layers{i}_ln2_scale": np.ones(d_model, np.float32),
                f"layers{i}_ln2_bias": np.zeros(d_model, np.float32),
                f"layers{i}_w1": w(d_model, 4 * d_model),
                f"layers{i}_w2": w(4 * d_model, d_model),
            }
        )
    model.graph.initializer.extend(numpy_helper.from_array(v, k) for k, v in inits.items())
    onnx.checker.check_model(model)
    return model
