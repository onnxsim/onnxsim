#!/usr/bin/env python3
"""AWQ-style activation-aware scaling for export_blocks.py's group-wise int4 (one term): per input channel, a scale s from the
calibration activations' mean magnitude (s = mean|x| ** alpha, alpha searched per layer and matrix group on the layer's own
output error) multiplies the matrix's input columns before quantization, and 1 / s is folded into what produces that input,
so the graph and the device kernel are unchanged:
  q, k, v  <- input_layernorm gain          gate, up <- post_attention_layernorm gain
  o        <- v_proj rows (one scale per kv-head channel, shared by the query heads of the group)
  down     <- up_proj rows
Writes <out>/<layer>.npz with the changed fp32 tensors (n1, n2, q, k, v, o, gate, up, down: llm_reference's layer keys);
export_blocks.py --weights-dir reads them.

  awq.py CHECKPOINT OUT_DIR --text FILE [--ncal 4096] [--chunk 256] [--sample 512]
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "axera"))
sys.path.insert(0, HERE)

import export_blocks as E  # noqa: E402
import llm_reference as R  # noqa: E402
from gptq import layer_capture  # noqa: E402

ALPHAS = np.linspace(0.0, 1.0, 11)


def qdq(W):
    """W [out, in] -> its group-wise int4 round trip (groups of 128 along in)"""
    q, s = E.quant_g128(np.ascontiguousarray(W.T, np.float32))
    return E.dequant_g128(q, s).T


def search(X, mats, tie=None):
    """X [T, in] (the matrices' common input), mats [W [out, in]]. Returns the per-channel scale (s >= 0, s = 1 for alpha 0)
    with the least summed output error of the scaled and quantized matrices. tie(s) maps s onto the allowed form."""
    xm = np.abs(X).mean(axis=0) + 1e-8
    ref = [X @ W.T for W in mats]
    best, best_s = None, np.ones_like(xm)
    for a in ALPHAS:
        s = xm**a
        s = s / np.sqrt(s.max() * s.min())
        if tie is not None:
            s = tie(s)
        err = sum(
            float(((X @ (qdq(W * s[None, :]) / s[None, :]).T - r) ** 2).sum())
            for W, r in zip(mats, ref)
        )
        if best is None or err < best:
            best, best_s = err, s
    return best_s.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument(
        "--text",
        action="append",
        required=True,
        help="calibration text file (repeatable)",
    )
    ap.add_argument("--ncal", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument(
        "--sample",
        type=int,
        default=512,
        help="calibration rows the alpha search scores on",
    )
    a = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(a.checkpoint, "tokenizer.json"))
    ids = []
    for f in a.text:
        with open(f, encoding="utf-8") as fh:
            ids += tok.encode(fh.read()).ids
    ids = ids[: a.ncal]
    chunks = [ids[i : i + a.chunk] for i in range(0, len(ids) - a.chunk + 1, a.chunk)]
    m = R.Model.load(a.checkpoint, cache_bytes=1 << 30)
    g = m.nh // m.nkv
    rng = np.random.default_rng(0)
    hs = [m.embed(c) for c in chunks]
    os.makedirs(a.out, exist_ok=True)
    for li in range(m.L):
        t = time.time()
        caps, outs = [], []
        for h in hs:
            o, cap = layer_capture(m, li, h)
            outs.append(o)
            caps.append(cap)
        hs = outs  # each layer is calibrated on the fp32 model's own activations
        X = {
            k: np.concatenate([c[k] for c in caps]) for k in ("q", "o", "gate", "down")
        }
        pick = rng.choice(len(X["q"]), size=min(a.sample, len(X["q"])), replace=False)
        lw = {k: v.copy() for k, v in m.layer_weights(li).items() if v is not None}
        # o's input channel h*hd + d is v's channel (h // g)*hd + d: one scale per kv channel, repeated over the g heads
        hd = m.hd

        def tie_o(s):
            sv = s.reshape(m.nkv, g, hd).mean(axis=1)
            return np.repeat(sv[:, None, :], g, axis=1).reshape(-1)

        s1 = search(X["q"][pick], [lw["q"], lw["k"], lw["v"]])
        for k in ("q", "k", "v"):
            lw[k] = lw[k] * s1[None, :]
        lw["n1"] = lw["n1"] / s1
        so = search(X["o"][pick] / 1.0, [lw["o"]], tie=tie_o)
        lw["o"] = lw["o"] * so[None, :]
        lw["v"] = lw["v"] / so.reshape(m.nkv, g, hd)[:, 0, :].reshape(-1)[:, None]
        s2 = search(X["gate"][pick], [lw["gate"], lw["up"]])
        for k in ("gate", "up"):
            lw[k] = lw[k] * s2[None, :]
        lw["n2"] = lw["n2"] / s2
        sd = search(X["down"][pick], [lw["down"]])
        lw["down"] = lw["down"] * sd[None, :]
        lw["up"] = lw["up"] / sd[:, None]
        np.savez(
            os.path.join(a.out, f"{li:02d}.npz"),
            **{
                k: lw[k] for k in ("n1", "n2", "q", "k", "v", "o", "gate", "up", "down")
            },
        )
        print(f"layer {li} in {time.time() - t:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
