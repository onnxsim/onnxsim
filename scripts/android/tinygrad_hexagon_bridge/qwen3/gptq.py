#!/usr/bin/env python3
"""GPTQ for Qwen3's layer matrices in export_blocks.py's int4 format (group-wise, 128 input rows per scale), with
plamo3_gptq.gptq_int4_group. Writes <out>/<layer>.npz with <key>_q (int8 codes [out, in], -8..7) and <key>_s (fp32
scales [in / 128, out]) for key in q, k, v, o, gate, up, down; export_blocks.py --qdir reads them.

  gptq.py CHECKPOINT OUT_DIR --text FILE [--text FILE ...] [--ncal 4096] [--chunk 256] [--layers 0-27] [--weights-dir AWQ_DIR]

Calibration inputs are the fp32 reference's activations (llm_reference) on the text, in independent chunks; each layer is
quantized on its own fp32 inputs. Don't calibrate on the prompts you evaluate with.
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "axera"))

import llm_reference as R  # noqa: E402
from plamo3_gptq import gptq_int4_group  # noqa: E402

KEYS = ("q", "k", "v", "o", "gate", "up", "down")


def layer_capture(m, i, h):
    """One causal Qwen3 layer over h [T, H] (positions 0..T-1). Returns (out, {matrix key: its input [T, in]})."""
    lw = m.layer_weights(i)
    T = h.shape[0]
    a = R.rmsnorm(h, lw["n1"], m.eps)
    cos, sin = m.rope_cos_sin(np.arange(T))
    q, k, v = m._qkv(lw, a, cos[:, None, :], sin[:, None, :])  # [T, heads, hd]
    g = m.nh // m.nkv
    q = q.transpose(1, 0, 2)
    k = np.repeat(k.transpose(1, 0, 2), g, axis=0)
    v = np.repeat(v.transpose(1, 0, 2), g, axis=0)
    s = q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(m.hd))
    s = s + np.triu(np.full((T, T), -np.inf, np.float32), 1)[None]
    att = (R.softmax(s) @ v).transpose(1, 0, 2).reshape(T, m.qdim)
    h1 = h + att @ lw["o"].T
    x = R.rmsnorm(h1, lw["n2"], m.eps)
    act = R.silu(x @ lw["gate"].T) * (x @ lw["up"].T)
    out = h1 + act @ lw["down"].T
    cap = {"q": a, "k": a, "v": a, "o": att, "gate": x, "up": x, "down": act}
    return out.astype(np.float32), cap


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
    ap.add_argument("--layers", default=None, help="first-last layer, default all")
    ap.add_argument(
        "--weights-dir",
        help="fp32 layer tensors replacing the checkpoint's (awq.py's output): GPTQ quantizes those",
    )
    a = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(a.checkpoint, "tokenizer.json"))
    ids = []
    for f in a.text:
        with open(f, encoding="utf-8") as fh:
            ids += tok.encode(fh.read()).ids
        if len(ids) >= a.ncal:
            break
    ids = ids[: a.ncal]
    chunks = [ids[i : i + a.chunk] for i in range(0, len(ids) - a.chunk + 1, a.chunk)]
    print(f"{len(chunks)} calibration chunks of {a.chunk} tokens", flush=True)
    m = R.Model.load(a.checkpoint, cache_bytes=1 << 30)
    if a.weights_dir:
        from export_blocks import override_weights

        override_weights(m, a.weights_dir)
    hs = [m.embed(c) for c in chunks]
    lo, hi = (0, m.L - 1) if a.layers is None else (int(x) for x in a.layers.split("-"))
    os.makedirs(a.out, exist_ok=True)
    for li in range(hi + 1):
        t = time.time()
        H, outs = {}, []
        for h in hs:
            out, cap = layer_capture(m, li, h)
            outs.append(out)
            if li >= lo:
                for k in (
                    "q",
                    "o",
                    "gate",
                    "down",
                ):  # q/k/v and gate/up share their inputs
                    x64 = cap[k].astype(np.float64)
                    H[k] = H.get(k, 0) + x64.T @ x64
        hs = outs
        if li < lo:
            continue
        lw = m.layer_weights(li)
        res = {}
        for k in KEYS:
            hk = {"k": "q", "v": "q", "up": "gate"}.get(k, k)
            res[k + "_q"], res[k + "_s"] = gptq_int4_group(lw[k], H[hk])
        np.savez(os.path.join(a.out, f"{li:02d}.npz"), **res)
        print(f"layer {li} in {time.time() - t:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
