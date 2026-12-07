"""Device check with PLaMo 3's own weights: one decode step of a real decoder layer (attn_long_verify.program(layer=True):
the 2048-slot caches streamed from DDR, head by head) on a real hidden state and real caches, against the fp32 model
(axera/plamo3_reference.py), numpy on the same int8 weights, and the compiler's blob of the same int8 graph.

The reference runs a sequence of T + 1 tokens through layers 0 .. i; layer i's input row T is the step's x, its
post-RoPE keys and values of positions 0 .. T - 1 the caches (slots T .. C - 1 masked), its output row T and position
T's k and v what the step must give. Weights: per-output-column symmetric int8 (as plamo3_onnx._qconst), fp16 scales;
the norms' gains with the model's offsets (1, 1/5, 1/5^1.5) added; RoPE tables of the layer's kind (every 8th layer full
attention: YaRN frequencies, tables scaled by its attention factor).

Usage: NPU_COMPILER_SRC=... python real_layer_verify.py CHECKPOINT [--layers 0 7] [--prefix 100]   (the NPU driver only)
"""
import argparse
import os
import sys
import tempfile

import attn_layer_verify as A
import attn_long_verify as AL
import chain_decode as C
import layer_verify as LV
import mlp_verify as MLP
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "axera"))
import plamo3_reference as R  # noqa: E402

H, NH, NKV, HD = A.H, A.NH, A.NKV, A.HD
L, S = 2048, 1


def int8_columns(B):
    """[K, N] -> int8 [K, N] and fp16 scales [N] (symmetric, per column)."""
    s = np.abs(B).max(axis=0) / 127.0
    s[s == 0] = 1.0
    s = s.astype(np.float16)
    return np.clip(np.round(B / s.astype(np.float32)), -127, 127).astype(np.int8), s


def layer_weights(model, i):
    p = "model.layers.layers.%d." % i
    w = {}
    for name, key in (("qkv", "mixer.qkv_proj.weight"), ("o", "mixer.o_proj.weight"), ("gu", "mlp.gate_up_proj.weight"),
                      ("d", "mlp.down_proj.weight")):
        w["W" + name], w["s" + name] = int8_columns(model.w(p + key).T)
    w.update(gains(model, i))
    return w


def gains(model, i):
    """The layer's norm gains, the model's offsets added, fp16."""
    p = "model.layers.layers.%d." % i
    w = {}
    for name, key, offset in (("g_pre", "pre_mixer_norm", 1.0), ("g_post", "post_mixer_norm", 1 / 5), ("g_q", "mixer.q_norm", 1.0),
                              ("g_k", "mixer.k_norm", 1.0), ("g_mpre", "pre_mlp_norm", 1.0), ("g_mpost", "post_mlp_norm", 1 / 5 ** 1.5)):
        w[name] = (offset + model.w(p + key + ".weight")).astype(np.float16)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 7])
    ap.add_argument("--prefix", type=int, default=100)
    a = ap.parse_args()
    T, Cn = a.prefix, L - S
    work = tempfile.mkdtemp(prefix="real_layer_")
    rng = np.random.default_rng(19)
    skeleton, _, kern = A.setup(work, rng)
    LV.mlp_setup(work, rng, {}, kern)
    AL.shaped(work, kern, S, L)
    model = R.Plamo3Reference.from_checkpoint(a.checkpoint)
    ids = rng.integers(1000, 100000, T + 1)
    h = model.w("model.embed_tokens.weight")[ids].astype(np.float32)
    model._cache.clear()
    q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731
    for i in range(max(a.layers) + 1):
        cap = {}
        out = model.layer(i, h, cap)
        if i in a.layers:
            w = layer_weights(model, i)
            Fh = LV.F // 2
            kern.update(q_qkv=q(w["Wqkv"], w["sqkv"]), q_o=q(w["Wo"], w["so"]), q_gu=q(w["Wgu"], w["sgu"]),
                        q_d0=q(w["Wd"][:Fh], w["sd"]), q_d1=q(w["Wd"][Fh:], w["sd"]))
            ours, tk_table, end = AL.program(skeleton, S, Cn, w, kern, per_head=True, layer=True)
            full = (i + 1) % model.pattern == 0
            inv, conc = (model.inv_full, model.conc) if full else (model.inv_local, 1.0)
            ang = np.concatenate([T * inv, T * inv])[None]
            cos, sin = (np.cos(ang) * conc).astype(np.float16), (np.sin(ang) * conc).astype(np.float16)
            x = h[T:T + 1].astype(np.float16)
            kc, vc = np.zeros((NKV, Cn, HD), np.float16), np.zeros((NKV, Cn, HD), np.float16)
            kc[:, :T], vc[:, :T] = cap["k"][:, :T], cap["v"][:, :T]
            mask = np.zeros((S, L), np.float32)
            mask[:, S + T:] = -np.inf
            offs, _, size = AL.layout(S, Cn)
            raw = bytearray(size)
            for name, arr in (("x", x), ("cos", cos), ("sin", sin), ("kc", kc), ("vtc", vc.transpose(0, 2, 1)), ("tk", None)):
                b = tk_table(mask[0]) if arr is None else np.ascontiguousarray(arr).tobytes()
                raw[offs[name]:offs[name] + len(b)] = b
            xin = np.frombuffer(bytes(raw), np.float16)
            theirs = open(A.compiler_graph(work, w, S, Cn, mlp=True), "rb").read()
            theirs_in = [x, cos, sin, kc, vc, np.maximum(mask, -65504).astype(np.float16)]
            try:
                y = MLP.zenpu.infer_tool(ours, xin, timeout=20)[0].astype(np.float32)
            except MLP.zenpu.ZeError as err:
                sys.exit("layer %d: DEVICE ERROR in our blob: %s" % (i, err))
            z = MLP.zenpu.infer_tool(theirs, *theirs_in)
            model_out = (out[T:T + 1], cap["k"][:, T:T + 1], cap["v"][:, T:T + 1])
            int8_out = LV.reference(w, x, cos, sin, kc, vc, mask)
            got = (y[:H].reshape(1, H), y[H:H + NKV * HD].reshape(NKV, 1, HD), y[H + NKV * HD:].reshape(NKV, 1, HD))
            rel = lambda u, r: np.abs(u.astype(np.float32).reshape(r.shape) - r).max() / np.abs(r).max()  # noqa: E731
            t = A.AV.timed([(ours, [xin]), (theirs, theirs_in)])
            print("layer %2d (%s, |x| max %.1f, |h2| max %.1f):" % (i, "full" if full else "window", np.abs(x).max(), np.abs(out[T]).max()))
            for n, g, zz, mr, qr in zip(("h2", "k", "v"), got, z, model_out, int8_out):
                print("   %-2s relative error against the fp32 model ours %.5f, compiler's %.5f | against int8 numpy ours %.5f, "
                      "compiler's %.5f" % (n, rel(g, mr), rel(zz, mr), rel(g, qr), rel(zz, qr)))
            print("   %.3f ms, compiler's %.3f ms (on chip to 0x%x)" % (*t, end), flush=True)
        h = out
        model._cache.clear()


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
