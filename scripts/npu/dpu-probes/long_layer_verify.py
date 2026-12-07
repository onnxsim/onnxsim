"""Device check: a decoder layer of each of PLaMo 3's kinds at positions past its 2048-position window, built and fed as
plamo_decode.py does (random weights, attn_layer_verify.setup()), against numpy (layer_verify.reference over the keys
each row sees).

- A sliding-window layer: kv_slots.window_keys(S) keys a pass (2064 at S = 4: 2060 slots, a ring), the positions before
  the pass written slot = position mod 2060 (the ring has wrapped), the table bias opening the 2047 positions before the
  pass's first row and the mask closing, for row r, the r oldest of them.
- A full-attention layer: --context keys a pass in chunks of --chunk (attn_long_verify.program(chunk=...)), slot =
  position, every position before the pass open.

The cached k and v are random (each slot its own), x random; RoPE tables of the pass's positions.

Usage: NPU_COMPILER_SRC=... python long_layer_verify.py [--rows 4] [--at 3000 4000] [--context 4096] [--chunk 1024]
"""
import argparse
import os
import sys
import tempfile

import attn_layer_verify as A
import attn_long_verify as AL
import chain_decode as C
import kv_slots as KS
import layer_verify as LV
import mlp_verify as MLP
import numpy as np

H, NKV, HD, G = A.H, A.NKV, A.HD, A.G


def inputs(rng, S, keys, sl, p, tk_table, chunk):
    """(x, cos, sin, kc, vc [slot order], mask [S, L] each row's keys) and our program's input for the pass at p."""
    Cn = keys.Cn
    x = (rng.standard_normal((S, H)) * 2).astype(np.float16)
    pos = np.arange(S)[:, None] + p
    inv = 1.0 / (10000 ** (np.arange(0, HD, 2) / HD))
    ang = np.concatenate([pos * inv, pos * inv], -1)
    cos, sin = np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)
    kc = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
    vc = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
    offs, _, size = AL.layout(S, Cn, chunk)
    raw = np.zeros(size, np.uint8)

    def put(name, arr):
        b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        raw[offs[name]:offs[name] + len(b)] = b
    vtc = np.zeros((NKV, HD * Cn), np.float16)
    vtc[:, keys.v_offsets(np.arange(Cn))] = vc.transpose(0, 2, 1)
    for name, arr in (("x", x), ("cos", cos), ("sin", sin), ("kc", kc), ("vtc", vtc)):
        put(name, arr)
    bias = np.concatenate([np.zeros(S, np.float32), sl.bias(p)])
    put("tk", np.frombuffer(tk_table(bias), np.uint8))
    if S > 1:
        m = np.zeros((S, keys.chunk), np.float16)
        m[:, :S][np.triu(np.ones((S, S), bool), 1)] = KS.FP16_MASK
        row = sl.row_mask(p)
        if row is not None:
            m[:, S:] = row
        put("mask", np.tile(m, (G, 1)))
    return (x, cos, sin, kc, vc, sl.mask(p)), raw.view(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--at", type=int, nargs="+", default=[3000, 4000], help="the pass's first position (sliding, full)")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--kinds", nargs="+", default=["window", "full"])
    ap.add_argument("--compiler", action="store_true", help="also the compiler's blob of the same graph")
    a = ap.parse_args()
    S = a.rows
    work = tempfile.mkdtemp(prefix="long_layer_")
    rng = np.random.default_rng(23)
    skeleton, w, kern = A.setup(work, rng)
    LV.mlp_setup(work, rng, w, kern)
    for kind, p in zip(a.kinds, a.at if len(a.at) > 1 else a.at * 2):
        L, chunk = (KS.window_keys(S), None) if kind == "window" else (a.context, a.chunk)
        k = dict(kern)
        AL.shaped(work, k, S, L, chunk)
        keys = KS.Keys(S, L, chunk, HD)
        sl = KS.Slots(S, keys.Cn, KS.WINDOW if kind == "window" else None)
        sl.write(0, p)  # every position before the pass (a ring keeps the latest)
        ours, tk_table, end = AL.program(skeleton, S, keys.Cn, w, k, per_head=True, layer=True, chunk=chunk)
        (x, cos, sin, kc, vc, mask), xin = inputs(rng, S, keys, sl, p, tk_table, chunk)
        ref = LV.reference(w, x, cos, sin, kc, vc, mask)
        try:
            y = MLP.zenpu.infer_tool(ours, xin, timeout=20)[0].astype(np.float32)
        except MLP.zenpu.ZeError as err:
            sys.exit("%s: DEVICE ERROR in our blob: %s" % (kind, err))
        got = [y[:S * H].reshape(S, H), y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD), y[S * H + NKV * S * HD:].reshape(NKV, S, HD)]
        rel = lambda u, r: np.abs(u.reshape(r.shape) - r).max() / np.abs(r).max()  # noqa: E731
        seen = (mask == 0).sum(1)
        runs = [(ours, [xin])]
        if a.compiler:  # the compiler's blob of the same graph: the caches in slot order, the whole mask as an input
            theirs = open(A.compiler_graph(work, w, S, keys.Cn, mlp=True), "rb").read()
            theirs_in = [x, cos, sin, kc, vc, np.maximum(mask, -65504).astype(np.float16)]
            z = MLP.zenpu.infer_tool(theirs, *theirs_in)
            runs.append((theirs, theirs_in))
        t = A.AV.timed(runs)
        print("%-6s S %d, %d keys (chunk %s), positions %d..%d, keys a row sees %s (on chip to 0x%x): relative error h2 %.5f, "
              "k %.5f, v %.5f | %.3f ms" % (kind, S, L, chunk, p, p + S - 1, seen.tolist(), end,
                                            *(rel(u, r) for u, r in zip(got, ref)), t[0]), flush=True)
        if a.compiler:
            print("       compiler's: h2 %.5f, k %.5f, v %.5f | %.3f ms; ours against the compiler's: h2 %.5f" % (
                *(rel(u, r) for u, r in zip(z, ref)), t[1], rel(got[0], z[0].astype(np.float32).reshape(S, H))), flush=True)
        if kind == "window":  # the window's mask matters: numpy with every written slot open to every row is far off
            open_all = np.where(np.tile(sl.pos, (S, 1)) >= 0, 0.0, -np.inf)
            wrong = LV.reference(w, x, cos, sin, kc, vc, np.concatenate([mask[:, :S], open_all], 1))
            print("       (h2 against numpy without the window: %.5f)" % rel(got[0], wrong[0]), flush=True)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
