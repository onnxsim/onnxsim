"""Device check: a whole PLaMo 3 decoder layer as one program of ours (layer_program.Program), against numpy and the
compiler's blob of the same graph (error and interleaved timing).

    h1 = x + RMSNorm(attention(RMSNorm(x)))            (attn_layer_verify.attention())
    h2 = h1 + RMSNorm(down(SwiGLU(gate/up(RMSNorm(h1)))))   (F = 10240: down's K cut in two by hand, mlp_verify.py)

Input and output as attn_layer_verify.py's (the output h2 in place of h1). On-chip memory at 16 tokens does not hold both
halves' buffers side by side, so they share one arena: the attention half's buffers, then (once the step's k and v are
written out) the MLP's gate|up (2 S F fp16). h1 goes over x in the input, the MLP's norm over the k cache (both read
for the last time by then), and the MLP's partial sums, their sum, its norm and h2 where the ups were (read by the
SwiGLU product).

Usage: NPU_COMPILER_SRC=... python layer_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile

import attn_layer_verify as A
import chain_decode as C
import layer_program as LP
import linear_block as LB
import mlp_verify as MLP
import numpy as np

H, NH, NKV, G, HD, L, F = A.H, A.NH, A.NKV, A.G, A.HD, A.L, 10240
E = 2


def reference(w, x, cos, sin, kc, vc, mask):
    """numpy, fp32: (h2 [S, H], k, v)."""
    h1, k, v = A.reference(w, x, cos, sin, kc, vc, mask)
    gu = A.rms(h1, w["g_mpre"]) @ (w["Wgu"].astype(np.float32) * w["sgu"].astype(np.float32))
    a, b = gu[:, :F], gu[:, F:]
    mo = (a / (1 + np.exp(-a)) * b) @ (w["Wd"].astype(np.float32) * w["sd"].astype(np.float32))
    return h1 + A.rms(mo, w["g_mpost"]), k, v


def arena_parts(S, Cn):
    """Offsets in the arena of the attention half's buffers, and the arena's size (the larger of theirs and gate|up)."""
    R, at, offs = G * S, 0, {}
    for name, nbytes in (("xn", S * H * E), ("q", NH * S * HD * E), ("kn", NKV * S * HD * E), ("vn", NKV * S * HD * E),
                         ("qn", NH * S * HD * E), ("kn2", NKV * S * HD * E), ("kr", NKV * S * HD * E), ("vt", NKV * HD * L * E),
                         ("s", NKV * R * L * E)):
        offs[name] = at
        at += -(-nbytes // 0x800) * 0x800
    return offs, max(at, 2 * S * F * E)


def mlp(p, S, k, h1):
    """The MLP half's items, on buffers already placed: the constants g_mpre, g_mpost, and xn2 [S, H], gu [2 S F], p0, p1,
    sm, mn, h2 [S, H]; `h1` (name, offset) the attention half's output; h2 = h1 + RMSNorm(MLP(RMSNorm(h1)))."""
    Fh = F // 2
    p.shave([(k["rms"], u, [(h1[0], h1[1] + r0 * H * E, (H, n), None), ("g_mpre", 0, (H, 1), None), ("xn2", r0 * H * E, (H, n), None)], None)
             for u, r0, n in A.tiles(S)])

    def gu_dst(col):  # the gates, then the ups, each as two packed halves of F / 2 columns
        region, cc = (0 if col < F else S * F * E), col % F
        return "gu", region + (cc // Fh) * S * Fh * E + (cc % Fh) * E, Fh * E
    p.linear(k["gu"], k["q_gu"], "xn2", gu_dst)
    n = S * F // 2
    cuts = [(u * n * E, (n,)) for u in range(2)]
    p.shave([(k["swish"], u, [("gu", off, dims, None), ("gu", off, dims, None)], None) for u, (off, dims) in enumerate(cuts)])
    p.shave([(k["mul"], u, [("gu", off, dims, None), ("gu", S * F * E + off, dims, None), ("gu", off, dims, None)], None)
             for u, (off, dims) in enumerate(cuts)])
    p.linear(k["dh"], k["q_d0"], ("gu", 0), lambda col: ("p0", col * E, H * E))
    p.linear(k["dh"], k["q_d1"], ("gu", S * Fh * E), lambda col: ("p1", col * E, H * E))
    p.add(k["add"], "p0", "p1", "sm")
    p.shave([(k["rms"], u, [("sm", r0 * H * E, (H, n_), None), ("g_mpost", 0, (H, 1), None), ("mn", r0 * H * E, (H, n_), None)], None)
             for u, r0, n_ in A.tiles(S)])
    p.add(k["add"], h1, "mn", "h2")


def program(skeleton, S, Cn, w, k):
    offs, size = A.layout(S, Cn)
    p = LP.Program(skeleton, A.layouts)
    p.buffer("in", size, "input")
    for name in ("g_pre", "g_post", "g_q", "g_k", "g_mpre", "g_mpost"):
        p.buffer(name, len(w[name]) * E, "constant", w[name])
    p.buffer("eye", HD * HD * E, "constant", np.eye(HD, dtype=np.float16))
    parts, nbytes = arena_parts(S, Cn)
    p.buffer("arena", nbytes)
    for name, off in parts.items():
        p.alias(name, "arena", off)
    tk_table = A.tables(p, S, Cn, offs)
    for name, other in (("pr", "qn"), ("o", "s"), ("oc", "q"), ("op", "xn"), ("on", "vt")):
        p.alias(name, other)
    if S * H > NKV * HD * L:
        raise ValueError("the last norm's output does not fit where v^T was")
    # the MLP half: gate|up over the whole arena, its norm over the k cache, the sums where the ups were
    if Cn * NKV * HD < S * H:
        raise ValueError("the MLP's norm does not fit where the k cache was")
    p.alias("xn2", "in", offs["kc"])
    p.alias("gu", "arena")
    ups = S * F * E
    for i, name in enumerate(("p0", "p1", "sm", "mn")):
        p.alias(name, "arena", ups + i * S * H * E)
    p.alias("h2", "p0")
    h1 = ("in", offs["x"])

    A.attention(p, S, Cn, k, offs, h1)
    p.store("kr", S * H * E, NKV * S * HD * E)  # before gate|up writes over them
    p.store("vn", S * H * E + NKV * S * HD * E, NKV * S * HD * E)

    mlp(p, S, k, h1)
    p.store("h2", 0, S * H * E)
    blob = p.build(S, (S, size // (S * E)), (S, H + 2 * NKV * HD))
    return blob, tk_table, p.sp.at


def mlp_setup(work, rng, w, kern):
    """Random MLP weights into `w`, its templates and kernels into `kern`."""
    w.update(Wgu=rng.integers(-127, 128, (H, 2 * F)).astype(np.int8), sgu=(rng.uniform(0.5, 1.5, 2 * F) / np.sqrt(H) / 64).astype(np.float16),
             Wd=rng.integers(-127, 128, (F, H)).astype(np.int8), sd=(rng.uniform(0.5, 1.5, H) / np.sqrt(F) / 64).astype(np.float16),
             g_mpre=rng.uniform(0.5, 1.5, H).astype(np.float16), g_mpost=rng.uniform(0.5, 1.5, H).astype(np.float16))
    q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731
    Fh = F // 2
    kern.update(q_gu=q(w["Wgu"], w["sgu"]), q_d0=q(w["Wd"][:Fh], w["sd"]), q_d1=q(w["Wd"][Fh:], w["sd"]),
                gu=MLP.linear_template(work, 4, H, LB.chunk(H, 2 * F), rng), dh=MLP.linear_template(work, 4, Fh, LB.chunk(Fh, H), rng))
    kern["swish"], kern["mul"] = MLP.swiglu_kernels(work)


def main():
    work = tempfile.mkdtemp(prefix="layer_")
    rng = np.random.default_rng(13)
    skeleton, w, kern = A.setup(work, rng)
    mlp_setup(work, rng, w, kern)
    for S in (1, 4, 16):
        Cn = L - S
        A.shaped(work, kern, S)
        ours, tk_table, end = program(skeleton, S, Cn, w, kern)
        theirs = open(A.compiler_graph(work, w, S, Cn, mlp=True), "rb").read()
        (x, cos, sin, kc, vc, mask), xin = A.inputs(rng, S, tk_table)
        ref = reference(w, x, cos, sin, kc, vc, mask)
        try:
            y = MLP.zenpu.infer_tool(ours, xin, timeout=20)[0].astype(np.float32)
        except MLP.zenpu.ZeError as err:
            sys.exit("S %d: DEVICE ERROR in our blob: %s" % (S, err))
        theirs_in = [x, cos, sin, kc, vc, np.maximum(mask, -65504).astype(np.float16)]
        z = MLP.zenpu.infer_tool(theirs, *theirs_in)
        ours_out = [y[:S * H].reshape(S, H), y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD), y[S * H + NKV * S * HD:].reshape(NKV, S, HD)]
        rel = lambda a, r: np.abs(a.astype(np.float32) - r).max() / np.abs(r).max()  # noqa: E731
        errs = ["%s %.5f / %.5f" % (n, rel(a, r), rel(b.reshape(r.shape), r)) for n, a, b, r in zip(("h2", "k", "v"), ours_out, z, ref)]
        t = A.AV.timed([(ours, [xin]), (theirs, theirs_in)])
        print("S %2d C %3d (on chip to 0x%x): relative error ours / compiler's: %s | %.3f ms, compiler's %.3f ms" % (
            S, Cn, end, ", ".join(errs), *t), flush=True)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
