"""Device check: the attention half with caches longer than on-chip memory (PLaMo 3's sliding window: 2048 positions),
the caches streamed from DDR one KV head at a time; against numpy and the compiler's blob of the same graph.

The program's input: a head part loaded on chip at the start (x, cos, sin, q x k^T's table, the mask when S > 1), then
the caches, left in DDR: k [4, C, 128] (after RoPE) and v transposed, [4, 128, C]. Its output as attn_layer_verify.py's.

Attention's products stream their "weights" (Program.stream()): q x k^T of KV head h loads the head's C cached k rows
into a weight buffer (double-buffered as a layer's chunks are), its table pointing at the step's k rows, then at those;
p x v loads the head's v^T rows ([128, C]) into a buffer of rows of S + C, from column S on, and the step's v goes into
columns 0 .. S - 1 by one on-chip transfer of 2-byte pieces (a transpose, as the compiler's own DMAs do). Everything
else is attn_layer_verify.attention()'s. With `per_head`, q x k^T, the mask, Softmax and p x v run head by head
(scores of one head on chip at a time).

With `layer`, the whole decoder layer (layer_verify.mlp() after the attention half).

With `chunk` (PLaMo 3's full-attention layers past 2048 positions: more keys than a weight buffer holds) q x k^T and
p x v go `chunk` keys at a time: each chunk's scores copied into their columns of the head's [R, L] scores, Softmax over
all L, then each chunk's columns of its output gathered packed (an on-chip transfer with a source stride) for p x v,
whose partial sums are added up (kv_slots.Keys: which slots a chunk streams; v is stored chunk by chunk).

Usage: NPU_COMPILER_SRC=... python attn_long_verify.py [S:L[h][l] ...]   (h: head by head, l: the whole layer; the NPU driver
       only; ../zenpu.py)
"""
import os
import sys
import tempfile

import attn_layer_verify as A
import attn_verify as AV
import chain_decode as C
import kv_slots as KS
import layer_program as LP
import layer_verify as LV
import mlp_verify as MLP
import nchain_retarget as NR
import numpy as np
import shave_task as ST

H, NH, NKV, G, HD = A.H, A.NH, A.NKV, A.G, A.HD
E = 2


def layout(S, Cn, chunk=None):
    """Offsets of our input's parts, the size of its head part (loaded on chip) and its whole size. With `chunk` the
    mask covers the first chunk's keys only (the block's own rows are in it)."""
    L = S + Cn
    at, offs = 0, {}
    parts = [("x", S * H * E), ("cos", S * HD * E), ("sin", S * HD * E), ("tk", NKV * L * 16)]
    parts += [("mask", G * S * (chunk or L) * E)] if S > 1 else []
    for name, size in parts + [("kc", NKV * Cn * HD * E), ("vtc", NKV * HD * Cn * E)]:
        if name == "kc":
            head = at
        offs[name] = at
        at += -(-size // A.ALIGN) * A.ALIGN
    return offs, head, at


def shaped(work, kern, S, L, chunk=None):
    """The kernels and templates of S rows and L keys a pass; with `chunk`, the products of `chunk` keys at a time, the
    mask's add of one chunk and the add of p x v's partial sums ("acc")."""
    R, Lc = G * S, chunk or L
    kern["rope"] = A.rope_kernel(work, S)
    kern["qk"], kern["pv"] = AV.product_template(work, R, HD, Lc), AV.product_template(work, R, Lc, HD)
    for name, (K, N_) in (("qk", (HD, Lc)), ("pv", (Lc, HD))):
        if (kern[name].R, kern[name].K, kern[name].N) != (R, K, N_):
            raise ValueError("the compiler's %s is not one task of [%d, %d] x [%d, %d] a head" % (name, R, K, K, N_))
    if S > 1:
        kern["mask"] = A.add_template(work, R, Lc)
    if chunk:
        kern["acc"] = A.add_template(work, R, HD)
    kern["add"] = MLP.add_task(work, S)


def program(skeleton, S, Cn, w, k, per_head=False, layer=False, chunk=None):
    """Our program (with `layer`, the whole decoder layer: the MLP half after it), the host's maker of q x k^T's table
    and the end of on-chip memory used. With `chunk` (head by head only) the L = S + Cn keys go `chunk` at a time
    (chunked_core()): for caches longer than a weight buffer holds, PLaMo 3's full-attention layers."""
    e, L, R = E, S + Cn, G * S
    offs, head, size = layout(S, Cn, chunk)
    p = LP.Program(skeleton, layouts)
    p.buffer("in", head, "input")
    for name in ("g_pre", "g_post", "g_q", "g_k"):
        p.buffer(name, len(w[name]) * e, "constant", w[name])
    if chunk:  # the weight buffers hold a chunk's k or v^T rows, or the layers' largest chunk of weights
        if not per_head:
            raise ValueError("chunks of keys go head by head")
        named = ("qkv", "o", "gu", "dh") if layer else ("qkv", "o")
        p.weights(max([LV.LB.Template(k[name], layouts).wbytes for name in named] + [HD * chunk * e]))
    else:
        p.weights(max(NR.weight_bytes(H, HD, 1), NR.weight_bytes(NH * HD, 128, 1), HD * L * e))
    rows = R if per_head else NKV * R  # the scores' rows on chip at a time
    for name, nbytes in (("xn", S * H * e), ("q", NH * S * HD * e), ("kn", NKV * S * HD * e), ("vn", NKV * S * HD * e),
                         ("qn", NH * S * HD * e), ("kn2", NKV * S * HD * e), ("kr", NKV * S * HD * e), ("s", rows * L * e),
                         ("pr", rows * L * e)):
        p.buffer(name, nbytes)
    if chunk:  # a chunk's scores (then a chunk of Softmax's output, packed); p x v's partial sum where x's norm was
        p.buffer("sc", R * chunk * e)
        if R * HD > S * H:
            raise ValueError("p x v's partial sum does not fit where x's norm was")
        p.alias("ot", "xn")
    # o where q's norm was (RoPE has read it), o's input where q was (every q x k^T has read it), o's output where x's
    # norm was, the last norm's where the scores were, h1 where Softmax's output was
    for name, other in (("o", "qn"), ("oc", "q"), ("op", "xn"), ("on", "s"), ("h1", "pr")):
        p.alias(name, other)
    if layer:  # the MLP's norm where x's was, its sums where the scores were; gate|up of its own
        if 4 * S * H * e > rows * L * e:
            raise ValueError("the MLP's sums do not fit where the scores were")
        for name in ("g_mpre", "g_mpost"):
            p.buffer(name, len(w[name]) * e, "constant", w[name])
        gu = 2 * S * LV.F * e
        if chunk and S * H * e + gu <= rows * L * e:  # long scores: gate|up where Softmax's output was, after h1
            p.alias("gu", "pr", -(-S * H * e // 0x800) * 0x800)
        else:
            p.buffer("gu", gu)
        p.alias("xn2", "xn")
        for i, name in enumerate(("p0", "p1", "sm", "mn")):
            p.alias(name, "s", i * S * H * e)
        p.alias("h2", "p0")
    bufs = {}

    def qk(hh, s_at):
        bufs["k", hh] = p.stream(k["qk"], (("q", hh * R * HD * e), ("in", offs["tk"] + hh * L * 16), ("s", s_at)),
                                 offs["kc"] + hh * Cn * HD * e, Cn * HD * e)

    def pv(hh, pr_at):
        buf = p.turn()  # the step's v, transposed, into the first S columns of the rows p x v reads
        p.copy([(("vn", hh * S * HD * e), (buf, 0), S * HD * e, ((HD, L * e), (S, e)))])
        bufs["v", hh] = p.stream(k["pv"], (("pr", pr_at), ("tp", hh * HD * 16), ("o", hh * R * HD * e)),
                                 offs["vtc"] + hh * HD * Cn * e, HD * Cn * e, S * e, (HD, L * e))

    def softmax(n_rows):
        p.shave([(k["softmax"], u, [(name, r0 * L * e, (L, n), None) for name in ("s", "pr")], ST.softmax_scalars(L, n))
                 for u, r0, n in A.tiles(n_rows)])

    keys = KS.Keys(S, L, chunk, HD)

    def chunked_core(p):
        """Head by head: q x k^T a chunk at a time into "sc", each chunk's scores copied into their columns of "s" (rows
        L apart; the block's causality added to chunk 0's); Softmax over all L; then p x v a chunk at a time: the
        chunk's columns of Softmax's output gathered packed into "sc", the chunk's v^T rows streamed, the partial sums
        added up in "o"."""
        nc = keys.nc
        for hh in range(NKV):
            for c in range(nc):
                first, n = keys.chunk_slots(c)
                bufs["k", hh, c] = p.stream(k["qk"], (("q", hh * R * HD * e), ("in", offs["tk"] + (hh * L + c * chunk) * 16), "sc"),
                                            offs["kc"] + (hh * Cn + first) * HD * e, n * HD * e)
                if c == 0 and S > 1:
                    p.add(k["mask"], "sc", ("in", offs["mask"]), "sc")
                p.copy([("sc", ("s", c * chunk * e), R * chunk * e, (R, L * e))])
            softmax(R)
            for c in range(nc):
                first, n = keys.chunk_slots(c)
                buf = p.turn()
                moves = [(("pr", c * chunk * e), "sc", R * chunk * e, ("src", R, L * e))]
                if c == 0:  # the step's v, transposed, into the first S columns of the rows p x v reads
                    moves.append((("vn", hh * S * HD * e), (buf, 0), S * HD * e, ((HD, chunk * e), (S, e))))
                p.copy(moves)
                out = ("o", hh * R * HD * e) if c == 0 else "ot"
                bufs["v", hh, c] = p.stream(k["pv"], ("sc", ("tp", (hh * nc + c) * HD * 16), out),
                                            offs["vtc"] + (hh * HD * Cn + HD * first) * e, HD * n * e, S * e if c == 0 else 0,
                                            (HD, chunk * e))
                if c:
                    p.add(k["acc"], ("o", hh * R * HD * e), "ot", ("o", hh * R * HD * e))

    def core(p):
        if chunk:
            chunked_core(p)
        elif per_head:
            for hh in range(NKV):
                qk(hh, 0)
                if S > 1:
                    p.add(k["mask"], "s", ("in", offs["mask"]), "s")
                softmax(R)
                pv(hh, 0)
        else:
            for hh in range(NKV):
                qk(hh, hh * R * L * e)
            if S > 1:
                for hh in range(NKV):
                    p.add(k["mask"], ("s", hh * R * L * e), ("in", offs["mask"]), ("s", hh * R * L * e))
            softmax(NKV * R)
            for hh in range(NKV):
                pv(hh, hh * R * L * e)

    A.attention(p, S, Cn, k, offs, "h1", core=core)
    if layer:
        LV.mlp(p, S, k, ("h1", 0))
    places = p.sp.places
    if chunk:
        tp = LP.TableTask.table([places[bufs["v", hh, c]] + d * chunk * e for hh in range(NKV) for c in range(keys.nc)
                                 for d in range(HD)])
    else:
        tp = LP.TableTask.table([places[bufs["v", hh]] + d * L * e for hh in range(NKV) for d in range(HD)])
    p.buffer("tp", len(tp), "constant", tp)
    p.store("h2" if layer else "h1", 0, S * H * e)
    p.store("kr", S * H * e, NKV * S * HD * e)
    p.store("vn", S * H * e + NKV * S * HD * e, NKV * S * HD * e)
    blob = p.build(S, (S, size // (S * e)), (S, H + 2 * NKV * HD))

    def row(hh, j):  # the on-chip address of key j of KV head hh
        if j < S:
            return places["kr"] + (hh * S + j) * HD * e
        if not chunk:
            return places[bufs["k", hh]] + (j - S) * HD * e
        c = j // chunk
        return places[bufs["k", hh, c]] + (j - c * chunk - (S if c == 0 else 0)) * HD * e

    def tk_table(bias):
        return LP.TableTask.table([row(hh, j) for hh in range(NKV) for j in range(L)], 1 / np.sqrt(HD), np.tile(bias, NKV))
    return blob, tk_table, p.sp.at


def inputs(rng, S, Cn, tk_table, used):
    """A step's inputs (x, cos, sin, kc, vc, mask [S, L]: `used` cache slots in use) and our program's input."""
    L = S + Cn
    x = (rng.standard_normal((S, H)) * 2).astype(np.float16)
    pos = np.arange(S)[:, None] + used
    inv = 1.0 / (10000 ** (np.arange(0, HD, 2) / HD))
    ang = np.concatenate([pos * inv, pos * inv], -1)
    cos, sin = np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)
    kc = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
    vc = rng.standard_normal((NKV, Cn, HD)).astype(np.float16)
    mask = np.zeros((S, L), np.float32)
    mask[:, S + used:] = -np.inf
    mask[:, :S][np.triu(np.ones((S, S), bool), 1)] = -np.inf
    offs, _, size = layout(S, Cn)
    raw = bytearray(size)
    for name, arr in (("x", x), ("cos", cos), ("sin", sin), ("kc", kc), ("vtc", vc.transpose(0, 2, 1))):
        b = np.ascontiguousarray(arr).tobytes()
        raw[offs[name]:offs[name] + len(b)] = b
    if S > 1:
        b = np.tile(np.maximum(mask, -65504), (G, 1)).astype(np.float16).tobytes()
        raw[offs["mask"]:offs["mask"] + len(b)] = b
        t = tk_table(np.zeros(L, np.float32))
    else:
        t = tk_table(mask[0])
    raw[offs["tk"]:offs["tk"] + len(t)] = t
    return (x, cos, sin, kc, vc, mask), np.frombuffer(bytes(raw), np.float16)


def main():
    work = tempfile.mkdtemp(prefix="attn_long_")
    rng = np.random.default_rng(17)
    skeleton, w, kern = A.setup(work, rng)
    cases = [(int(a.split(":")[0]), int(a.split(":")[1].rstrip("hl")), "h" in a.split(":")[1], "l" in a.split(":")[1]) for a in sys.argv[1:]]
    cases = cases or [(1, 2048, True, False), (4, 2048, True, False), (1, 2048, True, True), (4, 2048, True, True)]
    if any(c[3] for c in cases):
        LV.mlp_setup(work, rng, w, kern)
    for S, L, per_head, layer in cases:
        Cn = L - S
        shaped(work, kern, S, L)
        ours, tk_table, end = program(skeleton, S, Cn, w, kern, per_head, layer)
        theirs = open(A.compiler_graph(work, w, S, Cn, mlp=layer), "rb").read()
        (x, cos, sin, kc, vc, mask), xin = inputs(rng, S, Cn, tk_table, Cn - 7)
        ref = (LV.reference if layer else A.reference)(w, x, cos, sin, kc, vc, mask)
        try:
            y = MLP.zenpu.infer_tool(ours, xin, timeout=20)[0].astype(np.float32)
        except MLP.zenpu.ZeError as err:
            sys.exit("S %d L %d: DEVICE ERROR in our blob: %s" % (S, L, err))
        theirs_in = [x, cos, sin, kc, vc, np.maximum(mask, -65504).astype(np.float16)]
        z = MLP.zenpu.infer_tool(theirs, *theirs_in)
        ours_out = [y[:S * H].reshape(S, H), y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD), y[S * H + NKV * S * HD:].reshape(NKV, S, HD)]
        rel = lambda a, r: np.abs(a.astype(np.float32) - r).max() / np.abs(r).max()  # noqa: E731
        errs = ["%s %.5f / %.5f" % (n, rel(a, r), rel(b.reshape(r.shape), r)) for n, a, b, r in zip(("h2" if layer else "h1", "k", "v"), ours_out, z, ref)]
        t = AV.timed([(ours, [xin]), (theirs, theirs_in)])
        print("%s S %2d C %4d%s (on chip to 0x%x): relative error ours / compiler's: %s | %.3f ms, compiler's %.3f ms" % (
            "layer" if layer else "attention", S, Cn, " per head" if per_head else "", end, ", ".join(errs), *t), flush=True)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
