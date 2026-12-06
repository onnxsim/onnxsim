"""Quantized ResNet-50 as run on the Metis by the hand-written AxScript programs: spec, parameters and a
bit-exact numpy reference. No SDK import, so tinygrad (r50_tg.py) and the device runner (r50_metis.py)
share one definition.

Arithmetic (mirrors the DPU): every conv accumulates exactly in int32; the epilogue is
  v = rf18(acc); v = rf18(v * rf18(m)); v = rf18(v + rf18(b)); [relu]; -> round-half-even, clip int8
  (or -> float16 for the residual branch), where rf18 rounds a float32 to 10 mantissa bits (ties to even).
The residual add is rf18(identity + branch) -> round/clip int8 (the clip at -128 is its relu, see OFFSET).

OFFSET scheme: a post-relu tensor that only feeds 1x1 convs (or the residual add) is stored as v - 128, so
the int8 clip at -128 is the relu and costs no DPU op; the +128 folds into each consumer's bias
(+128 * m * sum(w)). 1x1 convs have no padding, so this is exact. The 3x3 convs' input (conv a's output)
keeps real zeros for the padding.

Stem: the 7x7/s2 conv runs on an "unpacked" tensor (N, 231, 256, 4): the image at offset 5, channel 3 =
127 on the first two rows/columns (a border indicator whose weight is -127 on the first two kernel
rows/columns). Output (113 x 113): row/col 0 is driven far negative -> clips to -128 (= 0 after the
offset), the maxpool's zero padding; output o > 0 is the real stem output o - 1. The maxpool (3x3 s2) then
needs no padding. On the device the unpacked tensor is viewed as (231, 16, 64): 16 pixels x 4 channels
per PWORD (swICR).

Fused residual (fuse = the layers it applies to, e.g. ("l1", "l2")): conv c and the residual add are one op ('convres'). The identity enters the
MVM as extra reduction rows whose weight is a diagonal K*I with K = 1/m per output channel (split into
tiles of <= 127), so acc' = acc + K*identity and the usual epilogue gives m*acc + identity + b directly in
int8: no float16 branch and no separate add pass. m is calibrated as usual, then snapped to 1/K.

Fully-connected: a 1x1 conv 2048 -> 1024 (1000 real) on all 7x7 positions, then the 7x7 average pool,
whose float32 output is the logits.
"""
import os, re

import numpy as np

# ----------------------------------------------------------------------------- spec
def spec(fuse=()):
    """[('conv', name, src, cin, cout, k, stride), ('maxpool', name, src), ('add', name, branch, identity),
    ('convres', name, src, identity, cin, cout, weight_name), ('pool', name, src)] for the whole network."""
    ops = [("conv", "stem", "x", 4, 64, 7, 2), ("maxpool", "mp", "stem")]
    cur = "mp"
    for prefix, cin, mid, cout, n, stride in (("l1", 64, 64, 256, 3, 1), ("l2", 256, 128, 512, 4, 2),
                                             ("l3", 512, 256, 1024, 6, 2), ("l4", 1024, 512, 2048, 3, 2)):
        for i in range(n):
            s = stride if i == 0 else 1
            ci = cin if i == 0 else cout
            p = f"{prefix}_{i}"
            if i == 0:  # downsample first, so the (large) block input dies after conv a
                ops.append(("conv", p + "d", cur, ci, cout, 1, s))
                idn = p + "d"
            else:
                idn = cur
            ops.append(("conv", p + "a", cur, ci, mid, 1, 1))
            ops.append(("conv", p + "b", p + "a", mid, mid, 3, s))
            if prefix in fuse:
                ops.append(("convres", p + "o", p + "b", idn, mid, cout, p + "c"))
            else:
                ops.append(("conv", p + "c", p + "b", mid, cout, 1, 1))
                ops.append(("add", p + "o", p + "c", idn))
            cur = p + "o"
    ops.append(("conv", "fc", cur, 2048, 1024, 1, 1))
    ops.append(("pool", "pool", "fc"))
    return ops


STAGE_A_END = "l2_3o"  # stage A = stem .. layer2 (batch 1); stage B = layer3 .. pool (batched)


def split(ops):
    i = next(j for j, op in enumerate(ops) if op[1] == STAGE_A_END) + 1
    return ops[:i], ops[i:]


def epi(name, fuse=()):
    """-> (relu_op, f16_out, in_offset, sub128) for conv `name` (see OFFSET in the module doc)."""
    if name == "stem":
        return False, False, False, True
    if name == "fc":
        return False, False, True, False
    kind = name[-1]
    if kind == "a":  # feeds the padded 3x3: real zeros needed, unless the 3x3 pads with -128 (PADNEG)
        return (False, False, True, True) if "padneg" in fuse else (True, False, True, False)
    if kind == "b":  # feeds 1x1 c: offset output
        return False, False, "padneg" in fuse, True
    if kind == "c":  # block 0's identity is the (signed) d output: the add needs the -128 here
        return False, name[:2] not in fuse, True, re.fullmatch(r"l\d_0c", name) is not None
    return False, False, True, False  # d


def conv_pad(name, k):
    return 0 if name in ("stem", "fc") else k // 2


def mvm_bias(name, fuse=()):
    """MVMBIAS ("mvmbias" in fuse): the 1x1 convs of fused layers (a, d, c) add their bias in the MVM, as one
    extra reduction row of constant -128 input whose weights sum to R, so the DPU chain is a single mul."""
    # not l1_0a / l1_0d: their input (the maxpool output) is one channel block, and a -128 row predicated
    # on a 1-block input reads data instead on the device (bias_test2.py H 1 OB)
    # MVMBIAS_ALL ("mvmbias_all"): every 1x1 conv (layer3/4 and fc too), not only the fused layers'
    # l1_0a / l1_0d only with "mp2" (the device copies the 1-block maxpool output into a 2-block buffer)
    return ("mvmbias" in fuse and (name[:2] in fuse or "mvmbias_all" in fuse) and name[-1] in "adc"
            and (name not in ("l1_0a", "l1_0d") or "mp2" in fuse))


def bias_rows(m, b):
    """-> R (int64 per channel): acc - 128 * R stands for acc + b / m (b/m rounded to a multiple of 128)."""
    r = np.rint(-b.astype(np.float64) / (rf18(m).astype(np.float64) * 128)).astype(np.int64)
    assert np.abs(r).max() <= 64 * 126, f"bias row out of range {np.abs(r).max()}"
    return r


def epilogue(name, acc, m, b, fuse=()):
    relu, f16, _, _ = epi(name, fuse)
    if name == "stem" and "stembias" in fuse:  # the bias is already in acc (stem_bias_taps)
        return round_clip(rf18(rf18(acc.astype(np.float32)) * rf18(m)))
    if mvm_bias(name, fuse):
        v = rf18((acc - 128 * bias_rows(m, b)).astype(np.float32))
        v = rf18(v * rf18(m))
        return v.astype(np.float16) if f16 else round_clip(v)
    return conv_epilogue(acc, m, b, relu, f16)


def pad_value(fuse=()):
    """PADNEG ("padneg" in fuse): conv a's output is offset-stored too, so the 3x3 pads with -128 (= 0)."""
    return -128 if "padneg" in fuse else 0


# ----------------------------------------------------------------------------- arithmetic
def rf18(x):
    """float32 -> float18 (10 mantissa bits), round half to even, kept as float32 (== emu.rf18)."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0xFFF + ((u >> 13) & 1)) & ~np.uint64(0x1FFF)
    return u.astype(np.uint32).view(np.float32)


def round_clip(v):
    return np.clip(np.round(v), -128, 127).astype(np.int8)


def conv_int(x, w, stride, pad, pad_val=0):
    """x (N,H,W,Ci) int, w (Co,Ci,kh,kw) int -> int64 accumulator (N,OH,OW,Co)."""
    kh, kw = w.shape[-2:]
    xp = np.pad(x.astype(np.int64), ((0, 0), (pad, pad), (pad, pad), (0, 0)), constant_values=pad_val)
    oh = (x.shape[1] + 2 * pad - kh) // stride + 1
    ow = (x.shape[2] + 2 * pad - kw) // stride + 1
    acc = np.zeros((x.shape[0], oh, ow, w.shape[0]), np.int64)
    wk = w.astype(np.int64)
    for ky in range(kh):
        for kx in range(kw):
            acc += xp[:, ky:ky + stride * oh:stride, kx:kx + stride * ow:stride, :] @ wk[:, :, ky, kx].T
    return acc


def conv_epilogue(acc, m, b, relu, f16):
    v = rf18(acc.astype(np.float32))
    v = rf18(v * rf18(m))
    v = rf18(v + rf18(b))
    if relu:
        v = np.maximum(v, 0)
    return v.astype(np.float16) if f16 else round_clip(v)


def add_epilogue(identity, branch):
    return round_clip(rf18(identity.astype(np.float32) + branch.astype(np.float32)))


def res_k(m):
    """K = 1/m per channel (m was snapped to 1/K); -> (n_tiles, K split into n tiles of <= 127)."""
    k = np.round(1.0 / m.astype(np.float64)).astype(np.int64)
    n = int(np.ceil(k.max() / 127))
    parts = np.stack([(k + i) // n for i in range(n)])  # sums to k, each <= ceil(k/n) <= 127
    return n, parts


def maxpool(x):
    oh, ow = (x.shape[1] - 3) // 2 + 1, (x.shape[2] - 3) // 2 + 1
    out = np.full((x.shape[0], oh, ow, x.shape[3]), -128, np.int16)
    for ky in range(3):
        for kx in range(3):
            out = np.maximum(out, x[:, ky:ky + 2 * oh:2, kx:kx + 2 * ow:2, :])
    return out.astype(np.int8)


def avgpool(x):
    """DWPU sums the window exactly; the DPU scales by rf18(1/area): float32 logits."""
    s = x.astype(np.int64).sum(axis=(1, 2), keepdims=True)
    return rf18(rf18(s.astype(np.float32)) * rf18(1.0 / (x.shape[1] * x.shape[2])))


# ----------------------------------------------------------------------------- stem layout
SW_ROWS, SW_COLS = 231, 16


STEM_C0 = 32  # STEMBIAS: channel 3 off the border


def stem_c0(fuse=()):
    return STEM_C0 if "stembias" in fuse else 0


def stem_unpacked(img, fuse=()):
    """(N,224,224,3) int8 -> (N,231,256,4) int8 (see the module doc). STEMBIAS ("stembias" in fuse): channel 3
    is STEM_C0 everywhere except the 127 border, and the stem's free (non-border) channel-3 taps carry the bias
    (stem_bias_taps), so the stem's DPU chain is one mul."""
    u = np.zeros((img.shape[0], SW_ROWS, SW_COLS * 16, 4), np.int8)
    u[:, 5:229, 5:229, :3] = img
    u[:, :, :, 3] = stem_c0(fuse)
    u[:, :2, :, 3] = 127
    u[:, :, :2, 3] = 127
    return u


def stem_weight(w7):
    """(64,3,7,7) -> (64,4,7,7) with the border indicator's weight."""
    w = np.zeros((64, 4, 7, 7), np.int8)
    w[:, :3] = w7
    w[:, 3, :2, :] = -127
    w[:, 3, :, :2] = -127
    return w


def stem_conv(img, w, fuse=()):
    return conv_int(stem_unpacked(img, fuse), w, 2, 0)[:, :113, :113]


def stem_bias_taps(w, m, b, c0=STEM_C0):
    """Set the 25 free channel-3 taps (kernel rows/cols 2..6) so that c0 * sum(w[:, 3]) ~ b / m: interior outputs
    then get the bias from the constant channel (resolution c0 accumulator units)."""
    w = w.copy()
    s = np.rint(b.astype(np.float64) / (rf18(m).astype(np.float64) * c0)).astype(np.int64)
    border = 24 * -127
    f = s - border  # sum the free taps must give
    assert np.abs(f).max() <= 25 * 127, f"stem bias out of range {np.abs(f).max()}"
    base = np.floor_divide(f, 25)
    rem = f - 25 * base
    taps = base[:, None] + (np.arange(25)[None, :] < rem[:, None])
    w[:, 3, 2:, 2:] = taps.reshape(-1, 5, 5).astype(np.int8)
    return w


# ----------------------------------------------------------------------------- params + reference
def make_params(n_cal=2, seed=0, fuse=()):
    """Random int8 weights; per-channel scales calibrated on random images so each conv's (real-valued)
    output spans ~+-64; random biases. Returns {name: (w, m, b)} with b already holding the OFFSET terms."""
    rng = np.random.default_rng(seed)
    ops = spec(fuse)
    params = {"_fuse": tuple(fuse)}
    acts = {"x": rng.integers(-64, 64, (n_cal, 224, 224, 3)).astype(np.int8)}
    for op in ops:
        if op[0] in ("conv", "convres"):
            if op[0] == "conv":
                _, name, src, ci, co, k, s = op
            else:
                _, out_name, src, identity, ci, co, name = op
                k, s = 1, 1
            w7 = np.clip(np.round(rng.normal(0, 24, (co, 3 if name == "stem" else ci, k, k))), -127, 127)
            w = stem_weight(w7.astype(np.int8)) if name == "stem" else w7.astype(np.int8)
            if name == "fc":
                w[1000:] = 0
            acc = stem_conv(acts[src], w) if name == "stem" else conv_int(acts[src], w, s, conv_pad(name, k), pad_value(fuse))
            relu, f16, in_off, sub128 = epi(name, fuse)
            wsum = w.astype(np.int64).sum(axis=(1, 2, 3))
            true_acc = acc + 128 * wsum if in_off else acc
            cal = true_acc[:, 1:, 1:] if name == "stem" else true_acc  # stem border is forced to 0
            m = (64.0 / (np.percentile(np.abs(cal), 99.9, axis=(0, 1, 2)) + 1.0)).astype(np.float32)
            if op[0] == "convres":  # snap m to 1/K
                kmax = float(os.environ.get("R50_KMAX", "1e9"))  # cap K (one identity copy if <= 127)
                m = (1.0 / np.clip(np.round(1.0 / m.astype(np.float64)), 1, kmax)).astype(np.float32)
            b = np.round(rng.normal(0, 6, co))
            if in_off:
                b = b + m * 128 * wsum
            if sub128:
                b = b - 128
            params[name] = (w, m, b.astype(np.float32))
            if name == "stem" and "stembias" in fuse:
                w = stem_bias_taps(w, m, b)
                params[name] = (w, m, b.astype(np.float32))
                acc = stem_conv(acts[src], w, fuse)
            if op[0] == "convres":
                run_op(op, params, acts)
            else:
                acts[name] = epilogue(name, acc, m, params[name][2], fuse)
                if name == "stem":  # row/col 0 must be the maxpool's zero padding (-128 = 0 after the offset)
                    assert (acts[name][:, 0] == -128).all() and (acts[name][:, :, 0] == -128).all(), "stem border"
        else:
            run_op(op, params, acts)
    return params


def run_op(op, params, acts):
    fuse = params.get("_fuse", ())
    if op[0] == "convres":
        _, out_name, src, identity, ci, co, name = op
        w, m, b = params[name]
        _, parts = res_k(m)
        acc = conv_int(acts[src], w, 1, 0) + parts.sum(0) * acts[identity].astype(np.int64)
        acts[out_name] = epilogue(name, acc, m, b, fuse)
    elif op[0] == "conv":
        _, name, src, ci, co, k, s = op
        w, m, b = params[name]
        acc = stem_conv(acts[src], w, fuse) if name == "stem" else conv_int(acts[src], w, s, conv_pad(name, k), pad_value(fuse))
        acts[name] = epilogue(name, acc, m, b, fuse)
    elif op[0] == "maxpool":
        acts[op[1]] = maxpool(acts[op[2]])
    elif op[0] == "pool":
        acts[op[1]] = avgpool(acts[op[2]])
    else:
        _, name, branch, identity = op
        acts[name] = add_epilogue(acts[identity], acts[branch])


def forward(params, x, ops=None, keep=False):
    """Run `ops` (default: the whole net) from input x (image (N,224,224,3) for the full net, or the
    stage input). Returns the last activation (logits (N,1000) for the full net), or all if keep."""
    ops = spec(params.get("_fuse", ())) if ops is None else ops
    first_src = ops[0][2]
    acts = {first_src: x}
    for op in ops:
        run_op(op, params, acts)
    out = acts[ops[-1][1]]
    if ops[-1][0] == "pool":
        out = out.reshape(out.shape[0], -1)[:, :1000]
    return acts if keep else out


def save_params(path, params):
    np.savez(path, _fuse=np.array(",".join(params.get("_fuse", ()))),
             **{f"{n}.{k}": v for n, t in params.items() if n != "_fuse" for k, v in zip("wmb", t)})


def load_params(path):
    z = np.load(path)
    names = sorted({k.rsplit(".", 1)[0] for k in z.files if k != "_fuse"})
    p = {n: (z[f"{n}.w"], z[f"{n}.m"], z[f"{n}.b"]) for n in names}
    p["_fuse"] = tuple(f for f in str(z["_fuse"]).split(",") if f) if "_fuse" in z.files else ()
    return p


if __name__ == "__main__":  # fuse list may include "padneg" (PADNEG, see pad_value)
    import sys, time
    path = sys.argv[1] if len(sys.argv) > 1 else "r50q_params.npz"
    fuse = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ()  # e.g. l1,l2
    t = time.time()
    p = make_params(fuse=fuse)
    save_params(path, p)
    img = np.random.default_rng(1).integers(-64, 64, (2, 224, 224, 3)).astype(np.int8)
    logits = forward(p, img)
    print(f"params -> {path} ({time.time() - t:.0f} s); logits {logits.shape}, range "
          f"{logits.min():.1f}..{logits.max():.1f}, argmax {logits.argmax(1)}")
