"""Lower a traced Graph (nn.py) to the Metis-native IR: the same network, rewritten into the forms the hand-written
ResNet-50 found fast on the Metis. Each rewrite is a pattern, applied wherever it fits:

* channel layout: every stored tensor has a multiple of 64 channels (one PWORD per pixel block); padded channels
  are 0. A concat lays its parts out block-aligned, so a tensor's real channels sit at `cmap` (stored indices).
* stem: a first conv on <= 4 input channels with k <= 7, stride 2 runs as a swICR conv on an "unpacked" input
  (16 pixels x 4 channels per PWORD). If it has relu and feeds only a 3x3/s2/p1 maxpool, channel 3 is a border
  indicator: the conv emits one extra row/column driven to -128, which is the maxpool's padding.
* fused residual: add(identity, conv1x1(s)) with the conv's m = 1/K becomes one conv over z = [s | identity]
  whose IMC also holds diag(K): no add pass, no float16 branch (only for h*w >= fuse_min_hw, and only when the
  other readers of s / identity are 1x1 convs, which read z with zero weights on the other blocks).
* offset storage: a uint8 tensor (after a relu) is stored as v - 128 when every consumer can take it (convs fold
  128 * m * sum(w) into their bias, padded convs pad with -128, maxpool / upsample / concat pass it through); the
  int8 clip at -128 is then the relu, so no DPU relu op.
* stem bias: the indicator channel is c0 off the border and its free kernel taps carry the stem bias.
* MVM bias: a 1x1 conv adds its bias as one extra reduction row of constant -128 whose weights sum to
  R = rint(-b / (m * 128)), so its DPU chain is a single mul (the bias is rounded to 128 accumulator units).

The IR's arithmetic is exactly the device's: exec_tg.run (tinygrad) is the bit-exact reference for metis.py.
Rewrites that round (MVM bias, fused residual's 1/K, the stem bias, float18 of the folded offsets) change results
slightly versus the traced graph; compare the two with exec_tg.run vs Graph.run (and oneop.py per op).
"""
from dataclasses import dataclass, field

import numpy as np

import nn

from nn import Graph, rf18_np



def ceil64(c):
    return -(-c // 64) * 64


@dataclass
class TInfo:
    c: int       # stored channels (multiple of 64, except a stem input)
    creal: int   # real channels
    h: int
    w: int
    dtype: str   # stored dtype: int8 float16 float32
    off: bool = False  # stored as v - 128
    u8: bool = False   # real values 0..255 (after a relu): exact only offset-stored
    cmap: np.ndarray = None  # stored channel index of each real channel


@dataclass
class MOp:
    kind: str    # input conv convres add maxpool gap concat upsample
    name: str    # output tensor
    srcs: list
    a: dict = field(default_factory=dict)


@dataclass
class MIR:
    ops: list
    t: dict      # tensor name -> TInfo
    outputs: list
    padneg: bool = False
    notes: list = field(default_factory=list)

    @property
    def output(self):
        return self.outputs[0]

    def op(self, name):
        return next(o for o in self.ops if o.name == name)

    def consumers(self, name):
        return [o for o in self.ops if name in o.srcs]

    def producer(self, name):
        return next(o for o in self.ops if o.name == name)


DEFAULTS = dict(stem=True, stem_bias=True, stem_c0=32, fuse_res=True, fuse_min_hw=28 * 28, res_kmax=127,
                offsets=True, mvm_bias=True, mvm_bias_err=1.0, f16_branch=False)


def opts_from_env(env="LOWER"):
    """LOWER=mvm_bias=0,mvm_bias_err=0.5 -> dict"""
    import os
    kv = (x.split("=") for x in filter(None, os.environ.get(env, "").split(",")))
    return {k: (int(v) if v.lstrip("-").isdigit() else float(v)) for k, v in kv}


def lower(g: Graph, **opts) -> MIR:
    o = dict(DEFAULTS, **opts)
    ir = _build(g)
    if o["stem"]:
        _stem(ir)
    if o["fuse_res"]:
        _fuse_residual(ir, o["fuse_min_hw"], o["res_kmax"])
    if o["offsets"]:
        _offsets(ir)
    if o["stem"] and o["stem_bias"]:
        _stem_bias(ir, o["stem_c0"], o["mvm_bias_err"])
    if o["mvm_bias"]:
        _mvm_bias(ir, o["mvm_bias_err"])
    if o["f16_branch"]:
        _f16_branches(ir)
    _outputs_early(ir)
    for op in ir.ops:  # the border rows/cols are the maxpool's padding only as -128 = 0 of an offset tensor
        if op.kind == "conv" and op.a["stem"] and op.a["stem"]["border"]:
            assert ir.t[op.name].off, "stem border needs an offset-stored stem output"
        if op.kind == "add" and op.a["relu"]:
            raise NotImplementedError(f"{op.name}: an add with relu whose output cannot be offset-stored")
    return ir


def is_dw(op):
    """depthwise or grouped (block-sparse: per op a fixed range of input blocks on the device)"""
    return op.kind == "conv" and (op.a["groups"] > 1 or op.a.get("blockdiag", False))


def _is_1x1(op):
    return op.kind in ("conv", "convres") and not op.a["stem"] and not is_dw(op) and op.a["w"].shape[2:] == (1, 1)


def _no_act(op):
    a = op.a
    return not a["relu"] and a["clip_hi"] is None and a["lut"] is None


# ----------------------------------------------------------------------------- build
def _build(g: Graph) -> MIR:
    t, ops = {}, []
    for n in g.nodes:
        c, h, w = n.shape
        dt = "int8" if n.dtype == "uint8" else n.dtype
        if n.kind == "input":
            t[n.name] = TInfo(ceil64(c), c, h, w, "int8", cmap=np.arange(c))
            ops.append(MOp("input", n.name, [], dict(layout="plain")))
            continue
        lay = n.layer
        u8 = n.dtype == "uint8"
        if n.kind == "convT":
            assert lay.m is not None and lay.b is not None, f"{n.name}: m/b not set (calibrate?)"
            src = t[n.srcs[0]]
            co, ci, k, _ = lay.w.shape
            wt = np.zeros((ceil64(co), src.c, k, k), np.int8)
            wt[:co, src.cmap] = lay.w
            m = np.ones(ceil64(co), np.float32)
            m[:co] = lay.m
            s_, p_, op_ = lay.stride, lay.padding, lay.output_padding
            if k == s_ and p_ == 0 and op_ == 0:  # k^2 phase convs
                t[n.name] = TInfo(ceil64(co), c, h, w, dt, u8=u8, cmap=np.arange(co))
                b = np.zeros((ceil64(co), k, k), np.float32)  # per output phase (the offset fold differs per phase)
                b[:co] = lay.b[:, None, None]
                ops.append(MOp("convT", n.name, list(n.srcs), dict(
                    w=wt, groups=1, stride=k, pad=0, pad_val=0, m=m, b=b, rows=None, relu=lay.relu,
                    clip_hi=lay.clip_hi, lut=lay.lut, out=lay.out, stem=None)))
                continue
            # general: zero-insert (stride s, pad k-1-p each side, + output_padding at the end) and a regular conv
            lo = k - 1 - p_
            assert lo >= 0, f"{n.name}: padding > kernel - 1"
            hd, wd = (src.h - 1) * s_ + 1 + 2 * lo + op_, (src.w - 1) * s_ + 1 + 2 * lo + op_
            dn = n.name + "_z"
            t[dn] = TInfo(src.c, src.creal, hd, wd, src.dtype, u8=src.u8, cmap=src.cmap.copy())
            ops.append(MOp("dilate", dn, list(n.srcs), dict(s=s_, lo=lo, hi=lo + op_, fill=0)))
            t[n.name] = TInfo(ceil64(co), c, h, w, dt, u8=u8, cmap=np.arange(co))
            b = np.zeros(ceil64(co), np.float32)
            b[:co] = lay.b
            ops.append(MOp("conv", n.name, [dn], dict(
                w=wt[:, :, ::-1, ::-1].copy(), groups=1, stride=1, pad=0, pad_val=0, m=m, b=b, rows=None,
                relu=lay.relu, clip_hi=lay.clip_hi, lut=lay.lut, out=lay.out, stem=None)))
            continue
        if n.kind == "conv":
            assert lay.m is not None and lay.b is not None, f"{n.name}: m/b not set (calibrate?)"
            src = t[n.srcs[0]]
            co, ci, kh, kw = lay.w.shape
            if 1 < lay.groups and not (lay.groups == co and ci == 1):  # grouped: dense, zero outside the groups
                gi, go = ci, co // lay.groups
                assert np.array_equal(src.cmap, np.arange(src.creal)), f"{n.name}: grouped conv on a remapped input"
                t[n.name] = TInfo(ceil64(co), c, h, w, dt, u8=u8, cmap=np.arange(co))
                wd = np.zeros((ceil64(co), src.c, kh, kw), np.int8)
                for gr in range(lay.groups):
                    wd[gr * go:(gr + 1) * go, gr * gi:(gr + 1) * gi] = lay.w[gr * go:(gr + 1) * go]
                m = np.ones(ceil64(co), np.float32)
                m[:co] = lay.m
                b = np.zeros(ceil64(co), np.float32)
                b[:co] = lay.b
                ops.append(MOp("conv", n.name, list(n.srcs), dict(
                    w=wd, groups=1, blockdiag=True, stride=lay.stride, pad=lay.padding, pad_val=0, m=m, b=b,
                    rows=None, relu=lay.relu, clip_hi=lay.clip_hi, lut=lay.lut, out=lay.out, stem=None)))
                continue
            if lay.groups > 1:  # depthwise: output channels follow the input's layout
                t[n.name] = TInfo(src.c, c, h, w, dt, u8=u8, cmap=src.cmap.copy())
                w = np.zeros((src.c, 1, kh, kw), np.int8)
                w[src.cmap] = lay.w
                cmap_out = src.cmap
            else:
                t[n.name] = TInfo(ceil64(co), c, h, w, dt, u8=u8, cmap=np.arange(co))
                w = np.zeros((ceil64(co), src.c, kh, kw), np.int8)
                w[:co, src.cmap] = lay.w
                cmap_out = np.arange(co)
            cs = t[n.name].c
            m = np.ones(cs, np.float32)
            m[cmap_out] = lay.m
            b = np.zeros(cs, np.float32)
            b[cmap_out] = lay.b
            ops.append(MOp("conv", n.name, list(n.srcs), dict(
                w=w, groups=cs if lay.groups > 1 else 1, stride=lay.stride, pad=lay.padding, pad_val=0, m=m, b=b,
                rows=None, relu=lay.relu, clip_hi=lay.clip_hi, lut=lay.lut, out=lay.out, stem=None)))
            continue
        if n.kind == "concat":
            parts = [t[s] for s in n.srcs]
            offs = np.cumsum([0] + [p.c for p in parts])
            cmap = np.concatenate([p.cmap + o for p, o in zip(parts, offs)])
            t[n.name] = TInfo(int(offs[-1]), c, h, w, dt, u8=u8, cmap=cmap)
            ops.append(MOp("concat", n.name, list(n.srcs), dict(offs=[int(o) // 64 for o in offs[:-1]])))
            continue
        src = t[n.srcs[0]]
        if n.kind == "add":
            other = t[n.srcs[1]]
            if not (np.array_equal(src.cmap, other.cmap) and src.c == other.c):
                _relayout_for(n, t, ops)
                src, other = t[n.srcs[0]], t[n.srcs[1]]
            assert np.array_equal(src.cmap, other.cmap) and src.c == other.c, f"{n.name}: operand layouts differ"
            t[n.name] = TInfo(src.c, c, h, w, dt, u8=u8, cmap=src.cmap.copy())
            ops.append(MOp("add", n.name, list(n.srcs), dict(relu=lay.relu)))
        elif n.kind in ("maxpool", "upsample"):
            t[n.name] = TInfo(src.c, c, h, w, dt, u8=u8, cmap=src.cmap.copy())
            a = dict(k=lay.k, s=lay.s, p=lay.p) if n.kind == "maxpool" else dict(scale=lay.scale)
            ops.append(MOp(n.kind, n.name, list(n.srcs), a))
        elif n.kind == "gap" and lay.out == "int8":  # a depthwise conv over the whole map, scale / area
            k = lay.pre_k(src.h, src.w)
            src_name = n.srcs[0]
            if k > 1:  # AvgPool2d(k) first (nn.GlobalAvgPool.pre_k)
                pn = n.name + "_pre"
                t[pn] = TInfo(src.c, src.creal, src.h // k, src.w // k, src.dtype, u8=src.u8, cmap=src.cmap.copy())
                ops.append(MOp("conv", pn, [src_name], dict(
                    w=np.ones((src.c, 1, k, k), np.int8), groups=src.c, stride=k, pad=0, pad_val=0,
                    m=np.full(src.c, 1.0 / (k * k), np.float32), b=np.zeros(src.c, np.float32), rows=None,
                    relu=src.u8, clip_hi=None, lut=None, out="int8", stem=None)))
                src_name, src = pn, t[pn]
            t[n.name] = TInfo(src.c, c, h, w, dt, cmap=src.cmap.copy())
            area = src.h * src.w
            ops.append(MOp("conv", n.name, [src_name], dict(
                w=np.ones((src.c, 1, src.h, src.w), np.int8), groups=src.c, stride=1, pad=0, pad_val=0,
                m=np.full(src.c, lay.scale / area, np.float32), b=np.zeros(src.c, np.float32), rows=None,
                relu=False, clip_hi=None, lut=None, out="int8", stem=None)))
        elif n.kind == "gap":
            t[n.name] = TInfo(src.c, c, h, w, dt, cmap=src.cmap.copy())
            ops.append(MOp("gap", n.name, list(n.srcs), dict(area=src.h * src.w, out=lay.out, scale=lay.scale,
                                                              in_off=False)))
        elif n.kind == "slice":  # an alias: the source's storage, a subset of its channels
            t[n.name] = TInfo(src.c, c, h, w, dt, u8=u8, cmap=src.cmap[lay.start:lay.end].copy())
            ops.append(MOp("slice", n.name, list(n.srcs), dict()))
        elif n.kind == "avgpool":  # a depthwise conv with weights 1 and scale 1 / k^2
            t[n.name] = TInfo(src.c, c, h, w, dt, u8=u8, cmap=src.cmap.copy())
            k = lay.k
            ops.append(MOp("conv", n.name, list(n.srcs), dict(
                w=np.ones((src.c, 1, k, k), np.int8), groups=src.c, stride=lay.s, pad=lay.p, pad_val=0,
                m=np.full(src.c, 1.0 / (k * k), np.float32), b=np.zeros(src.c, np.float32), rows=None,
                relu=u8, clip_hi=None, lut=None, out="int8", stem=None)))  # relu: a no-op on uint8, lets it offset
        elif n.kind == "resize":
            plan = nn.resize_plan((src.h, src.w), lay.out_hw, lay.align)
            t[n.name] = TInfo(src.c, c, h, w, dt, cmap=src.cmap.copy())
            if plan and plan[0] == "down":  # one depthwise conv at stride s
                wt, m = nn.resize_phase_weights(*plan)
                ops.append(MOp("conv", n.name, list(n.srcs), dict(
                    w=np.tile(wt, (src.c, 1, 1, 1)), groups=src.c, stride=plan[1], pad=0, pad_val=0,
                    m=np.full(src.c, m, np.float32), b=np.zeros(src.c, np.float32), rows=None, relu=False,
                    clip_hi=None, lut=None, out="int8", stem=None)))
            elif plan:  # edge-replicate 1 pixel, then s^2 phase convs written interleaved
                ep = n.name + "_ep"
                t[ep] = TInfo(src.c, c, src.h + 2, src.w + 2, dt, cmap=src.cmap.copy())
                ops.append(MOp("edgepad", ep, list(n.srcs), dict()))
                wt, m = nn.resize_phase_weights(*plan)
                ops.append(MOp("rsup", n.name, [ep], dict(s=plan[1], w=wt, m=m)))
            else:
                ops.append(MOp("resize", n.name, list(n.srcs), dict(out_hw=lay.out_hw, align=lay.align)))
        elif n.kind == "mul":
            gt = t[n.srcs[1]]
            assert np.array_equal(src.cmap, gt.cmap) and src.c == gt.c, f"{n.name}: operand layouts differ"
            t[n.name] = TInfo(src.c, c, h, w, dt, cmap=src.cmap.copy())
            ops.append(MOp("mul", n.name, list(n.srcs), dict(scale=lay.scale, bcast=gt.h == 1 and src.h > 1)))
        elif n.kind == "attn":  # the SDK's fused SDPA kernel, per head
            for s_ in n.srcs:
                ts = t[s_]
                assert ts.c == ts.creal and np.array_equal(ts.cmap, np.arange(ts.c)), f"{n.name}: {s_} is padded"
            t[n.name] = TInfo(c, c, h, w, "int8", cmap=np.arange(c))
            ops.append(MOp("attn", n.name, list(n.srcs), dict(heads=lay.heads, scale=lay.scale,
                                                              out_scale=lay.out_scale, exp_l=lay.exp_l)))
        else:
            raise ValueError(n.kind)
    return MIR(ops, t, list(g.outputs))


def _relayout_for(n, t, ops):
    """the add's operands are stored in different channel layouts (e.g. one is a slice): give a conv operand that
    only feeds this add the other operand's layout (its weight rows, m and b move with it)"""
    for i in (1, 0):
        conv = next((o for o in ops if o.name == n.srcs[i]), None)
        if conv is None or conv.kind != "conv" or is_dw(conv) or conv.a["stem"] is not None:
            continue
        if sum(n.srcs[i] in o.srcs for o in ops) > 0:  # an earlier op already reads it
            continue
        tgt, cur = t[n.srcs[1 - i]], t[n.srcs[i]]
        a = conv.a
        w = np.zeros((tgt.c,) + a["w"].shape[1:], np.int8)
        m, b = np.ones(tgt.c, np.float32), np.zeros(tgt.c, np.float32)
        w[tgt.cmap], m[tgt.cmap], b[tgt.cmap] = a["w"][cur.cmap], a["m"][cur.cmap], a["b"][cur.cmap]
        a.update(w=w, m=m, b=b)
        cur.c, cur.cmap = tgt.c, tgt.cmap.copy()
        return


# ----------------------------------------------------------------------------- stem
def _stem(ir: MIR):
    x = ir.ops[0]
    tx = ir.t[x.name]
    cons = ir.consumers(x.name)
    if len(cons) != 1 or cons[0].kind != "conv" or tx.creal > 4:
        return
    conv = cons[0]
    co, _, kh, kw = conv.a["w"].shape
    ci = tx.creal
    if kh != kw or kh > 7 or conv.a["stride"] != 2 or co != 64 or is_dw(conv):
        ir.notes.append("stem: generic conv (needs k <= 7, stride 2, <= 64 output channels)")
        return
    k, p = kh, conv.a["pad"]
    ty = ir.t[conv.name]
    mp = ir.consumers(conv.name)
    border = (conv.a["relu"] and conv.a["lut"] is None and len(mp) == 1 and mp[0].kind == "maxpool"
              and (mp[0].a["k"], mp[0].a["s"], mp[0].a["p"]) == (3, 2, 1) and ty.h % 2 == 0 and ty.w % 2 == 0)
    oh, ow = ty.h + border, ty.w + border
    off = p + 2 * border
    rows = 2 * (oh - 1) + k
    n_j = -(-ow // 8)
    cols = (n_j + 1) * 16
    w4 = np.zeros((co, 4, k, k), np.int8)
    w4[:, :ci] = conv.a["w"][:, :ci]
    if border:
        w4[:, 3, :2, :] = -127
        w4[:, 3, :, :2] = -127
        mp[0].a["p"] = 0
    conv.a.update(w=w4, pad=0, stem=dict(k=k, off=off, rows=rows, cols=cols, oh=oh, ow=ow, border=border, c0=0))
    x.a.update(layout="stem", off=off, rows=rows, cols=cols, border=border, c0=0)
    tx.c = 4
    ty.h, ty.w = oh, ow


def stem_free_taps(k):
    """kernel taps of the indicator channel that never see the border (rows and cols >= 2)."""
    return (k - 2) * (k - 2)


def _stem_bias(ir: MIR, c0, max_err=0.25):
    """the stem's bias as weights on the constant indicator channel (value c0, see _stem): the bias moves in steps of
    c0 * m output units and must fit the free taps; tries c0, then 64, 96, 127 (finer range, coarser steps)"""
    conv = next((op for op in ir.ops if op.kind == "conv" and op.a["stem"]), None)
    if conv is None or not conv.a["stem"]["border"]:
        return
    st, m, b = conv.a["stem"], conv.a["m"], conv.a["b"]
    k = st["k"]
    nfree = stem_free_taps(k)
    why = []
    for c in sorted({c0, 64, 96, 127}):
        if c < c0:
            continue
        if c / 2 * float(rf18_np(m).max()) > max_err:
            why.append(f"c0 {c}: too coarse (c0 * m = {c * float(m.max()):.2g})")
            break
        s = np.rint(b.astype(np.float64) / (rf18_np(m).astype(np.float64) * c)).astype(np.int64)
        f = s - (k * k - nfree) * -127
        if np.abs(f).max() > nfree * 127:
            why.append(f"c0 {c}: out of range ({np.abs(f).max()})")
            continue
        w = conv.a["w"].copy()
        base = np.floor_divide(f, nfree)
        taps = base[:, None] + (np.arange(nfree)[None, :] < (f - nfree * base)[:, None])
        w[:, 3, 2:, 2:] = taps.reshape(-1, k - 2, k - 2).astype(np.int8)
        conv.a.update(w=w, b=None)
        st["c0"] = c
        ir.ops[0].a["c0"] = c
        if c != c0:
            ir.notes.append(f"stem bias: indicator c0 = {c}")
        return
    ir.notes.append(f"stem bias: {'; '.join(why)}, kept the DPU add")


# ----------------------------------------------------------------------------- fused residual
def _res_parts(k):
    """K per channel -> (n, parts): n tiles of <= 127 summing to K."""
    n = int(np.ceil(k.max() / 127))
    return n, np.stack([(k + i) // n for i in range(n)])


def _fuse_residual(ir: MIR, min_hw, kmax):
    homed = set()
    for add in [op for op in ir.ops if op.kind == "add"]:
        ta = ir.t[add.name]
        if ta.h * ta.w < min_hw:
            continue
        cands = []
        for i, s in enumerate(add.srcs):
            p = ir.producer(s)
            if (_is_1x1(p) and p.kind == "conv" and p.a["stride"] == 1 and _no_act(p)
                    and len(ir.consumers(s)) == 1 and np.array_equal(ir.t[s].cmap, np.arange(ir.t[s].creal))):
                cands.append((p.a["out"] == "float16", ir.ops.index(p), i, p))
        if not cands:
            continue
        _, _, i, conv = max(cands, key=lambda c: c[:2])
        idn = add.srcs[1 - i]
        src = conv.srcs[0]
        pid = ir.producer(idn)
        if (pid.kind in ("input", "concat", "slice") or idn in homed or src in homed
                or ir.producer(src).kind in ("concat", "slice")):
            continue
        # other readers of src / identity read the wider z with zero weights elsewhere: only cheap for 1x1 convs
        if not all(_is_1x1(c) for c in ir.consumers(idn) if c is not add) or \
                not all(_is_1x1(c) for c in ir.consumers(src) if c is not conv):
            continue
        m = conv.a["m"].astype(np.float64)
        k = np.clip(np.round(1.0 / m), 1, kmax).astype(np.int64)
        err = np.abs(1.0 / k - m) / m
        if err.max() > 1e-3:
            ir.notes.append(f"{add.name}: fused residual snaps m to 1/K (max rel change {err.max():.3g})")
        n, parts = _res_parts(k)
        new = MOp("convres", add.name, [src, idn], dict(
            w=conv.a["w"], m=(1.0 / k).astype(np.float32), b=conv.a["b"].copy(), rows=None, relu=add.a["relu"],
            clip_hi=None, lut=None, out="int8", kparts=parts, stride=1, pad=0, pad_val=0, stem=None, groups=1))
        ir.ops[ir.ops.index(add)] = new
        ir.ops.remove(conv)
        del ir.t[conv.name]
        homed |= {idn, src}


# ----------------------------------------------------------------------------- offsets
def _branch_conv(ir, add):
    """add's branch: a non-stem conv source without activation whose only consumer is the add (its bias absorbs
    the shift); -> (branch name, identity name) or None."""
    for i, s in enumerate(add.srcs):
        p = ir.producer(s)
        if p.kind == "conv" and not p.a["stem"] and _no_act(p) and len(ir.consumers(s)) == 1:
            return s, add.srcs[1 - i]
    return None


def _fold(op):
    a = op.a
    return float(np.abs(a["m"].astype(np.float64) * 128 * a["w"].astype(np.int64).sum(axis=(1, 2, 3))).max())


def _offsets(ir: MIR, fold_max=2048.0):
    def can_produce(op, elig):
        if op.kind in ("conv", "convres", "convT"):
            return op.a["relu"] and op.a["lut"] is None
        if op.kind == "add":
            return op.a["relu"] and _branch_conv(ir, op) is not None
        if op.kind in ("maxpool", "upsample", "concat", "slice", "dilate"):
            return all(s in elig for s in op.srcs)
        return False

    def can_consume(op, name, elig):
        if op.kind == "conv":  # a padded conv pads an offset input with -128 (its own pad_val)
            # the fold 128 * m * sum(w) goes into the float18 bias: large folds cost precision (1x1 convs usually
            # take it into the MVM bias row instead, exactly)
            return not op.a["stem"] and (_is_1x1(op) or _fold(op) <= fold_max)
        if op.kind in ("convres", "convT"):
            return True
        if op.kind == "add":
            bc = _branch_conv(ir, op)
            return bc is not None and bc[1] == name
        if op.kind in ("upsample", "concat", "slice", "dilate"):
            return op.name in elig
        if op.kind == "gap":  # int8 GAP: one more chain step (add 128)
            return op.a["out"] == "int8"
        return op.kind == "maxpool"

    def solve():
        """greatest fixed point: start from every candidate, drop violators until stable (a concat and its parts
        are offset together or not at all)"""
        elig = {op.name for op in ir.ops if op.name not in ir.outputs and ir.t[op.name].u8}
        changed = True
        while changed:
            changed = False
            for op in ir.ops:
                if op.name in elig and not (can_produce(op, elig) and
                                            all(can_consume(c, op.name, elig) for c in ir.consumers(op.name))):
                    elig.discard(op.name)
                    changed = True
        return elig

    elig = solve()
    ir.padneg = any(op.kind == "conv" and op.a["pad"] and op.srcs[0] in elig for op in ir.ops)
    for name in elig:
        ir.t[name].off = True
    def max_real(n):  # a relu6-style clip <= 127 fits int8 without the offset
        p = ir.producer(n)
        if p.kind in ("conv", "convres") and p.a.get("clip_hi") is not None:
            return p.a["clip_hi"]
        if p.kind in ("maxpool", "upsample"):
            return max_real(p.srcs[0])
        if p.kind == "concat":
            return max(max_real(q) for q in p.srcs)
        return 255
    clipped = [n for n, t in ir.t.items() if t.u8 and not t.off and max_real(n) > 127]
    if clipped:
        ir.notes.append(f"offsets: {len(clipped)} uint8 tensors stored without offset clip at 127: {clipped[:4]}")
    for op in ir.ops:
        if op.kind == "convT":
            a = op.a
            if ir.t[op.srcs[0]].off:  # per phase: sum over input channels only
                a["b"] = (a["b"] + a["m"][:, None, None] * 128 * a["w"].astype(np.int64).sum(axis=1)).astype(np.float32)
            if ir.t[op.name].off:
                a["b"] = (a["b"] - 128).astype(np.float32)
                a["relu"] = False
                if a["clip_hi"] is not None:
                    a["clip_hi"] = float(a["clip_hi"]) - 128
            continue
        if op.kind in ("conv", "convres"):
            a = op.a
            if ir.t[op.srcs[0]].off:
                wsum = a["w"].astype(np.int64).sum(axis=(1, 2, 3))
                fold = a["m"] * 128 * wsum
                if np.abs(fold).max() > 2048 and a["w"].shape[2:] != (1, 1):  # float18: 11 significant bits
                    ir.notes.append(f"{op.name}: offset fold up to {np.abs(fold).max():.0f}: float18 rounding of "
                                    f"m*acc loses precision")
                a["b"] = (a["b"] + fold).astype(np.float32)
                if a["pad"]:
                    a["pad_val"] = -128
            if op.kind == "convres" and ir.t[op.srcs[1]].off:
                a["b"] = (a["b"] + 128).astype(np.float32)
            if ir.t[op.name].off:
                a["b"] = (a["b"] - 128).astype(np.float32)
                a["relu"] = False
                if a["clip_hi"] is not None:
                    a["clip_hi"] = float(a["clip_hi"]) - 128
        elif op.kind == "gap":
            op.a["in_off"] = ir.t[op.srcs[0]].off
        elif op.kind == "dilate":  # the inserted zeros are real 0
            op.a["fill"] = -128 if ir.t[op.name].off else 0
        elif op.kind == "add":
            out_off = ir.t[op.name].off
            bc = _branch_conv(ir, op)
            if bc is None:
                assert not any(ir.t[s].off for s in op.srcs) and not out_off
                continue
            id_off = ir.t[bc[1]].off
            br = ir.producer(bc[0])
            br.a["b"] = (br.a["b"] + 128 * (int(id_off) - int(out_off))).astype(np.float32)
            if out_off:
                op.a["relu"] = False
            op.a["identity"], op.a["branch"] = bc[1], bc[0]


def _outputs_early(ir: MIR):
    """an output op nothing reads (a detection head) moves up to right after its last input, so the ops after a
    high-resolution head can run on bigger batches (metis.py batches by the spatial size of everything after)"""
    for name in ir.outputs:
        op = ir.producer(name)
        if ir.consumers(name):
            continue
        ir.ops.remove(op)
        pos = max(i for i, o in enumerate(ir.ops) if o.name in op.srcs) + 1
        ir.ops.insert(pos, op)


# ----------------------------------------------------------------------------- binary operand dtypes
def _f16_branches(ir: MIR):
    """The DPU reads a binary op's second operand as float (an int8 one arrives as int32 and is refused; metis.py
    casts it with a pass). Optional (f16_branch=1): an add of two int8 tensors takes a conv operand that only feeds
    it as float16 instead, saving the pass but dropping that branch's int8 rounding AND clip (YOLO-like: logit corr
    0.9999 -> 0.95 vs the traced model)."""
    for op in ir.ops:
        if op.kind != "add" or any(ir.t[s].dtype != "int8" for s in op.srcs):
            continue
        for s in reversed(op.srcs):
            p = ir.producer(s)
            if p.kind == "conv" and not p.a["stem"] and len(ir.consumers(s)) == 1 and s not in ir.outputs:
                p.a["out"] = "float16"
                ir.t[s].dtype = "float16"
                ir.notes.append(f"{op.name}: branch {s} kept as float16")
                break


# ----------------------------------------------------------------------------- MVM bias
def _mvm_bias(ir: MIR, max_err=0.25):
    for op in ir.ops:
        if not _is_1x1(op):
            continue
        a = op.a
        if a["b"] is None or a["relu"] or a["lut"] is not None:
            continue
        src = ir.t[op.srcs[0]]
        if op.kind == "conv" and src.c == 64 and not all(_is_1x1(c) for c in ir.consumers(op.srcs[0])):
            continue  # a 1-block input needs a 2-block copy (device bug): only worth it if every reader is a 1x1 conv
        if op.kind == "conv" and src.c == 64 and ir.producer(op.srcs[0]).kind == "concat":
            continue
        if 64 * float(rf18_np(a["m"]).max()) > max_err:  # the bias moves in steps of 128 * m output units
            ir.notes.append(f"{op.name}: MVM bias too coarse (128 * m = {128 * float(a['m'].max()):.2g}), kept the DPU add")
            continue
        rows = np.rint(-a["b"].astype(np.float64) / (rf18_np(a["m"]).astype(np.float64) * 128)).astype(np.int64)
        if np.abs(rows).max() > 64 * 126:
            ir.notes.append(f"{op.name}: MVM bias out of range, kept the DPU add")
            continue
        a["rows"], a["b"] = rows, None


# ----------------------------------------------------------------------------- host-side input packing
def pack_input(ir: MIR, img):
    """(N, H, W, C) int8 image -> the device input buffer (N, H', W', CB, 64)."""
    x = ir.ops[0].a
    n, h, w, c = img.shape
    if x["layout"] == "stem":
        u = np.zeros((n, x["rows"], x["cols"], 4), np.int8)
        o = x["off"]
        u[:, o:o + h, o:o + w, :c] = img
        u[:, :, :, 3] = x["c0"]
        if x["border"]:
            u[:, :2, :, 3] = 127
            u[:, :, :2, 3] = 127
        return u.reshape(n, x["rows"], x["cols"] // 16, 1, 64)
    t = ir.t[ir.ops[0].name]
    u = np.zeros((n, h, w, t.c), np.int8)
    u[..., :c] = img
    return u.reshape(n, h, w, t.c // 64, 64)


def real_output(ir: MIR, out, name=None):
    """stored output (N, C) or (N, H, W, C) -> its real channels"""
    return out[..., ir.t[name or ir.output].cmap]
