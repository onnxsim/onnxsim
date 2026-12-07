#!/usr/bin/env python3
"""Compile a lowered IR (lower.py) into one AxScript program for the Metis and run it.

The program takes BB images per call. Ops whose output is large run one image at a time; later ops run on
groups of images (batch HALF, then BB), so weights of the deep, small-spatial layers are loaded into the IMC once
per group. Segments are cut where exactly one tensor is live; their outputs are gathered in L2.

Op mapping (fused_conv.py has the device ops):
  stem conv          -> swICR convolution_dpu_chain
  1x1 conv, MVM bias -> conv1x1_bias (stride 1) / slot_conv with the bias block (strided, <= 1 MiB chunks)
  other convs        -> slot_conv (chain operands DPU-resident when the weight is small)
  convres            -> res_conv over z = [src | identity]
  add                -> binary_dpu_chain in place over the identity
  maxpool / gap      -> atomic.pool / dwpu_pool
A tensor that lives in a slot of a wider buffer (z, or a 2-block copy of a 1-block tensor feeding an MVM-bias
conv) is read by convs with zero weights on the other blocks.

    python metis.py MODEL.pkl        (from check_cpu.py)   env: BB (8), HALF (4), THREADS (4), R (rounds)
"""
import os, pickle, re, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path

os.environ.setdefault("CP_L2", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.axol.atomic.pooling import PoolType
from axelera.compiler.alto.axol.core.dwpu_pooling import DwpuPoolType
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.alto.compiler.op_registry import BufferInfo
from axelera.compiler.axten.ops.vision import binary_dpu_chain as bdc
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.config import HardwareGeneration
from axelera.runtime import Context
import fused_conv
import nn

import lower

WORK = (Path(os.environ["WORKDIR"]) if os.environ.get("WORKDIR") else
        Path(tempfile.mkdtemp(prefix="mtg-", dir=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
WORK.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- weights
def pack_weight(w, icr=1, stride=1):
    """(Co,Ci,kh,kw) -> (OB*icr, kh, kw', Ci, 64), the layout the conv op loads into the IMC."""
    co, ci, kh, kw = w.shape
    if icr > 1:
        nkx = kw + (icr - 1) * stride
        wr = np.zeros((icr, co, ci, kh, nkx), np.int8)
        for r in range(icr):
            wr[r, :, :, :, r * stride:r * stride + kw] = w
        return wr.reshape(icr * co // 64, 64, ci, kh, nkx).transpose(0, 3, 4, 2, 1).copy()
    return w.reshape(co // 64, 64, ci, kh, kw).transpose(0, 3, 4, 2, 1).copy()


def stem_weight_sw(w4):
    """(64, 4, k, k) -> swICR (8 replicas, k, 2 packed columns, 64 packed channels, 64 oc): replica r computes
    output x = 8j + r, whose window starts at packed pixel 16j + 2r."""
    co, _, kh, kw = w4.shape
    assert co == 64 and kw <= 7
    out = np.zeros((8, kh, 2, 64, 64), np.int8)
    for r in range(8):
        for kxp in range(2):
            for p in range(16):
                kx = 16 * kxp + p - 2 * r
                if 0 <= kx < kw:
                    out[r, :, kxp, p * 4:p * 4 + 4, :] = w4[:, :, :, kx].transpose(2, 1, 0)
    return out


def group_ops(w, groups):
    """grouped / depthwise weight (Co, Ci/g, k, k) -> [(first output block, dense op weight (OB*64, IB*64, k, k),
    first input block, IB)]: groups narrower than 64 channels become block-diagonal 64x64 tiles (one op per block),
    wider ones one op per group. (One output block per op for narrow groups: with several, the SDK's
    lower_virtual_imc assumes the input stream repeats per output block.)"""
    co, gi, kh, kw = w.shape
    go = co // groups
    if gi % 64 == 0:
        return [(g * go // 64, w[g * go:(g + 1) * go], g * gi // 64, gi // 64) for g in range(groups)]
    assert gi == go and 64 % gi == 0, (gi, go)
    out = []
    for b in range(co // 64):
        dense = np.zeros((64, 64, kh, kw), np.int8)
        for o in range(64):
            g = o // go
            dense[o, g * gi:(g + 1) * gi] = w[b * 64 + o]
        out.append((b, dense, b, 1))
    return out


def sparse_ops(w):
    """block-sparse dense weight (Co, Ci, k, k) -> ops like group_ops: per output block the range of input blocks
    holding its nonzero weights; consecutive output blocks with the same range share one op"""
    co, ci = w.shape[:2]
    ranges = []
    for b in range(co // 64):
        nz = [ib for ib in range(ci // 64) if w[b * 64:(b + 1) * 64, ib * 64:(ib + 1) * 64].any()] or [0]
        ranges.append((nz[0], nz[-1] + 1))
    out, b = [], 0
    while b < len(ranges):
        e = b
        while e + 1 < len(ranges) and ranges[e + 1] == ranges[b]:
            e += 1
        i0, i1 = ranges[b]
        out.append((b, w[b * 64:(e + 1) * 64, i0 * 64:i1 * 64], i0, i1 - i0))
        b = e + 1
    return out


def widen(w, off, total):
    """conv weight reading a tensor at channel blocks [off, off + cb) of a `total`-block buffer."""
    co, ci, kh, kw = w.shape
    if off == 0 and ci == total * 64:
        return w
    out = np.zeros((co, total * 64, kh, kw), np.int8)
    out[:, off * 64:off * 64 + ci] = w
    return out


def set_pad_value(v):
    """The SDK's IFD0 load pads with int8 0; offset-stored inputs need -128 (patched at module level)."""
    orig = getattr(cdc, "_orig_build_ifd_load", None) or cdc._build_ifd_load
    cdc._orig_build_ifd_load = orig
    if v == 0:
        cdc._build_ifd_load = orig
        return

    def load(*a, **k):
        r = orig(*a, **k)
        return A.if_then_else(r.args[0], r.args[1], A.Broadcast(A.int8(v), 64))
    cdc._build_ifd_load = load


def add_op(identity_i8, branch):
    bdc.binary_dpu_chain(identity_i8, branch, chain=[], output=identity_i8)


CHUNK = int(os.environ.get("CHUNK", str(1 << 20)))  # max weight bytes per conv op (they are staged in L1)
# ... for stride-1 convs only above this (layer4's 2.4 MB 3x3s fit whole and are faster unchunked; a 2 MB
# strided 1x1 at batch 8 overflows L1)
CHUNK_S1 = int(os.environ.get("CHUNK_S1", str(5 << 19)))
DW_ICR = int(os.environ.get("DW_ICR", "2"))
B28 = int(os.environ.get("B28", "4"))  # segment batch for 28..55 px maps (build halves it on an L1 overflow first)
CUT_HOMES = os.environ.get("CUT_HOMES", "1") == "1"  # segments may also end at a tensor that lives in a home buffer
RESIZE_SCOPE = os.environ.get("RESIZE_SCOPE", "DDR")
DT = {"int8": "int8x64", "float16": "float16x64", "float32": "float32x64"}


# ----------------------------------------------------------------------------- source emission
class Emitter:
    def __init__(self, ir: lower.MIR, ns, max_batch=1 << 30):
        self.ir, self.ns, self.max_batch = ir, ns, max_batch
        self.homes = {}  # tensor -> (key, block offset, total blocks)
        for op in ir.ops:
            if op.kind == "convres":
                src, idn = op.srcs
                cb, ob = ir.t[src].c // 64, ir.t[op.name].c // 64
                key = f"z_{op.name}"
                self.homes[src] = (key, 0, cb + ob)
                self.homes[idn] = (key, cb, cb + ob)
        for op in ir.ops:
            if op.kind == "conv" and op.a["rows"] is not None:
                s = op.srcs[0]
                if ir.t[s].c == 64 and s not in self.homes:
                    self.homes[s] = (f"w2_{s}", 0, 2)
        for op in ir.ops:  # concat parts write straight into the concat's buffer when that costs no reader anything
            if op.kind == "concat":
                total = ir.t[op.name].c // 64
                for s_, off in zip(op.srcs, op.a["offs"]):
                    others = [c for c in ir.consumers(s_) if c is not op]
                    if (s_ not in self.homes and op.srcs.count(s_) == 1 and ir.producer(s_).kind != "slice"
                            and not any(c.kind == "slice" for c in others) and all(lower._is_1x1(c) for c in others)):
                        self.homes[s_] = (f"cat_{op.name}", off, total)
        for t in ir.outputs:  # outputs are copied out from a plain buffer
            assert t not in self.homes, f"output {t} was given a slot"
        self.order = {op.name: i for i, op in enumerate(ir.ops)}
        self.last_use = {}
        for i, op in enumerate(ir.ops):
            for s in op.srcs:
                self.last_use[self.root(s)] = i

    def root(self, t):
        """a slice is an alias of its source's storage"""
        p = self.ir.producer(t)
        return self.root(p.srcs[0]) if p.kind == "slice" else t

    # -- segments
    def segments(self, bb, half):
        """[(ops, batch)]: batch 1 while outputs are >= 56 px, B28 (default 1) while >= 28, HALF while >= 14, then BB;
        cuts only where one plain tensor is live."""
        ir = self.ir
        want = []
        for op in ir.ops[1:]:
            h = max([ir.t[op.name].h] + [ir.t[s].h for s in op.srcs])
            want.append(min(self.max_batch, 1 if h >= 56 else B28 if h >= 28 else half if h >= 14 else bb))
        for i in range(len(want) - 2, -1, -1):  # a segment's batch must suit every later op (an SE block's 1x1
            want[i] = min(want[i], want[i + 1])  # convs inside a 56x56 stage must not raise it)
        ops = ir.ops[1:]
        segs, cur, batch = [], [], 1
        for i, op in enumerate(ops):
            if cur and want[i] > batch and self._cut_ok(cur[-1]):
                segs.append((cur, batch))
                cur, batch = [], want[i]
            cur.append(op)
        segs.append((cur, batch))
        out = []
        for s, b in segs:  # merge equal batches
            if out and out[-1][1] == b:
                out[-1] = (out[-1][0] + s, b)
            else:
                out.append((s, b))
        return out

    def _cut_ok(self, op):
        i = self.order[op.name]
        live = {self.root(s) for o in self.ir.ops[i + 1:] for s in o.srcs if self.order[s] <= i}
        # a homed tensor (inside a fused-residual z / concat buffer) crosses the cut as its whole home buffer
        return (live == {op.name} and op.kind != "slice" and (op.name not in self.homes or CUT_HOMES)
                and self.ir.t[op.name].dtype == "int8")

    # -- buffers
    def _alloc(self, lines, name, t, batch, blocks=None, dtype=None):
        lines.append(f'        {name} = A.alloc_buffer(({batch}, {t.h}, {t.w}, {blocks or t.c // 64}), '
                     f'"{DT[dtype or t.dtype]}", scope=A.L1)')

    def dst(self, lines, var, t, batch, sfx):
        """where op output t is written: (buffer, block offset); allocates on first use."""
        ti = self.ir.t[t]
        if t in self.homes:
            key, off, total = self.homes[t]
            name = key + sfx
            if name not in self.allocated:
                self._alloc(lines, name, ti, batch, total)
                self.allocated.add(name)
            var[t] = (name, off, total)
            return name, off
        name = t + sfx
        self._alloc(lines, name, ti, batch)
        var[t] = (name, 0, ti.c // 64)
        return name, 0

    def place(self, lines, var, t, buf, batch, sfx):
        """an op that cannot write at an offset produced t into its own buffer `buf`: move it home."""
        if t in self.homes:
            d, off = self.dst(lines, var, t, batch, sfx)
            lines.append(f"        axol.atomic.strided_write({d}, {buf}, offset={off}, dim=3)")
        else:
            var[t] = (buf, 0, self.ir.t[t].c // 64)

    def plain(self, var, t):
        buf, off, total = var[t]
        assert t not in self.homes and off == 0 and total == max(1, self.ir.t[t].c // 64), \
            f"{t} lives in a slot; needs a plain buffer"
        return buf

    # -- ops
    def emit(self, ops, batch, lines, var, sfx, base=0, bb=None):
        ns, ir = self.ns, self.ir
        for op in ops:
            self._emit_op(op, batch, lines, var, sfx)
            if op.name in ir.outputs:  # into its DDR output at this group's images
                o = f"out{ir.outputs.index(op.name)}"
                if batch == bb:
                    lines.append(f"        axol.atomic.copy({self.plain(var, op.name)}, output={o})")
                else:
                    lines.append(f"        axol.atomic.strided_write({o}, {self.plain(var, op.name)}, offset={base}, dim=0)")

    def _emit_op(self, op, batch, lines, var, sfx):
        ns, ir = self.ns, self.ir
        if True:
            a, n = op.a, op.name
            if op.kind == "conv" and a["stem"]:
                ns[f"W_{n}"] = stem_weight_sw(a["w"])
                ns[f"M_{n}"], ns[f"B_{n}"] = a["m"], a["b"]
                chain = self._chain(op)
                st = a["stem"]
                lines.append(f"        {n}{sfx} = cdc.convolution_dpu_chain({self.plain(var, op.srcs[0])}, W_{n}, "
                             f"stride=(2, 1), padding=(0, 0), chain={chain}, icr_factor=8, swicr=True, "
                             f"output=BufferInfo(shape=({batch}, {st['oh']}, {st['ow']}, 1), dtype='int8x64'))")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "conv":
                self._conv(op, batch, lines, var, sfx)
            elif op.kind == "convT":  # one 1x1 conv per output phase (dy, dx), strided into the output
                k = a["stride"]
                sbuf, soff, total = var[op.srcs[0]]
                d, doff = self.dst(lines, var, n, batch, sfx)
                ns[f"M_{n}"] = a["m"]
                for dy in range(k):
                    for dx in range(k):
                        tag = f"{n}_{dy}{dx}"
                        ns[f"W_{tag}"] = pack_weight(widen(a["w"][:, :, dy:dy + 1, dx:dx + 1], soff, total), 1, 1)
                        ns[f"M_{tag}"], ns[f"B_{tag}"] = a["m"], a["b"][:, dy, dx].copy()
                        lines.append(f"        fused_conv.slot_conv({sbuf}, W_{tag}, (1, 1), (1, 1), (0, 0), "
                                     f"{self._chain(op, tag)}, 1, {d}, {doff}, out_stride={k}, out_py={dy}, out_px={dx})")
            elif op.kind == "convres":
                src, idn = op.srcs
                zb, zoff, total = var[src]
                assert zoff == 0 and var[idn][0] == zb, f"{n}: src/identity not in one z"
                cb = ir.t[src].c // 64
                mb = a["rows"] is not None
                ns[f"W_{n}"] = fused_conv.pack_res_weight(a["w"], a["kparts"], cb, a["rows"])
                ns[f"M_{n}"], ns[f"B_{n}"] = a["m"], a["b"]
                d, doff = self.dst(lines, var, n, batch, sfx)
                lines.append(f"        fused_conv.res_conv({zb}, W_{n}, {self._chain(op)}, {a['kparts'].shape[0]}, "
                             f"{cb}, {d}, {doff}, {int(mb)})")
            elif op.kind == "maxpool":
                p = a["p"]
                lines.append(f"        {n}{sfx} = axol.atomic.pool({self.plain(var, op.srcs[0])}, pool_type=PoolType.MAX, "
                             f"kernel=({a['k']}, {a['k']}), stride=({a['s']}, {a['s']}), dilation=(1, 1), "
                             f"padding=({p}, {p}), output=BufferInfo(dtype='int8x64'))")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "add":
                idn, br = a.get("identity"), a.get("branch")
                if idn is None:
                    idn, br = sorted(op.srcs, key=lambda s: ir.t[s].dtype != "int8")
                ib = self.plain(var, idn)
                if self.last_use[self.root(idn)] != self.order[n] or idn in ir.outputs or self.root(idn) != idn:
                    t = ir.t[idn]
                    self._alloc(lines, f"{n}_id{sfx}", t, batch)
                    lines.append(f"        axol.atomic.copy({ib}, output={n}_id{sfx})")
                    ib = f"{n}_id{sfx}"
                lines.append(f"        add_op({ib}, {self._float_rhs(lines, var, br, batch, sfx)})")
                self.place(lines, var, n, ib, batch, sfx)
            elif op.kind == "upsample":
                f = a["scale"]
                lines.append(f"        {n}{sfx} = axol.atomic.upsample_nearest2d({self.plain(var, op.srcs[0])}, "
                             f"scale_factor=({f}, {f}), output=BufferInfo(dtype='int8x64'))")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "concat":
                key = f"cat_{n}"
                name = key + sfx
                if name not in self.allocated:
                    self._alloc(lines, name, ir.t[n], batch)
                    self.allocated.add(name)
                for s_, off in zip(op.srcs, a["offs"]):
                    if self.homes.get(s_, (None,))[0] != key:
                        lines.append(f"        axol.atomic.strided_write({name}, {self.plain(var, s_)}, offset={off}, dim=3)")
                var[n] = (name, 0, ir.t[n].c // 64)
            elif op.kind == "gap":
                t = ir.t[op.srcs[0]]
                lines.append(f'        {n}_in{sfx} = A.alloc_buffer(({batch}, {t.h}, {t.w}, {t.c // 64}), "int8x64", scope=A.L2)')
                lines.append(f"        axol.atomic.copy({self.plain(var, op.srcs[0])}, output={n}_in{sfx})")
                avg = f"{n}{sfx}" if a.get("out", "float32") == "float32" else f"{n}_avg{sfx}"
                lines.append(f"        {avg} = axol.core.dwpu_pool({n}_in{sfx}, pool_type=DwpuPoolType.AVERAGE, "
                             f"kernel=({t.h}, {t.w}), stride=(1, 1), dilation=(1, 1), padding=(0, 0))")
                if a.get("out", "float32") == "int8":  # max(avg, avg) = avg, then [add 128] [mul scale] -> int8
                    self._alloc(lines, f"{n}_f{sfx}", ir.t[n], batch, dtype="float32")
                    lines.append(f"        axol.atomic.copy({avg}, output={n}_f{sfx})")
                    chain = ([f"cdc.add(128.0)"] if a["in_off"] else []) + [f"cdc.mul({float(a['scale'])!r})"]
                    self._alloc(lines, f"{n}{sfx}", ir.t[n], batch)
                    lines.append(f"        fused_conv.binary_chain({n}_f{sfx}, {n}_f{sfx}, cdc.ElementwiseOp.MAX, "
                                 f"[{', '.join(chain)}], {n}{sfx})")
                var[n] = (f"{n}{sfx}", 0, ir.t[n].c // 64)
            elif op.kind == "slice":
                var[n] = var[op.srcs[0]]
            elif op.kind == "dilate":  # fill, then an identity 1x1 conv writing input pixel (i, j) to (lo + s i, lo + s j)
                t = ir.t[n]
                cb = t.c // 64
                lines.append(f"        {n}{sfx} = axol.atomic.full(size=({batch}, {t.h}, {t.w}, {cb}), fill_value={a['fill']}, "
                             f"output=BufferInfo(dtype='int8x64', scope=A.L1))")
                ns[f"W_{n}"] = pack_weight(np.eye(t.c, dtype=np.int8)[:, :, None, None], 1, 1)
                ns[f"M_{n}"] = np.ones(t.c, np.float32)
                lines.append(f"        fused_conv.slot_conv({self.plain(var, op.srcs[0])}, W_{n}, (1, 1), (1, 1), (0, 0), "
                             f"[cdc.mul(M_{n})], 1, {n}{sfx}, 0, out_stride={a['s']}, out_py={a['lo']}, out_px={a['lo']})")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "attn":  # the SDK's fused SDPA kernel, one call per head on (B, 1, H*W, D/64) views
                qt, kt, t = ir.t[op.srcs[0]], ir.t[op.srcs[1]], ir.t[n]
                heads = a["heads"]
                nq, nk = qt.h * qt.w, kt.h * kt.w
                ctx = -(-nk // 64) * 64
                qb, vb = qt.c // 64 // heads, t.c // 64 // heads
                bc = lambda x: np.full((1, 1, 1, 1, 64), x, np.float32)
                mask = np.zeros((nq, ctx // 64, 64), np.int8)
                mask.reshape(nq, ctx)[:, nk:] = -127
                oq = np.zeros((2 * vb, 64), np.float32)
                oq[0::2] = np.broadcast_to(np.asarray(a["out_scale"], np.float32), (vb * 64,)).reshape(vb, 64)
                ns.update({f"SDQ_{n}": bc(a["scale"]), f"EXP_{n}": np.stack([l.table() for l in a["exp_l"]]),
                           f"INV_{n}": np.stack([l.table() for l in nn.inv_luts(float(ctx))]),
                           f"WQ_{n}": bc(127.0), f"ODQ_{n}": bc(1 / 127.0), f"ZP_{n}": bc(0.0),
                           f"QMIN_{n}": bc(-128.0), f"QMAX_{n}": bc(127.0), f"MASK_{n}": mask, f"OQ_{n}": oq})
                self._alloc(lines, f"{n}{sfx}", t, batch)
                c = lambda k, dt="float32x64": f'A.alloc_constant({k}_{n}, "{dt}")'
                for h in range(heads):
                    views = []
                    for j, (s_, nb, cnt) in enumerate(zip(op.srcs, (qb, qb, vb), (nq, nk, nk))):
                        b_ = self.plain(var, s_)
                        if heads > 1:
                            lines.append(f"        {n}_s{h}{j}{sfx} = axol.atomic.slice({b_}, dim=3, start={h * nb}, end={(h + 1) * nb})")
                            b_ = f"{n}_s{h}{j}{sfx}"
                        lines.append(f"        {n}_r{h}{j}{sfx} = axol.atomic.reshape({b_}, shape=({batch}, 1, {cnt}, {nb}))")
                        v_ = f"{n}_r{h}{j}{sfx}"
                        if j and ctx > nk:
                            lines.append(f"        {n}_p{h}{j}{sfx} = axol.aten.constant_pad_nd({v_}, (0, 0, 0, {ctx - nk}), 0)")
                            v_ = f"{n}_p{h}{j}{sfx}"
                        views.append(v_)
                    lines.append(f"        {n}_o{h}{sfx} = axol.core.scaled_dot_product_attention({', '.join(views)}, {c('SDQ')}, "
                                 f"{c('EXP')}, {c('INV')}, {c('WQ')}, {c('ZP')}, {c('QMIN')}, {c('QMAX')}, {c('ODQ')}, "
                                 f"{c('ZP')}, {c('ZP')}, {c('MASK', 'int8x64')}, is_causal=False, scale=1.0, "
                                 f"use_newton_raphson=True, neg_exp_method=ChainedLUTMethod.ADDITIVE, "
                                 f"inv_method=ChainedLUTMethod.ADDITIVE, attention_output_quantizer={c('OQ')})")
                    lines.append(f"        {n}_o4{h}{sfx} = axol.atomic.reshape({n}_o{h}{sfx}, shape=({batch}, {t.h}, {t.w}, {vb}))")
                    if heads > 1:
                        lines.append(f"        axol.atomic.strided_write({n}{sfx}, {n}_o4{h}{sfx}, offset={h * vb}, dim=3)")
                    else:
                        lines.append(f"        axol.atomic.copy({n}_o4{h}{sfx}, output={n}{sfx})")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "edgepad":  # replicate the border pixel: along W, then along H
                x_, ti = self.plain(var, op.srcs[0]), ir.t[op.srcs[0]]
                cb = ti.c // 64
                lines.append(f'        {n}_w{sfx} = A.alloc_buffer(({batch}, {ti.h}, {ti.w + 2}, {cb}), "int8x64", scope=A.L1)')
                for src_, off in ((x_, 1), (f"axol.atomic.slice({x_}, dim=2, start=0, end=1)", 0),
                                  (f"axol.atomic.slice({x_}, dim=2, start={ti.w - 1}, end={ti.w})", ti.w + 1)):
                    lines.append(f"        axol.atomic.strided_write({n}_w{sfx}, {src_}, offset={off}, dim=2)")
                self._alloc(lines, f"{n}{sfx}", ir.t[n], batch)
                for src_, off in ((f"{n}_w{sfx}", 1), (f"axol.atomic.slice({n}_w{sfx}, dim=1, start=0, end=1)", 0),
                                  (f"axol.atomic.slice({n}_w{sfx}, dim=1, start={ti.h - 1}, end={ti.h})", ti.h + 1)):
                    lines.append(f"        axol.atomic.strided_write({n}{sfx}, {src_}, offset={off}, dim=1)")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "rsup":  # s^2 depthwise phase convs, each written to (s*i + ry, s*j + rx)
                # each phase's 3x3 kernel has one nonzero 2x2 window at (oy, ox): a 2x2 conv on the padded input's
                # (H + 1) x (W + 1) view at (oy, ox) (same accumulator, 4 IMC rows instead of 9)
                sbuf = self.plain(var, op.srcs[0])
                ti = ir.t[op.srcs[0]]
                d, doff = self.dst(lines, var, n, batch, sfx)
                st, c = a["s"], ir.t[n].c
                icr = DW_ICR if ti.w > 3 else 1
                views = {}
                for ry in range(st):
                    for rx in range(st):
                        k3 = a["w"][ry, rx]
                        oy, ox = int(k3[0].any() == 0), int(k3[:, 0].any() == 0)
                        k2 = k3[oy:oy + 2, ox:ox + 2]
                        assert k2.sum() == k3.sum()
                        if (oy, ox) not in views:
                            vy = f"{n}_v{oy}{ox}{sfx}"
                            lines.append(f"        {vy}h = axol.atomic.slice({sbuf}, dim=1, start={oy}, end={oy + ti.h - 1})")
                            lines.append(f"        {vy} = axol.atomic.slice({vy}h, dim=2, start={ox}, end={ox + ti.w - 1})")
                            views[(oy, ox)] = vy
                        w4 = np.tile(k2[None, None], (c, 1, 1, 1))
                        for o0, w_op, i0, nib in group_ops(w4, c):
                            tag = f"{n}_{ry}{rx}_{o0}"
                            ns[f"W_{tag}"] = pack_weight(w_op, icr, 1)
                            ns[f"M_{tag}"] = np.full(64, a["m"], np.float32)
                            lines.append(f"        fused_conv.slot_conv({views[(oy, ox)]}, W_{tag}, (2, 2), (1, 1), (0, 0), "
                                         f"[cdc.mul(M_{tag})], {icr}, {d}, {doff + o0}, dw=1, in_offset={i0}, "
                                         f"in_blocks={nib}, out_stride={st}, out_py={ry}, out_px={rx})")
            elif op.kind == "resize":
                src = ir.t[op.srcs[0]]
                oh, ow = a["out_hw"]
                # the SDK op keeps float32 transposes in its input's scope (64x64 -> 100x100: 8 MiB): not L1 (overflow),
                # not L2 (the executor fails to load: the per-core L2 arena is ~8 MB): card DDR
                lines.append(f'        {n}_in{sfx} = A.alloc_buffer(({batch}, {src.h}, {src.w}, {src.c // 64}), "int8x64", '
                             f'scope=A.{RESIZE_SCOPE})')
                lines.append(f"        axol.atomic.copy({self.plain(var, op.srcs[0])}, output={n}_in{sfx})")
                lines.append(f"        {n}_l2{sfx} = fused_conv.bilinear_resize_tiled({n}_in{sfx}, ({src.h}, {src.w}), ({oh}, {ow}), "
                             f"align_corners={a['align']})")
                self._alloc(lines, f"{n}{sfx}", ir.t[n], batch)
                lines.append(f"        axol.atomic.copy({n}_l2{sfx}, output={n}{sfx})")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            elif op.kind == "mul":
                self._alloc(lines, f"{n}{sfx}", ir.t[n], batch)
                lines.append(f"        fused_conv.binary_chain({self.plain(var, op.srcs[0])}, "
                             f"{self._float_rhs(lines, var, op.srcs[1], batch, sfx)}, "
                             f"cdc.ElementwiseOp.MUL, [cdc.mul({float(a['scale'])!r})], {n}{sfx}, {int(a['bcast'])})")
                self.place(lines, var, n, f"{n}{sfx}", batch, sfx)
            else:
                raise ValueError(op.kind)

    def _float_rhs(self, lines, var, t, batch, sfx):
        """a binary op's IFD1 operand must be float: cast an int8 one to float16 (exact)"""
        buf = self.plain(var, t)
        if self.ir.t[t].dtype != "int8":
            return buf
        self._alloc(lines, f"{t}_h{sfx}", self.ir.t[t], batch, dtype="float16")
        lines.append(f"        axol.atomic.dpu_cast({buf}, output={t}_h{sfx})")
        return f"{t}_h{sfx}"

    def _chain(self, op, tag=None):
        """[mul m] [add b] [relu] [min clip_hi] [lut]: the same order exec_tg applies"""
        a, t = op.a, tag or op.name
        steps = [f"cdc.mul(M_{t})"]
        if a["b"] is not None:
            steps.append(f"cdc.add(B_{t})")
        if a["relu"]:
            steps.append("cdc.relu()")
        if a.get("clip_hi") is not None:
            steps.append(f"cdc.minimum({float(a['clip_hi'])!r})")
        if a.get("lut") is not None:
            self.ns[f"L_{op.name}"] = a["lut"].table()
            steps.append(f"cdc.lut(L_{op.name})")
        return "[" + ", ".join(steps) + "]"

    def _conv(self, op, batch, lines, var, sfx):
        ns, ir, a, n = self.ns, self.ir, op.a, op.name
        sbuf, soff, total = var[op.srcs[0]]
        k, s, p = a["w"].shape[2], a["stride"], a["pad"]
        ns[f"M_{n}"], ns[f"B_{n}"] = a["m"], a["b"]
        if lower.is_dw(op):  # depthwise / grouped: per op a fixed range of input blocks
            sbuf = self.plain(var, op.srcs[0])
            d, doff = self.dst(lines, var, n, batch, sfx)
            # dw_test.py: 56x56 s1 22 -> 14.4 cycles/output PWORD, s2 35 -> 29; stride 4 (3x3) with ICR is wrong
            icr = DW_ICR if ir.t[n].w > 1 and s <= 2 else 1
            gops = sparse_ops(a["w"]) if a.get("blockdiag") else group_ops(a["w"], a["groups"])
            for o0, w_op, i0, nib in gops:
                tag = f"{n}_{o0}"
                ob = w_op.shape[0] // 64
                ns[f"W_{tag}"] = pack_weight(w_op, icr, s)
                ns[f"M_{tag}"] = a["m"][o0 * 64:(o0 + ob) * 64].copy()
                if a["b"] is not None:
                    ns[f"B_{tag}"] = a["b"][o0 * 64:(o0 + ob) * 64].copy()
                lines.append(f"        fused_conv.slot_conv({sbuf}, W_{tag}, ({k}, {k}), ({s}, {s}), ({p}, {p}), "
                             f"{self._chain(op, tag)}, {icr}, {d}, {doff + o0}, dw=1, pad_val={a['pad_val']}, "
                             f"in_offset={i0}, in_blocks={nib})")
            return
        w = widen(a["w"], soff, total)
        d, doff = self.dst(lines, var, n, batch, sfx)
        if a["rows"] is not None and k == 1 and s == 1:
            assert total >= 2, f"{n}: MVM bias on a 1-block input"
            ns[f"W_{n}"] = fused_conv.pack_1x1_bias(w, a["rows"])
            lines.append(f"        fused_conv.conv1x1_bias({sbuf}, W_{n}, {self._chain(op)}, {d}, {doff})")
        elif a["rows"] is not None and k == 1:
            wp = fused_conv.append_bias(pack_weight(w, 1, s), a["rows"])
            per = max(1, CHUNK // int(np.prod(wp.shape[1:])))  # <= 1 MiB per chunk (L1 staging)
            for c0 in range(0, wp.shape[0], per):
                ns[f"W_{n}_{c0}"] = wp[c0:c0 + per].copy()
                ns[f"M_{n}_{c0}"] = a["m"][c0 * 64:(c0 + per) * 64].copy()
                lines.append(f"        fused_conv.slot_conv({sbuf}, W_{n}_{c0}, (1, 1), ({s}, {s}), (0, 0), "
                             f"{self._chain(op, f'{n}_{c0}')}, 1, {d}, {doff + c0}, 1)")
        else:
            icr = 2 if k == 3 and s == 1 and ir.t[n].h >= 56 else 1
            wp = pack_weight(w, icr, s)
            lim = CHUNK if s > 1 else CHUNK_S1
            per = wp.shape[0] if icr > 1 or wp.size <= lim else max(1, CHUNK // int(np.prod(wp.shape[1:])))
            for c0 in range(0, wp.shape[0], per):  # big weights in <= CHUNK output-block chunks (L1 staging)
                tag = n if per >= wp.shape[0] else f"{n}_{c0}"
                ns[f"W_{tag}"] = wp[c0:c0 + per].copy()
                ns[f"M_{tag}"] = a["m"][c0 * 64:(c0 + per) * 64].copy()
                if a["b"] is not None:
                    ns[f"B_{tag}"] = a["b"][c0 * 64:(c0 + per) * 64].copy()
                lines.append(f"        fused_conv.slot_conv({sbuf}, W_{tag}, ({k}, {k}), ({s}, {s}), ({p}, {p}), "
                             f"{self._chain(op, tag)}, {icr}, {d}, {doff + c0}, 0, 0, {a['pad_val']})")

    # -- program
    def source(self, bb, half):
        ir = self.ir
        self.allocated = set()
        segs = self.segments(bb, half)
        self.segs = segs
        x = ir.ops[0].name
        tx = ir.t[x]
        xs = (tx.h, tx.w, tx.c // 64)
        if ir.ops[0].a["layout"] == "stem":
            a = ir.ops[0].a
            xs = (a["rows"], a["cols"] // 16, 1)
        self.xs = xs
        lines = ["@A.ir_module", "class Net:", "    @A.prim_func",
                 f'    def main(x: A.Buffer(({bb}, {xs[0]}, {xs[1]}, {xs[2]}), "int8x64", scope=A.DDR)):']
        for k, name in enumerate(ir.outputs):
            to = ir.t[name]
            lines.append(f'        out{k} = A.alloc_buffer(({bb}, {to.h}, {to.w}, {to.c // 64}), "{DT[to.dtype]}", scope=A.DDR)')

        def run_seg(i, base):
            """emit segment i for images [base, base + batch_i); -> var of its output tensor"""
            ops, batch = segs[i]
            sfx = f"_s{i}_{base}"
            var = {}
            if i == 0:
                lines.append(f'        x{sfx} = A.alloc_buffer(({batch}, {xs[0]}, {xs[1]}, {xs[2]}), "int8x64", scope=A.L1)')
                lines.append(f"        axol.atomic.copy(x[{base}:{base + batch}, 0:{xs[0]}, 0:{xs[1]}, 0:{xs[2]}], output=x{sfx})")
                var[x] = (f"x{sfx}", 0, xs[2])
            else:
                prev_ops, pb = segs[i - 1]
                t = prev_ops[-1].name
                ti = ir.t[t]
                key, off, total = self.homes.get(t, (None, 0, ti.c // 64))
                mid = f"mid{sfx}"
                lines.append(f'        {mid} = A.alloc_buffer(({batch}, {ti.h}, {ti.w}, {total}), "int8x64", scope=A.L2)')
                for g in range(batch // pb):
                    v = run_seg(i - 1, base + g * pb)
                    lines.append(f"        axol.atomic.strided_write({mid}, {v}, offset={g * pb}, dim=0)")
                l1 = f"{key}{sfx}" if key else f"{mid}_l1"  # a home buffer keeps its name: later ops write into it
                self._alloc(lines, l1, ti, batch, total)
                if key:
                    self.allocated.add(l1)
                lines.append(f"        axol.atomic.copy({mid}, output={l1})")
                var[t] = (l1, off, total)
            self.emit(ops, batch, lines, var, sfx, base, bb)
            if i == len(segs) - 1:
                return None
            last = ops[-1].name
            return var[last][0] if last in self.homes else self.plain(var, last)

        assert bb % segs[-1][1] == 0 and all(segs[j + 1][1] % segs[j][1] == 0 for j in range(len(segs) - 1)), segs
        for base in range(0, bb, segs[-1][1]):  # the last segment may run on fewer than bb images at a time
            run_seg(len(segs) - 1, base)
        lines.append(f"        A.output({', '.join(f'out{k}' for k in range(len(ir.outputs)))})")
        return "\n".join(lines) + "\n"


def build(ir, bb, half, tag="net"):
    """compile; when L1 overflows, retry with the 28..55 px batch (B28) halved, then with every segment batch capped
    at half the previous cap"""
    global B28
    if os.environ.get("REUSE") == "1" and (WORK / f"{tag}_ddr.axm").exists():
        return WORK / f"{tag}_ddr.axm", None
    cap = int(os.environ.get("MAXB", bb))
    while True:
        try:
            return _build(ir, bb, half, tag, cap)
        except Exception as e:  # the memory planner: "INFEASIBLE" / "extent ... exceeds memory size"
            msg = str(e) + repr(e.__cause__)
            if cap == 1 or not ("INFEASIBLE" in msg or "exceeds memory size" in msg or "co-live" in msg
                                or "Failed to enforce memory constraint" in msg):
                raise
            if B28 > 1:
                B28 //= 2
                print(f"{tag}: L1 overflow, retrying with B28 = {B28}", flush=True)
                continue
            cap //= 2
            print(f"{tag}: L1 overflow, retrying with segment batches <= {cap}", flush=True)


def _build(ir, bb, half, tag, cap):
    set_pad_value(0)  # the pad value is per conv (slot_conv pad_val)
    from axelera.compiler.axten.ops.vision.bilinear_resize import bilinear_resize
    from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod
    ns = dict(A=A, axol=axol, cdc=cdc, add_op=add_op, fused_conv=fused_conv, PoolType=PoolType,
              DwpuPoolType=DwpuPoolType, BufferInfo=BufferInfo, bilinear_resize=bilinear_resize,
              ChainedLUTMethod=ChainedLUTMethod)
    em = Emitter(ir, ns, cap)
    src = em.source(bb, half)
    print("segments:", [(s[0][0].name, s[0][-1].name, s[1]) for s in em.segs], flush=True)
    path = WORK / f"{tag}_src.py"
    path.write_text(src)
    exec(compile(src, str(path), "exec"), ns)
    t0 = time.time()
    axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / tag, clean_output_dir=True,
                                             generation=HardwareGeneration.OMEGA, num_cores=1))
    patched = WORK / f"{tag}_ddr.axm"  # constant pool -> card DDR (it exceeds L2)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "axm_pool.py"), str(axm), str(patched),
                    "l2_constant", "ddr"], check=True, stdout=subprocess.DEVNULL)
    print(f"{tag}: {len(ir.ops)} ops compiled in {time.time() - t0:.0f} s", flush=True)
    return patched, em


# ----------------------------------------------------------------------------- run
class Runner:
    """One core, one program: bb images in, bb outputs out. double_buffer: call k returns call k - 2's output."""
    LAG = 2
    NP = {"float32": np.float32, "float16": np.float16, "int8": np.int8}

    def __init__(self, ctx, model, ir, bb):
        conn = ctx.device_connect(None, num_sub_devices=1)
        self.inst = conn.load_model_instance(model, num_sub_devices=1, aipu_cores=1, double_buffer=1)
        self.bb = bb
        self.tis = [ir.t[n] for n in ir.outputs]
        self.outs = [np.zeros((bb, t.h, t.w, t.c // 64, 64), self.NP[t.dtype]) for t in self.tis]

    def _real(self, o, t):
        o = o.reshape(self.bb, t.h, t.w, -1)[..., t.cmap]
        return (o.reshape(self.bb, -1) if t.dtype == "float32" and t.h * t.w == 1 else o).copy()

    def __call__(self, xp, flush=True):
        """-> one array per output (a list when the graph has several)"""
        chunks = [np.ascontiguousarray(xp[i:i + self.bb]) for i in range(0, len(xp), self.bb)]
        res = []
        for c in chunks + ([chunks[-1]] * self.LAG if flush else []):
            self.inst.run([c], self.outs)
            res.append([self._real(o, t) for o, t in zip(self.outs, self.tis)])
        res = res[self.LAG:] if flush else res
        out = [np.concatenate([r[k] for r in res]) for k in range(len(self.outs))]
        return out[0] if len(out) == 1 else out


def main():
    d = pickle.load(open(sys.argv[1], "rb"))
    ir, img, ref = d["ir"], d["img"], d["ref"]
    if "outputs" not in ir.__dict__:  # pickles from before multi-output IRs
        ir.outputs = [ir.__dict__.pop("output")]
    bb, half = int(os.environ.get("BB", "8")), int(os.environ.get("HALF", "4"))
    assert len(img) % bb == 0, f"{len(img)} images, BB={bb}"
    upto = os.environ.get("UPTO")  # profiling: only the ops up to this tensor (no exactness check)
    if upto:
        i = next(j for j, op in enumerate(ir.ops) if op.name == upto)
        ir.ops, ir.outputs = ir.ops[:i + 1], [upto]
        ir.t[upto].off = False
    model, _ = build(ir, bb, half, os.environ.get("TAG", "net"))
    ctx = Context()
    m = ctx.load_model(str(model))
    run = Runner(ctx, m, ir, bb)
    xp = lower.pack_input(ir, img)
    got = run(xp)
    if upto:
        ref = got
    gl, rl = (got, ref) if isinstance(got, list) else ([got], [ref])
    for k, (g_, r_) in enumerate(zip(gl, rl)):
        print(f"device output {k} {g_.shape}: bit-exact vs tinygrad (lowered IR) {np.array_equal(g_, r_)} "
              f"(max |diff| {np.abs(g_.astype(np.float64) - r_).max()})", flush=True)
    dev = ctx.list_devices()[0]
    ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
    xs = xp[:bb]
    for _ in range(6):
        run(xs, flush=False)
    cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles", ctx.device_peek_log(dev, "aicore0")))
    if cyc:
        print(f"device {cyc[len(cyc) // 2] / 800 / bb:.0f} us/image (1 core)", flush=True)
    T, R = int(os.environ.get("THREADS", "4")), int(os.environ.get("R", "10"))
    runs = [run] + [Runner(ctx, m, ir, bb) for _ in range(T - 1)]
    for r in runs:
        r(xs)

    def work(r):
        for _ in range(R):
            r(xs, flush=False)
    th = [threading.Thread(target=work, args=(r,)) for r in runs]
    t = time.perf_counter(); [h.start() for h in th]; [h.join() for h in th]
    print(f"{T} cores: {R * T * bb / (time.perf_counter() - t):.0f} images/s", flush=True)


if __name__ == "__main__":
    main()
