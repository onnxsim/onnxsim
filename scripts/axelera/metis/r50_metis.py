#!/usr/bin/env python3
"""Run the quantized ResNet-50 of r50q.py on the Metis with hand-written AxScript programs:
stage A (stem .. layer2) at batch 1 and stage B (layer3 .. logits) at batch BB, built from the same
parameter file the tinygrad model (r50_tg.py) loads. Checks the device logits against the numpy reference
and (TG=1) against tinygrad, bit for bit, then measures throughput.

Usage: r50_metis.py PARAMS.npz   env: BB (stage-B batch, 4), N (images, 8), THREADS (4), R (rounds, 10),
                                      TG=1 (also run tinygrad), FUSE=1 (residual add fused into conv c)
"""
import os, re, statistics, sys, tempfile, threading, time, json, subprocess
from pathlib import Path

import numpy as np

import r50q
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.axol import atomic
from axelera.compiler.alto.axol.atomic.pooling import PoolType
from axelera.compiler.alto.axol.core.dwpu_pooling import DwpuPoolType
from axelera.compiler.alto.axol.utils import calculate_convolution_output_shape
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.alto.compiler.op_registry import BufferInfo
from axelera.compiler.axten.ops.vision import binary_dpu_chain as bdc
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.config import HardwareGeneration
from axelera.runtime import Context
import fused_conv

WORK = (Path(os.environ["WORKDIR"]) if os.environ.get("WORKDIR") else
        Path(tempfile.mkdtemp(prefix="r50m-", dir=os.path.expanduser("~/layerprof"))))

def alto_opts():
    """extra AltoConfig fields from env ALTO="k=v,k=v" (ints/bools/floats)"""
    out = {}
    for kv in filter(None, os.environ.get("ALTO", "").split(",")):
        k, v = kv.split("=")
        out[k] = {"true": True, "false": False}.get(v.lower(), None)
        if out[k] is None:
            out[k] = float(v) if "." in v else int(v)
    return out

# chain-constant scope: L2 when set (CP_L2=1); per-conv constants in L1 are static, so a program with
# four stage-A copies would hold four sets of them in L1
CP_SCOPE = __import__("axelera.compiler.alto.script", fromlist=["L2"]).L2 if __import__("os").environ.get("CP_L2") == "1" else None


ICR = {"l1": 2}  # dense-kernel ICR factor for the 3x3 convs of a layer (measured: helps layer1 only)


# ----------------------------------------------------------------------------- weight layouts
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


def stem_weight_sw(wu):
    """(64,4,7,7) -> swICR (8 replicas, kh 7, 2 packed columns, 64 packed channels, 64 oc): replica r
    computes output x = 8j + r, whose window starts at packed pixel 16j + 2r."""
    out = np.zeros((8, 7, 2, 64, 64), np.int8)
    for r in range(8):
        for kxp in range(2):
            for p in range(16):
                kx = 16 * kxp + p - 2 * r
                if 0 <= kx < 7:
                    out[r, :, kxp, p * 4:p * 4 + 4, :] = wu[:, :, :, kx].transpose(2, 1, 0)
    return out


def stem_input_sw(img, fuse=()):
    u = r50q.stem_unpacked(img, fuse)
    return u.reshape(u.shape[0], r50q.SW_ROWS, r50q.SW_COLS, 1, 64)


# ----------------------------------------------------------------------------- device ops
def set_pad_value(v):
    """The SDK's IFD0 load pads with int8 0; PADNEG needs -128. Patched at module level (every padded conv
    in this net is a 3x3 b conv, whose input is offset-stored under PADNEG). Takes effect at lowering."""
    orig = getattr(cdc, "_orig_build_ifd_load", None) or cdc._build_ifd_load
    cdc._orig_build_ifd_load = orig
    if v == 0:
        cdc._build_ifd_load = orig
        return

    def load(*a, **k):
        r = orig(*a, **k)
        return A.if_then_else(r.args[0], r.args[1], A.Broadcast(A.int8(v), 64))
    cdc._build_ifd_load = load


def conv_op(data, wpk, kernel, stride, padding, chain, icr, out_dtype="int8x64"):
    """conv + DPU chain; with icr > 1 the IMC gets the widened, replicated weight while the op is told
    the ORIGINAL kernel window (the axten wrapper cannot express that)."""
    weight = A.alloc_constant(wpk, dtype="int8x64")
    if icr == 1 and CP_SCOPE is None:
        return cdc.convolution_dpu_chain(data, weight, stride=stride, padding=padding, chain=chain,
                                         output_dtype=out_dtype)
    ob_total = wpk.shape[0]
    rows = int(np.prod(wpk.shape[1:-1])) // 64
    cout = ob_total // icr * 64
    spatial = tuple(int(d) for d in data.shape[1:-1])
    spec, cparams, _ = cdc.compile_chain(chain, cout)
    out = BufferInfo(shape=calculate_convolution_output_shape(int(data.shape[0]), cout, kernel, spatial,
                                                              stride, padding, (1, 1)),
                     dtype=out_dtype, scope=data.scope())
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=CP_SCOPE or data.scope())
    rw = A.alloc_buffer((ob_total, rows * 64), "int8x64", data=weight.data)
    imc = A.alloc_imc((rows, ob_total))
    atomic.load_imc(rw, imc, input_is_transposed=True)
    return cdc.atomic_convolution_dpu_chain(
        data, imc, dimensionality=2, batch_size=int(data.shape[0]), input_channels=int(data.shape[-1]) * 64,
        output_channels=cout, spatial_dims=spatial, kernel_window=kernel, stride=stride,
        dilation=(1, 1), padding=padding, icr_factor=icr, swicr=False, output=out,
        chain=spec, chain_params=cp, lut_params=None)


def add_op(identity_i8, branch_f16):
    """Block output = clip(identity + branch), written over the identity buffer (dead after the add)."""
    bdc.binary_dpu_chain(identity_i8, branch_f16, chain=[], output=identity_i8)


def build_source(ops, shapes, ns, batch):
    """AxScript module source for `ops` (the prim_func body is PARSED, so it is emitted as text)."""
    src0 = ops[0][2]
    H, W, CB = shapes[src0]
    lines = ["@A.ir_module", "class Net:", "    @A.prim_func",
             f'    def main(x: A.Buffer(({batch}, {H}, {W}, {CB}), "int8x64", scope=A.DDR)):',
             f'        x_l1 = A.alloc_buffer(({batch}, {H}, {W}, {CB}), "int8x64", scope=A.L1)',
             "        axol.atomic.copy(x, output=x_l1)"]
    var = {src0: "x_l1"}
    emit(ops, shapes, ns, batch, lines, var, "")
    finish(ops, shapes, batch, lines, var)
    return "\n".join(lines) + "\n"


def build_joined_source(ops_a, ops_b, shapes, ns, bb):
    """ONE program for bb images: stage A emitted once per image (batch 1, so its L1 working set stays one
    image), each result written into slot b of stage B's batch buffer on the card (strided_write), then
    stage B at batch bb. One host call per bb images, no stage-A output round trip."""
    H, W, CB = shapes["x"]
    # ONE batched input (separate per-image inputs cost ~0.4 ms of host time each per call, io_bench.py)
    args = f'x: A.Buffer(({bb}, {H}, {W}, {CB}), "int8x64", scope=A.DDR)'
    mh, mw, mcb = shapes[r50q.STAGE_A_END]
    lines = ["@A.ir_module", "class Net:", "    @A.prim_func", f"    def main({args}):",
             # the stage-B batch buffer lives through every stage-A pass: keep it in L2 (L1 is 4 MiB)
             f'        mid = A.alloc_buffer(({bb}, {mh}, {mw}, {mcb}), "int8x64", scope=A.L2)']
    for b in range(bb):
        lines += [f'        x_l1_{b} = A.alloc_buffer((1, {H}, {W}, {CB}), "int8x64", scope=A.L1)',
                  f"        axol.atomic.copy(x[{b}:{b + 1}, 0:{H}, 0:{W}, 0:{CB}], output=x_l1_{b})"]
        var = {"x": f"x_l1_{b}"}
        emit(ops_a, shapes, ns, 1, lines, var, f"_{b}")
        lines.append(f"        axol.atomic.strided_write(mid, {var[r50q.STAGE_A_END]}, offset={b}, dim=0)")
    lines += [f'        mid_l1 = A.alloc_buffer(({bb}, {mh}, {mw}, {mcb}), "int8x64", scope=A.L1)',
              "        axol.atomic.copy(mid, output=mid_l1)"]
    var = {r50q.STAGE_A_END: "mid_l1"}
    emit(ops_b, shapes, ns, bb, lines, var, "")
    finish(ops_b, shapes, bb, lines, var)
    return "\n".join(lines) + "\n"


SPLIT_AT = "l3_5o"  # grouped program: stage A + layer3 per group of `half` images, layer4 .. logits on all


def build_grouped_source(ops_a, ops_b, shapes, ns, bb, half):
    """ONE program for bb images in groups of `half`: per group, stage A per image -> mid (L2) -> layer3 at
    batch `half` (L1 cannot hold layer3 at batch 8) -> strided_write into `big` (L2); then layer4, fc and
    the pool at batch bb, so layer4/fc weights (IMC-load bound) are loaded once per bb images."""
    H, W, CB = shapes["x"]
    i = next(j for j, op in enumerate(ops_b) if op[1] == SPLIT_AT) + 1
    ops_b1, ops_b2 = ops_b[:i], ops_b[i:]
    mh, mw, mcb = shapes[r50q.STAGE_A_END]
    sh, sw, scb = shapes[SPLIT_AT]
    lines = ["@A.ir_module", "class Net:", "    @A.prim_func",
             f'    def main(x: A.Buffer(({bb}, {H}, {W}, {CB}), "int8x64", scope=A.DDR)):',
             f'        big = A.alloc_buffer(({bb}, {sh}, {sw}, {scb}), "int8x64", scope=A.L2)']
    for g in range(bb // half):
        lines.append(f'        mid_{g} = A.alloc_buffer(({half}, {mh}, {mw}, {mcb}), "int8x64", scope=A.L2)')
        for b in range(half):
            n = g * half + b
            lines += [f'        x_l1_{n} = A.alloc_buffer((1, {H}, {W}, {CB}), "int8x64", scope=A.L1)',
                      f"        axol.atomic.copy(x[{n}:{n + 1}, 0:{H}, 0:{W}, 0:{CB}], output=x_l1_{n})"]
            var = {"x": f"x_l1_{n}"}
            emit(ops_a, shapes, ns, 1, lines, var, f"_{n}")
            lines.append(f"        axol.atomic.strided_write(mid_{g}, {var[r50q.STAGE_A_END]}, offset={b}, dim=0)")
        lines += [f'        mid_l1_{g} = A.alloc_buffer(({half}, {mh}, {mw}, {mcb}), "int8x64", scope=A.L1)',
                  f"        axol.atomic.copy(mid_{g}, output=mid_l1_{g})"]
        var = {r50q.STAGE_A_END: f"mid_l1_{g}"}
        emit(ops_b1, shapes, ns, half, lines, var, f"_g{g}")
        lines.append(f"        axol.atomic.strided_write(big, {var[SPLIT_AT]}, offset={g * half}, dim=0)")
    lines += [f'        big_l1 = A.alloc_buffer(({bb}, {sh}, {sw}, {scb}), "int8x64", scope=A.L1)',
              "        axol.atomic.copy(big, output=big_l1)"]
    var = {SPLIT_AT: "big_l1"}
    emit(ops_b2, shapes, ns, bb, lines, var, "")
    finish(ops_b2, shapes, bb, lines, var)
    return "\n".join(lines) + "\n"


def finish(ops, shapes, batch, lines, var):
    last = ops[-1][1]
    oh, ow, ob = shapes[last]
    odt = "float32x64" if ops[-1][0] == "pool" else "int8x64"
    lines += [f'        o = A.alloc_buffer(({batch}, {oh}, {ow}, {ob}), "{odt}", scope=A.DDR)',
              f"        axol.atomic.copy({var[last]}, output=o)", "        A.output(o)"]


def widen_to(w, buf, shapes, src, fuse):
    """zero input channels for the spare block of the mp2 buffer (maxpool output padded to 2 blocks)"""
    if src == "mp" and "mp2" in fuse:
        return np.concatenate([w, np.zeros_like(w)], axis=1)
    return w


def emit(ops, shapes, ns, batch, lines, var, sfx):
    """Append the source lines for `ops`; activation/buffer names get the suffix sfx (one copy per image)."""
    fuse = ns["P"]["_fuse"]
    names = {op[1] for op in ops}
    zslot = {}  # activation -> the z buffer whose identity slot holds it (fused layers, fused_conv.py)

    def zalloc(zname, like, cb):
        h, w_, ob = shapes[like]
        lines.append(f'        {zname} = A.alloc_buffer(({batch}, {h}, {w_}, {cb + ob}), "int8x64", scope=A.L1)')

    for op in ops:
        kind, name = op[0], op[1]
        if kind == "conv" and name[:2] in fuse and name[-1] in "abd":
            # fused layer: z_<block> = [b output | identity]; see fused_conv.py
            _, _, src, ci, co, k, s = op
            w, m, b = ns["P"][name]
            relu, _, _, _ = r50q.epi(name, fuse)
            chain = f"[cdc.mul(P['{name}'][1]), cdc.add(P['{name}'][2])" + (", cdc.relu()]" if relu else "]")
            mb = r50q.mvm_bias(name, fuse)
            if mb:  # bias in the MVM (extra -128 row): the chain is one mul
                assert not relu
                chain = f"[cdc.mul(P['{name}'][1])]"
                rows = r50q.bias_rows(m, b)
            blk = name[:-1]
            prefix = name[:2]
            mid_cb = ns["P"][blk + "b"][0].shape[0] // 64
            zname = f"z_{blk}{sfx}"
            pad = r50q.conv_pad(name, k)
            if name[-1] == "d":  # block 0: identity = d output, into z's identity slot
                zalloc(zname, blk + "o", mid_cb)
                if mb and s == 1:  # stride-1: the res datapath (exact for C >= 2)
                    ns[f"W_{name}"] = fused_conv.pack_1x1_bias(widen_to(w, var[src], shapes, src, fuse), rows)
                    lines.append(f"        fused_conv.conv1x1_bias({var[src]}, W_{name}, {chain}, {zname}, {mid_cb})")
                else:
                    ns[f"W_{name}"] = fused_conv.append_bias(pack_weight(w, 1, s), rows) if mb else pack_weight(w, 1, s)
                    lines.append(f"        fused_conv.slot_conv({var[src]}, W_{name}, (1, 1), ({s}, {s}), (0, 0), {chain}, 1, "
                                 f"{zname}, {mid_cb}, {int(mb)})")
                zslot[name] = zname
                var[name] = zname
                continue
            if name[-1] == "a" and mb:
                h, w_, ob = shapes[name]
                wa = fused_conv.widen_input(w, mid_cb) if src in zslot else widen_to(w, var[src], shapes, src, fuse)
                ns[f"W_{name}"] = fused_conv.pack_1x1_bias(wa, rows)
                lines.append(f'        {name}{sfx} = A.alloc_buffer(({batch}, {h}, {w_}, {ob}), "int8x64", scope=A.L1)')
                lines.append(f"        fused_conv.conv1x1_bias({zslot.get(src, var[src])}, W_{name}, {chain}, {name}{sfx}, 0)")
                var[name] = name + sfx
                continue
            if name[-1] == "a":
                if src in zslot:  # previous block's output sits in the identity slot of z: zero weights on the b slot
                    ns[f"W_{name}"] = pack_weight(fused_conv.widen_input(w, mid_cb), 1, 1)
                    lines.append(f"        {name}{sfx} = conv_op({zslot[src]}, W_{name}, (1, 1), (1, 1), (0, 0), {chain}, 1)")
                else:
                    ns[f"W_{name}"] = pack_weight(w, 1, 1)
                    lines.append(f"        {name}{sfx} = conv_op({var[src]}, W_{name}, (1, 1), (1, 1), (0, 0), {chain}, 1)")
                var[name] = name + sfx
                continue
            # b: 3x3 into slot 0 of this block's z (allocated by d for block 0, by the previous res conv otherwise)
            icr = ICR.get(prefix, 1)
            ns[f"W_{name}"] = pack_weight(w, icr, s)
            lines.append(f"        fused_conv.slot_conv({var[src]}, W_{name}, (3, 3), ({s}, {s}), ({pad}, {pad}), "
                         f"{chain}, {icr}, {zname}, 0)")
            var[name] = zname
            continue
        if kind == "convres":  # conv c + residual add in one datapath, over z
            _, _, src, identity, ci, co, wname = op
            w, m, b = ns["P"][wname]
            blk = wname[:-1]
            cb = w.shape[1] // 64
            n_copies, parts = r50q.res_k(m)
            mb = r50q.mvm_bias(wname, fuse)
            ns[f"W_{wname}"] = fused_conv.pack_res_weight(w, parts, cb, r50q.bias_rows(m, b) if mb else None)
            chain = f"[cdc.mul(P['{wname}'][1])]" if mb else f"[cdc.mul(P['{wname}'][1]), cdc.add(P['{wname}'][2])]"
            nxt = f"{blk[:3]}{int(blk[3:]) + 1}"
            if nxt + "a" in names:  # output -> identity slot of the next block's z
                zalloc(f"z_{nxt}{sfx}", name, cb)
                lines.append(f"        fused_conv.res_conv(z_{blk}{sfx}, W_{wname}, {chain}, {n_copies}, {cb}, z_{nxt}{sfx}, {cb}, {int(mb)})")
                zslot[name] = f"z_{nxt}{sfx}"
                var[name] = f"z_{nxt}{sfx}"
            else:
                h, w_, ob = shapes[name]
                lines.append(f'        {name}{sfx} = A.alloc_buffer(({batch}, {h}, {w_}, {ob}), "int8x64", scope=A.L1)')
                lines.append(f"        fused_conv.res_conv(z_{blk}{sfx}, W_{wname}, {chain}, {n_copies}, {cb}, {name}{sfx}, 0, {int(mb)})")
                var[name] = name + sfx
            continue
        if kind == "conv":
            _, _, src, ci, co, k, s = op
            w, m, b = ns["P"][name]
            relu, f16, _, _ = r50q.epi(name, fuse)
            chain = f"[cdc.mul(P['{name}'][1]), cdc.add(P['{name}'][2])" + (", cdc.relu()]" if relu else "]")
            if name == "stem":
                if "stembias" in fuse:  # the bias comes in through channel 3 (r50q.stem_bias_taps)
                    chain = "[cdc.mul(P['stem'][1])]"
                ns["W_stem"] = stem_weight_sw(w)
                lines.append(f"        stem{sfx} = cdc.convolution_dpu_chain({var[src]}, W_stem, stride=(2, 1), "
                             f"padding=(0, 0), chain={chain}, icr_factor=8, swicr=True, "
                             f"output=BufferInfo(shape=({batch}, 113, 113, 1), dtype='int8x64'))")
            elif r50q.mvm_bias(name, fuse):  # bias as an MVM row (1x1): chain = one mul
                h, w_, ob = shapes[name]
                rows = r50q.bias_rows(m, b)
                dt = "float16x64" if f16 else "int8x64"
                chain = f"[cdc.mul(P['{name}'][1])]"
                lines.append(f'        {name}{sfx} = A.alloc_buffer(({batch}, {h}, {w_}, {ob}), "{dt}", scope=A.L1)')
                if s == 1:
                    ns[f"W_{name}"] = fused_conv.pack_1x1_bias(w, rows)
                    lines.append(f"        fused_conv.conv1x1_bias({var[src]}, W_{name}, {chain}, {name}{sfx}, 0)")
                else:  # strided: slot conv, in output-channel chunks of <= 1 MiB weights (L1 staging)
                    wp = fused_conv.append_bias(pack_weight(w, 1, s), rows)
                    per = max(1, (1 << 20) // (int(np.prod(wp.shape[1:]))))
                    for c0 in range(0, wp.shape[0], per):
                        ns[f"W_{name}_{c0}"] = wp[c0:c0 + per].copy()
                        ns[f"M_{name}_{c0}"] = m[c0 * 64:(c0 + per) * 64].copy()
                        lines.append(f"        fused_conv.slot_conv({var[src]}, W_{name}_{c0}, (1, 1), ({s}, {s}), (0, 0), "
                                     f"[cdc.mul(M_{name}_{c0})], 1, {name}{sfx}, {c0}, 1)")
            elif fused_conv.DPU_RES:  # through the slot op: chain operands DPU-resident
                icr = ICR.get(name[:2], 1) if k == 3 else 1
                ns[f"W_{name}"] = pack_weight(w, icr, s)
                pad = r50q.conv_pad(name, k)
                h, w_, ob = shapes[name]
                dt = "float16x64" if f16 else "int8x64"
                lines.append(f'        {name}{sfx} = A.alloc_buffer(({batch}, {h}, {w_}, {ob}), "{dt}", scope=A.L1)')
                lines.append(f"        fused_conv.slot_conv({var[src]}, W_{name}, ({k}, {k}), ({s}, {s}), ({pad}, {pad}), "
                             f"{chain}, {icr}, {name}{sfx}, 0)")
            else:
                icr = ICR.get(name[:2], 1) if k == 3 else 1
                ns[f"W_{name}"] = pack_weight(w, icr, s)
                pad = r50q.conv_pad(name, k)
                lines.append(f"        {name}{sfx} = conv_op({var[src]}, W_{name}, ({k}, {k}), ({s}, {s}), ({pad}, {pad}), "
                             f"{chain}, {icr}" + (', "float16x64")' if f16 else ")"))
        elif kind == "maxpool":
            lines.append(f"        {name}{sfx} = axol.atomic.pool({var[op[2]]}, pool_type=PoolType.MAX, kernel=(3, 3), "
                         f"stride=(2, 2), dilation=(1, 1), padding=(0, 0), output=BufferInfo(dtype='int8x64'))")
            if "mp2" in fuse:  # a -128 bias row on a 1-block input misreads (bias_test2.py): give it 2 blocks
                h, w_, cb = shapes[name]
                lines.append(f'        {name}2{sfx} = A.alloc_buffer(({batch}, {h}, {w_}, {cb + 1}), "int8x64", scope=A.L1)')
                lines.append(f"        axol.atomic.strided_write({name}2{sfx}, {name}{sfx}, offset=0, dim=3)")
                var[name] = f"{name}2{sfx}"
                continue
        elif kind == "pool":
            h, w_, cb = shapes[op[2]]
            # dwpu_pool reads from L2/DDR only (it stages its own L1 tiles)
            lines.append(f'        {name}_in{sfx} = A.alloc_buffer(({batch}, {h}, {w_}, {cb}), "int8x64", scope=A.L2)')
            lines.append(f"        axol.atomic.copy({var[op[2]]}, output={name}_in{sfx})")
            lines.append(f"        {name}{sfx} = axol.core.dwpu_pool({name}_in{sfx}, pool_type=DwpuPoolType.AVERAGE, "
                         f"kernel=({h}, {w_}), stride=(1, 1), dilation=(1, 1), padding=(0, 0))")
        else:  # add: in place over the identity
            _, _, branch, identity = op
            if os.environ.get("NOADD") != "1":  # NOADD=1: timing ablation only (wrong output)
                lines.append(f"        add_op({var[identity]}, {var[branch]})")
            var[name] = var[identity]
            continue
        var[name] = name + sfx


def build_program(tag, ops, params, shapes, batch, joined_b=None):
    """Compile `ops` (or, with joined_b, stage A ops + stage B ops as one program for `batch` images) into
    a .axm whose constant pool lives in card DDR (relabelled after compile)."""
    if os.environ.get("REUSE") == "1" and (WORK / f"{tag}_ddr.axm").exists():
        print(f"{tag}: reusing {WORK / f'{tag}_ddr.axm'}", flush=True)
        return WORK / f"{tag}_ddr.axm"
    set_pad_value(r50q.pad_value(params["_fuse"]))
    ns = dict(A=A, axol=axol, cdc=cdc, conv_op=conv_op, add_op=add_op, fused_conv=fused_conv,
              P=params, PoolType=PoolType,
              DwpuPoolType=DwpuPoolType, BufferInfo=BufferInfo)
    half = int(os.environ.get("HALF", "0"))
    if joined_b is not None and half and half < batch:
        src = build_grouped_source(ops, joined_b, shapes, ns, batch, half)
    elif joined_b is not None:
        src = build_joined_source(ops, joined_b, shapes, ns, batch)
    else:
        src = build_source(ops, shapes, ns, batch)
    path = WORK / f"{tag}_src.py"
    path.write_text(src)
    exec(compile(src, str(path), "exec"), ns)
    t0 = time.time()
    axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / tag, clean_output_dir=True,
                                             generation=HardwareGeneration.OMEGA, num_cores=1, **alto_opts()))
    patched = WORK / f"{tag}_ddr.axm"
    subprocess.run([sys.executable, str(Path(__file__).with_name("axm_pool.py")), str(axm), str(patched),
                    "l2_constant", "ddr"], check=True, stdout=subprocess.DEVNULL)
    print(f"{tag}: {len(ops) + len(joined_b or [])} ops compiled in {time.time() - t0:.0f} s", flush=True)
    return patched


# ----------------------------------------------------------------------------- run
class Pipeline:
    """One core: stage A per image, stage B per BB images."""

    def __init__(self, ctx, model_a, model_b, shape_a_out, bb):
        conn = ctx.device_connect(None, num_sub_devices=1)
        self.a = conn.load_model_instance(model_a, num_sub_devices=1, aipu_cores=1)
        self.b = conn.load_model_instance(model_b, num_sub_devices=1, aipu_cores=1)
        self.bb = bb
        self.mid = np.zeros((bb,) + shape_a_out, np.int8)
        self.out = np.zeros((bb, 1, 1, 16, 64), np.float32)

    def __call__(self, x_packed):
        """x_packed: (n, 231, 16, 1, 64) with n a multiple of BB -> logits (n, 1000)."""
        res = []
        for i in range(0, len(x_packed), self.bb):
            for j in range(self.bb):
                self.a.run([x_packed[i + j:i + j + 1]], [self.mid[j:j + 1]])
            self.b.run([self.mid], [self.out])
            res.append(self.out.reshape(self.bb, -1)[:, :1000].copy())
        return np.concatenate(res)


class Joined:
    """One core, one program: bb images in, bb logits out."""

    def __init__(self, ctx, model, bb):
        conn = ctx.device_connect(None, num_sub_devices=1)
        # double_buffer: the runtime overlaps a call's I/O with the previous one's device time (host_bench2.py)
        self.db = os.environ.get("DB", "1") == "1"
        kw = dict(double_buffer=1) if self.db else {}
        self.inst = conn.load_model_instance(model, num_sub_devices=1, aipu_cores=1, **kw)
        self.bb = bb
        self.out = np.zeros((bb, 1, 1, 16, 64), np.float32)

    LAG = 2  # with double_buffer, call k returns the output of call k - 2 (db_lag.py)

    def __call__(self, x_packed, flush=True):
        lag = self.LAG if self.db else 0
        chunks = [np.ascontiguousarray(x_packed[i:i + self.bb]) for i in range(0, len(x_packed), self.bb)]
        res = []
        for c in chunks + ([chunks[-1]] * lag if flush else []):
            self.inst.run([c], [self.out])
            res.append(self.out.reshape(self.bb, -1)[:, :1000].copy())
        return np.concatenate(res[lag:] if flush else res)


def main_joined(params, ops_a, ops_b, shapes, img, ref, bb):
    model = build_program("joined", ops_a, params, shapes, bb, joined_b=ops_b)
    ctx = Context()
    m = ctx.load_model(str(model))
    run = Joined(ctx, m, bb)
    xp = stem_input_sw(img, params["_fuse"])
    got = run(xp)
    # double buffering must not hand back a stale output: alternate the image order and check again
    got2 = run(np.concatenate([xp[bb:], xp[:bb], xp[bb:]]))  # N must be a multiple of bb
    ok2 = np.array_equal(got2, np.concatenate([ref[bb:], ref[:bb], ref[bb:]]))
    print(f"repeated calls in another order exact: {ok2}", flush=True)
    print(f"device logits {got.shape}: bit-exact vs numpy reference {np.array_equal(got, ref)} "
          f"(max |diff| {np.abs(got - ref).max()}), argmax {got.argmax(1)}", flush=True)
    dev = ctx.list_devices()[0]
    ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
    xs = xp[:bb]
    walls = []
    for _ in range(8):
        t = time.perf_counter(); run(xs, flush=False); walls.append(time.perf_counter() - t)  # streaming
    cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles", ctx.device_peek_log(dev, "aicore0")))
    c = cyc[len(cyc) // 2]
    print(f"joined: device {c} cycles = {c / 800 / bb:.0f} us/image; wall {statistics.median(walls) * 1e6 / bb:.0f} "
          f"us/image (1 core, 1 thread)", flush=True)
    T, R = int(os.environ.get("THREADS", "4")), int(os.environ.get("R", "10"))
    runs = [run] + [Joined(ctx, m, bb) for _ in range(T - 1)]
    for r in runs:
        r(xs)
    def work(r):
        for _ in range(R):
            r(xs, flush=False)  # streaming: the double-buffer lag only delays results
    cores = [f"aicore{i}" for i in range(4)]
    for cn in cores:
        try:
            ctx.device_set_log_level(dev, cn, "wrn"); ctx.device_clear_log(dev, cn)
        except Exception as e:
            print("log", cn, e)
    th = [threading.Thread(target=work, args=(r,)) for r in runs]
    t = time.perf_counter(); [h.start() for h in th]; [h.join() for h in th]
    dt = time.perf_counter() - t
    print(f"full ResNet-50 (joined), {T} cores: {R * T * bb / dt:.0f} images/s", flush=True)
    for cn in cores:
        try:
            cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_\d+ (\d+) cycles", ctx.device_peek_log(dev, cn)))
        except Exception as e:
            print("peek", cn, e); continue
        if cyc:
            print(f"  {cn}: {len(cyc)} kernels, median {cyc[len(cyc)//2] / 800 / bb:.0f} us/image, "
                  f"min {cyc[0] / 800 / bb:.0f}, max {cyc[-1] / 800 / bb:.0f}", flush=True)


def main():
    params = r50q.load_params(sys.argv[1])
    bb, n = int(os.environ.get("BB", "4")), int(os.environ.get("N", "8"))
    ops_a, ops_b = r50q.split(r50q.spec(params["_fuse"]))
    img = np.random.default_rng(2).integers(-64, 64, (n, 224, 224, 3)).astype(np.int8)
    t = time.time()
    acts = r50q.forward(params, img[:1], keep=True)
    shapes = {k: (v.shape[1], v.shape[2], v.shape[3] // 64) for k, v in acts.items() if v.ndim == 4 and k != "x"}
    shapes["x"] = (r50q.SW_ROWS, r50q.SW_COLS, 1)
    ref = r50q.forward(params, img)
    print(f"numpy reference: {time.time() - t:.0f} s", flush=True)
    if os.environ.get("JOIN") == "1":
        return main_joined(params, ops_a, ops_b, shapes, img, ref, bb)

    model_a = build_program("stageA", ops_a, params, shapes, 1)
    model_b = build_program("stageB", ops_b, params, shapes, bb)
    ctx = Context()
    ma, mb = ctx.load_model(str(model_a)), ctx.load_model(str(model_b))
    a_out = shapes[r50q.STAGE_A_END][:2] + (shapes[r50q.STAGE_A_END][2], 64)
    pipe = Pipeline(ctx, ma, mb, a_out, bb)
    xp = stem_input_sw(img, params["_fuse"])
    got = pipe(xp)
    print(f"device logits {got.shape}: bit-exact vs numpy reference {np.array_equal(got, ref)} "
          f"(max |diff| {np.abs(got - ref).max()}), argmax {got.argmax(1)}", flush=True)
    if os.environ.get("TG"):
        os.environ.setdefault("CC", "/usr/bin/clang")  # the SDK's clang on PATH is RISC-V only
        os.environ.setdefault("DEV", "CPU")
        from tinygrad import Tensor
        import r50_tg
        tg = r50_tg.QResNet50(params)(Tensor(img)).numpy()
        print(f"tinygrad logits: bit-exact vs device {np.array_equal(tg, got)}", flush=True)

    # device time per stage
    dev = ctx.list_devices()[0]
    for tag, inst, inp, outp in (("A", pipe.a, [xp[:1]], [pipe.mid[:1]]), ("B", pipe.b, [pipe.mid], [pipe.out])):
        ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
        for _ in range(8):
            inst.run(inp, outp)
        cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles", ctx.device_peek_log(dev, "aicore0")))
        c = cyc[len(cyc) // 2]
        per = c / 800 / (1 if tag == "A" else bb)
        print(f"stage {tag}: device {c} cycles = {per:.0f} us/image", flush=True)

    T, R = int(os.environ.get("THREADS", "4")), int(os.environ.get("R", "10"))
    pipes = [pipe] + [Pipeline(ctx, ma, mb, a_out, bb) for _ in range(T - 1)]
    xs = xp[:bb]
    for p in pipes:
        p(xs)
    def work(p):
        for _ in range(R):
            p(xs)
    th = [threading.Thread(target=work, args=(p,)) for p in pipes]
    t = time.perf_counter(); [h.start() for h in th]; [h.join() for h in th]
    dt = time.perf_counter() - t
    print(f"full ResNet-50, {T} cores: {R * T * bb / dt:.0f} images/s", flush=True)


if __name__ == "__main__":
    main()
