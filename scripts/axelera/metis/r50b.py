#!/usr/bin/env python3
"""Hand-written batched ResNet-50 stages in AxScript (axten conv/binary DPU-chain ops).

Stage "B" = layer3 + layer4 + (avgpool+fc folded into one 7x7 conv), input (B, 28, 28, 512) int8.
Weights are random int8 with per-channel requant scales calibrated on random input, so this measures
speed and checks the device against a numpy model that mirrors the DPU's float18 rounding; it is not
an ImageNet-accurate model yet.

Usage: r50b.py B [STAGE=B]   env: R (timed runs), THREADS (parallel 1-core instances), BLOCKS (limit)
"""
import os, re, statistics, sys, tempfile, threading, time
from pathlib import Path

import numpy as np

B = int(sys.argv[1])
WORK = Path(tempfile.mkdtemp(prefix="r50b-", dir=os.path.expanduser("~/layerprof")))
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.axol import atomic
from axelera.compiler.alto.axol.utils import calculate_convolution_output_shape
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.alto.compiler.interpreter import emulation as emu
from axelera.compiler.alto.compiler.op_registry import BufferInfo
from axelera.compiler.axten.ops.vision import binary_dpu_chain as bdc
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.config import HardwareGeneration
from axelera.runtime import Context
from tvm.relay.backend.contrib.axelera.utils import float18

rng = np.random.default_rng(0)
rf18 = lambda v: emu.rf18(np.asarray(v, np.float32))
f18c = lambda v: float18.np_round_float32_to_float18(np.asarray(v, np.float32))


# ----------------------------------------------------------------------------- network spec
def stage_b_spec():
    """List of ops: ('conv', name, src, cin, cout, k, stride, relu, icr) / ('add', name, a, b)."""
    ops = []
    def layer(prefix, src, cin, mid, cout, n, stride):
        cur = src
        for i in range(n):
            s = stride if i == 0 else 1
            ci = cin if i == 0 else cout
            p = f"{prefix}_{i}"
            if i == 0:  # downsample first, so the (large) block input dies after conv a
                ops.append(("conv", p + "d", cur, ci, cout, 1, s, False, 1))
                idn = p + "d"
            else:
                idn = cur
            ops.append(("conv", p + "a", cur, ci, mid, 1, 1, True, 1))
            ops.append(("conv", p + "b", p + "a", mid, mid, 3, s, True, 1))
            ops.append(("conv", p + "c", p + "b", mid, cout, 1, 1, False, 1))
            ops.append(("add", p + "o", p + "c", idn))
            cur = p + "o"
        return cur
    nb = int(os.environ.get("BLOCKS", "99"))
    cur = layer("l3", "x", 512, 256, 1024, min(6, nb), 2)
    if nb > 6:
        cur = layer("l4", cur, 1024, 512, 2048, min(3, nb - 6), 2)
        # fc then average: both linear, and the DWPU average pool only returns float32. fc runs as a
        # 1x1 conv on all 7x7 positions (+2.5% MACs); the pooled float32 logits are the output.
        ops.append(("conv", "fc", cur, 2048, 1024, 1, 1, False, 1))  # 1000 -> 1024 padded
        ops.append(("pool", "pool", "fc"))
    return ops


STAGE = os.environ.get("STAGE", "B")
N_IND = 52  # spare stem input channels (12 real of 64) used as the maxpool-border indicator


def stage_a_spec():
    """stem (7x7 s2 as a 4x4 s1 conv on the host's space-to-depth input) + maxpool + layer1 + layer2."""
    ops = [("conv", "stem", "x", 64, 64, 4, 1, True, 1), ("maxpool", "mp", "stem")]
    nb = int(os.environ.get("BLOCKS", "99"))
    cur = _layer(ops, "l1", "mp", 64, 64, 256, min(3, nb), 1)
    if nb > 3:
        cur = _layer(ops, "l2", cur, 256, 128, 512, min(4, nb - 3), 2)
    return ops


def _layer(ops, prefix, src, cin, mid, cout, n, stride):
    cur = src
    for i in range(n):
        s = stride if i == 0 else 1
        ci = cin if i == 0 else cout
        p = f"{prefix}_{i}"
        if i == 0:
            ops.append(("conv", p + "d", cur, ci, cout, 1, s, False, 1))
            idn = p + "d"
        else:
            idn = cur
        ops.append(("conv", p + "a", cur, ci, mid, 1, 1, True, 1))
        # ICR_<prefix>=n replicates the 3x3 conv's output positions n times in the IMC (dense-kernel ICR)
        ops.append(("conv", p + "b", p + "a", mid, mid, 3, s, True, int(os.environ.get(f"ICR_{prefix}", "2" if prefix == "l1" else "1"))))
        ops.append(("conv", p + "c", p + "b", mid, cout, 1, 1, False, 1))
        ops.append(("add", p + "o", p + "c", idn))
        cur = p + "o"
    return cur


# OFFSET=1 (stage A): post-relu tensors that only feed 1x1 convs are stored as v - 128, so the int8
# clip at -128 IS the relu (no DPU step) and the +128 folds into the consumer's bias (exact for 1x1
# convs: no padding). The residual add is then a bare add (the clip is its relu), no x0.5.
OFFSET = os.environ.get("OFFSET") == "1"


def epi(name, relu):
    """-> (relu_op, f16_out, in_offset, sub128) for conv `name`."""
    f16 = re.fullmatch(r"l\d_\d+c", name) is not None
    if not OFFSET:
        return relu, f16, False, False
    kind = "stem" if name == "stem" else name[-1]
    if kind == "stem":
        return False, False, False, True
    if kind == "a":  # feeds the padded 3x3: real zeros needed
        return True, False, True, False
    if kind == "b":  # feeds 1x1 c: offset output
        return False, False, False, True
    if kind == "c":  # block 0's identity is the (signed) d output: the add needs the -128 here
        return False, True, True, re.fullmatch(r"l\d_0c", name) is not None
    return False, False, True, False  # d


def conv_pad(name, k):
    return 0 if name in ("stem", "fc") else k // 2


def stem_input(img):
    """(B,224,224,3) int8 image -> (B,116,116,64): pad 3, space-to-depth by 2 (12 channels), one
    extra zero row/col in front (so the conv output gets a top/left border for the maxpool's
    padding), and the border indicator (127) on that row/col in channels 12..63."""
    b = img.shape[0]
    xp = np.pad(img, ((0, 0), (3, 3), (3, 3), (0, 0)))                                  # 230x230
    s2d = xp.reshape(b, 115, 2, 115, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, 115, 115, 12)
    x = np.zeros((b, 116, 116, 64), np.int8)
    x[:, 1:, 1:, :12] = s2d
    x[:, 0, :, 12:12 + N_IND] = 127
    x[:, :, 0, 12:12 + N_IND] = 127
    return x


STEM_MODE = os.environ.get("STEM", "swicr")
STEM_COL = STEM_MODE == "col"
STEM_SW = STEM_MODE == "swicr"
SW_ROWS, SW_COLS = 231, 16  # packed stem input: 231 rows x 16 columns of 16 pixels x 4 channels


def stem_unpacked(img):
    """(B,224,224,3) -> (B,231,256,4): 5 rows/cols of zero padding in front (output 0 is the maxpool
    border, output o>0 is the real stem output o-1, whose 7x7 window starts at image px 2(o-1)-3), the
    rest zero; channel 3 = 127 on the first two rows/columns: the border-output indicator."""
    b = img.shape[0]
    u = np.zeros((b, SW_ROWS, SW_COLS * 16, 4), np.int8)
    u[:, 5:229, 5:229, :3] = img
    u[:, :2, :, 3] = 127
    u[:, :, :2, 3] = 127
    return u


def stem_input_sw(img):
    """Pack 16 pixels x 4 channels per PWORD: (B,231,16,64) == the unpacked tensor viewed (B,231,16,16*4)."""
    u = stem_unpacked(img)
    return u.reshape(u.shape[0], SW_ROWS, SW_COLS, 64)


def stem_weight_unpacked(w7):
    """(64,3,7,7) -> (64,4,7,7) with the indicator channel: -127 on taps of the first 2 rows/cols, which
    only the border outputs' windows put over the indicator pixels."""
    w = np.zeros((64, 4, 7, 7), np.int8)
    w[:, :3] = w7
    w[:, 3, :2, :] = -127
    w[:, 3, :, :2] = -127
    return w


def stem_weight_sw(wu):
    """(64,4,7,7) -> swICR (8 replicas, kh 7, kw' 2 packed columns, 64 packed channels, 64 oc): replica r
    computes output x = 8j + r, whose window starts at packed px 16j + 2r."""
    out = np.zeros((8, 7, 2, 64, 64), np.int8)
    for r in range(8):
        for kxp in range(2):
            for p in range(16):
                kx = 16 * kxp + p - 2 * r
                if 0 <= kx < 7:
                    out[r, :, kxp, p * 4:p * 4 + 4, :] = wu[:, :, :, kx].transpose(2, 1, 0)  # (ky, c, oc)
    return out


def stem_input_col(img):
    """Like stem_input, but the 4 horizontal taps are packed into channels: T[y, x, dx*12 + c] =
    s2d'[y, x + dx, c] (48 channels), so the stem is a 4x1 conv (4 IFD reads per output, not 16).
    Border indicator (127) on channels 48..63 of row 0 / column 0."""
    b = img.shape[0]
    xp = np.pad(img, ((0, 0), (3, 3), (3, 3), (0, 0)))
    s2d = xp.reshape(b, 115, 2, 115, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, 115, 115, 12)
    sp = np.zeros((b, 116, 116 + 3, 12), np.int8)
    sp[:, 1:, 1:116] = s2d
    x = np.zeros((b, 116, 113, 64), np.int8)
    for dx in range(4):
        x[..., dx * 12:dx * 12 + 12] = sp[:, :, dx:dx + 113]
    x[:, 0, :, 48:] = 127
    x[:, :, 0, 48:] = 127
    return x


def stem_weight_col(w7):
    """(64,3,7,7) -> (64,64,4,1): tap dy, channel dx*12 + (sy*2+sx)*3 + c = w7[.., 2dy+sy, 2dx+sx];
    the 16 indicator channels get -127 at dy=0."""
    w = np.zeros((64, 64, 4, 1), np.int8)
    for dy in range(4):
        for dx in range(4):
            for sy in range(2):
                for sx in range(2):
                    ky, kx = 2 * dy + sy, 2 * dx + sx
                    if ky < 7 and kx < 7:
                        c0 = dx * 12 + (sy * 2 + sx) * 3
                        w[:, c0:c0 + 3, dy, 0] = w7[:, :, ky, kx]
    w[:, 48:, 0, 0] = -127
    return w


def stem_weight(w7):
    """(64,3,7,7) -> (64,64,4,4): tap (dy,dx) of the s2d conv, channel (sy,sx,c) = w7[.., 2dy+sy, 2dx+sx];
    the indicator channels get -127 at tap (0,0) so every border output is driven far negative
    (relu -> 0, which is what a zero-padded maxpool sees after a relu)."""
    w = np.zeros((64, 64, 4, 4), np.int8)
    for dy in range(4):
        for dx in range(4):
            for sy in range(2):
                for sx in range(2):
                    ky, kx = 2 * dy + sy, 2 * dx + sx
                    if ky < 7 and kx < 7:
                        w[:, (sy * 2 + sx) * 3:(sy * 2 + sx) * 3 + 3, dy, dx] = w7[:, :, ky, kx]
    w[:, 12:12 + N_IND, 0, 0] = -127
    return w


def maxpool_ref(x):
    """3x3 stride 2, no padding (the border is in the data); float32 like the DWPU."""
    oh = (x.shape[1] - 3) // 2 + 1
    ow = (x.shape[2] - 3) // 2 + 1
    out = np.full((x.shape[0], oh, ow, x.shape[3]), -128, np.int16)
    for ky in range(3):
        for kx in range(3):
            out = np.maximum(out, x[:, ky:ky + 2 * oh:2, kx:kx + 2 * ow:2, :])
    return out.astype(np.int8)


# ----------------------------------------------------------------------------- reference model
def conv_int(x, w, stride, pad):
    """x (B,H,W,Ci) int, w (Co,Ci,k,k) int -> int64 accumulator (B,OH,OW,Co)."""
    kh, kw = w.shape[-2:]
    xp = np.pad(x.astype(np.int64), ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    oh = (x.shape[1] + 2 * pad - kh) // stride + 1
    ow = (x.shape[2] + 2 * pad - kw) // stride + 1
    acc = np.zeros((x.shape[0], oh, ow, w.shape[0]), np.int64)
    wk = w.astype(np.int64)
    for ky in range(kh):
        for kx in range(kw):
            acc += xp[:, ky:ky + stride * oh:stride, kx:kx + stride * ow:stride, :] @ wk[:, :, ky, kx].T
    return acc


def conv_epilogue(acc, m, b, relu, f16=False):
    """The DPU chain: rf18(acc) -> *m -> +b -> relu, each step rf18-rounded, then round/clip int8
    (or, for a residual branch feeding the add's IFD1, a float16 output)."""
    v = rf18(acc.astype(np.float32))
    v = rf18(v * f18c(m))
    v = rf18(v + f18c(b))
    if relu:
        v = np.maximum(v, 0)
    if f16:
        return v.astype(np.float16)
    return emu.round_clip_cast(v.astype(np.float32)).astype(np.int8)


def pool_ref(x):
    """DWPU sums the window exactly; the DPU scales by 1/area (float18), then round/clip int8."""
    s = x.astype(np.int64).sum(axis=(1, 2), keepdims=True)
    return rf18(rf18(s.astype(np.float32)) * f18c(1.0 / (x.shape[1] * x.shape[2])))  # float32 out


def add_epilogue(a, b):
    v = rf18(a.astype(np.float32) + b.astype(np.float32))  # a: identity int8, b: branch float16
    if not OFFSET:  # offset mode: the int8 clip at -128 is the relu, no rescale
        v = np.maximum(v, 0)
        v = rf18(v * f18c(0.5))
    return emu.round_clip_cast(v.astype(np.float32)).astype(np.int8)


def build_params(ops, x_cal):
    """Random int8 weights; per-channel multipliers calibrated so each conv output spans ~+-64."""
    params, acts = {}, {"x": x_cal}
    for op in ops:
        if op[0] == "conv":
            _, name, src, ci, co, k, s, relu, icr = op
            if name == "stem":
                w7_stem = np.clip(np.round(rng.normal(0, 24, (64, 3, 7, 7))), -127, 127).astype(np.int8)
                w = (stem_weight_col if STEM_COL else stem_weight)(np.clip(np.round(rng.normal(0, 24, (64, 3, 7, 7))), -127, 127).astype(np.int8))
            else:
                w = np.clip(np.round(rng.normal(0, 24, (co, ci, k, k))), -127, 127).astype(np.int8)
            if name == "fc":
                w[1000:] = 0
            if name == "stem" and STEM_SW:
                w = stem_weight_unpacked(w7_stem)
                acc = conv_int(STEM_U, w, 2, 0)[:, :113, :113]
            else:
                acc = conv_int(acts[src], w, s, conv_pad(name, k))
            relu_op, f16, in_off, sub128 = epi(name, relu)
            wsum = w.astype(np.int64).sum(axis=(1, 2, 3))
            true_acc = acc + 128 * wsum if in_off else acc  # what the conv sees in real values
            cal_acc = true_acc[:, 1:, 1:] if name == "stem" else true_acc  # border outputs are forced to 0
            scale = np.percentile(np.abs(cal_acc), 99.9, axis=(0, 1, 2)).astype(np.float32) + 1.0
            m = (64.0 / scale).astype(np.float32)
            b = np.round(rng.normal(0, 6, co)).astype(np.float32)
            if in_off:
                b = b + m * 128 * wsum
            if sub128:
                b = b - 128
            b = b.astype(np.float32)
            params[name] = (w, m, b)
            acts[name] = conv_epilogue(acc, m, b, relu_op, f16)
        elif op[0] == "pool":
            acts[op[1]] = pool_ref(acts[op[2]])
        elif op[0] == "maxpool":
            acts[op[1]] = maxpool_ref(acts[op[2]])
        else:
            _, name, a, bb = op
            acts[name] = add_epilogue(acts[bb], acts[a])
    return params, acts


def run_reference(ops, params, x):
    acts = {"x": x}
    for op in ops:
        if op[0] == "conv":
            _, name, src, ci, co, k, s, relu, icr = op
            w, m, b = params[name]
            acts[name] = conv_epilogue(conv_int(acts[src], w, s, k // 2), m, b, relu)
        else:
            acts[op[1]] = add_epilogue(acts[op[2]], acts[op[3]])
    return acts


# ----------------------------------------------------------------------------- device program
def pack_weight(w, icr=1, stride=1):
    """(Co,Ci,k,k) -> the (OB*icr, k, kx', Ci, 64) layout the conv op loads into the IMC."""
    co, ci, k = w.shape[:3]
    if icr > 1:
        nkx = k + (icr - 1) * stride
        wr = np.zeros((icr, co, ci, k, nkx), np.int8)
        for r in range(icr):
            wr[r, :, :, :, r * stride:r * stride + k] = w
        return wr.reshape(icr * co // 64, 64, ci, k, nkx).transpose(0, 3, 4, 2, 1).copy()
    return w.reshape(co // 64, 64, ci, *w.shape[2:]).transpose(0, 3, 4, 2, 1).copy()


def conv_op(data, wpk, kernel, stride, padding, chain, icr, out_dtype="int8x64"):
    """conv + DPU chain; with icr > 1 the IMC gets the widened, replicated weight while the op is told
    the ORIGINAL kernel window (the axten wrapper cannot express that)."""
    # WSCOPE=DDR puts the weight constant in card DDR (the IMC load streams it from there);
    # default is the compiler's choice (the L2 constant pool, ~4 MiB).
    wscope = {"DDR": A.DDR, "L2": A.L2}.get(os.environ.get("WSCOPE", ""))
    weight = (A.alloc_constant(wpk, dtype="int8x64", scope=wscope) if wscope is not None
              else A.alloc_constant(wpk, dtype="int8x64"))
    if icr == 1:
        return cdc.convolution_dpu_chain(data, weight, stride=stride, padding=padding, chain=chain,
                                         output_dtype=out_dtype)
    ob_total = wpk.shape[0]
    rows = int(np.prod(wpk.shape[1:-1])) // 64
    cin = int(data.shape[-1]) * 64
    cout = ob_total // icr * 64
    spatial = tuple(int(d) for d in data.shape[1:-1])
    spec, cparams, _ = cdc.compile_chain(chain, cout)
    out = BufferInfo(shape=calculate_convolution_output_shape(int(data.shape[0]), cout, kernel, spatial,
                                                              stride, padding, (1, 1)),
                     dtype=out_dtype, scope=data.scope())
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=data.scope())
    rw = A.alloc_buffer((ob_total, rows * 64), "int8x64", data=weight.data)
    imc = A.alloc_imc((rows, ob_total))
    atomic.load_imc(rw, imc, input_is_transposed=True)
    return cdc.atomic_convolution_dpu_chain(
        data, imc, dimensionality=2, batch_size=int(data.shape[0]), input_channels=cin,
        output_channels=cout, spatial_dims=spatial, kernel_window=kernel, stride=stride,
        dilation=(1, 1), padding=padding, icr_factor=icr, swicr=False, output=out,
        chain=spec, chain_params=cp, lut_params=None)


def add_op(identity_i8, branch_f16):
    chain = [] if OFFSET else [cdc.relu(), cdc.mul(0.5)]
    # INPLACE=1: write the block output over the identity buffer (it is dead after the add)
    if os.environ.get("INPLACE"):
        return bdc.binary_dpu_chain(identity_i8, branch_f16, chain=chain, output=identity_i8)
    return bdc.binary_dpu_chain(identity_i8, branch_f16, chain=chain, output_dtype="int8x64")


def build_source(ops, shapes, ns):
    """The prim_func body is PARSED, so the network is emitted as source text."""
    H, W, CB = shapes["x"]
    lines = [
        "@A.ir_module", "class Net:", "    @A.prim_func",
        f'    def main(x: A.Buffer(({B}, {H}, {W}, {CB}), "int8x64", scope=A.DDR)):',
        # ACT=L2 keeps the activations (every op inherits its input's scope) in L2 instead of L1
        f'        x_l1 = A.alloc_buffer(({B}, {H}, {W}, {CB}), "int8x64", scope=A.{os.environ.get("ACT", "L1")})',
        "        axol.atomic.copy(x, output=x_l1)",
    ]
    var = {"x": "x_l1"}
    for op in ops:
        if op[0] == "conv":
            _, name, src, ci, co, k, s, relu, icr = op
            w, m, b = ns["P"][name]
            ns[f"W_{name}"] = pack_weight(w, icr, s)
            relu_op, f16, _, _ = epi(name, relu)
            chain = f"[cdc.mul(P['{name}'][1]), cdc.add(P['{name}'][2])" + (", cdc.relu()]" if relu_op else "]")
            if name == "stem" and STEM_SW:
                ns["W_stem"] = stem_weight_sw(w)
                lines.append(f"        stem = cdc.convolution_dpu_chain({var[src]}, W_stem, stride=(2, 1), padding=(0, 0), "
                             f"chain={chain}, icr_factor=8, swicr=True, "
                             f"output=BufferInfo(shape=({B}, 113, 113, 1), dtype='int8x64'))")
                var[name] = name
                continue
            pad = conv_pad(name, k)
            kh, kw = w.shape[-2:]
            lines.append(f"        {name} = conv_op({var[src]}, W_{name}, ({kh}, {kw}), ({s}, {s}), ({pad}, {pad}), "
                         f"{chain}, {icr}" + (', "float16x64")' if f16 and not os.environ.get("NOADD") else ")"))
        elif op[0] == "maxpool":
            _, name, src = op
            h, w_, cb = shapes[src]
            oh_, ow_, _ = shapes[name]
            if os.environ.get("MP", "atomic") == "atomic":  # DPU pool, int8 straight from L1
                lines.append(f"        {name} = axol.atomic.pool({var[src]}, pool_type=PoolType.MAX, kernel=(3, 3), "
                             f"stride=(2, 2), dilation=(1, 1), padding=(0, 0), output=BufferInfo(dtype='int8x64'))")
            else:  # DWPU max (L2 input, float32 out) -> int8 -> L1
                lines.append(f'        {name}_in = A.alloc_buffer(({B}, {h}, {w_}, {cb}), "int8x64", scope=A.L2)')
                lines.append(f"        axol.atomic.copy({var[src]}, output={name}_in)")
                lines.append(f"        {name}_f = axol.core.dwpu_pool({name}_in, pool_type=DwpuPoolType.MAX, "
                             f"kernel=(3, 3), stride=(2, 2), dilation=(1, 1), padding=(0, 0))")
                lines.append(f"        {name}_c = axol.atomic.dpu_cast({name}_f, output=BufferInfo(dtype='int8x64'))")
                lines.append(f'        {name} = A.alloc_buffer(({B}, {oh_}, {ow_}, {cb}), "int8x64", scope=A.L1)')
                lines.append(f"        axol.atomic.copy({name}_c, output={name})")
        elif op[0] == "pool":
            _, name, src = op
            h, w_, cb = shapes[src]
            # dwpu_pool reads from L2/DDR only (it stages its own L1 tiles)
            lines.append(f'        {name}_in = A.alloc_buffer(({B}, {h}, {w_}, {cb}), "int8x64", scope=A.L2)')
            lines.append(f"        axol.atomic.copy({var[src]}, output={name}_in)")
            lines.append(f"        {name} = axol.core.dwpu_pool({name}_in, pool_type=DwpuPoolType.AVERAGE, "
                         f"kernel=({h}, {w_}), stride=(1, 1), dilation=(1, 1), padding=(0, 0))")
        else:
            _, name, a, bb = op
            if os.environ.get("NOADD"):  # timing ablation only: skip the residual add
                var[name] = var[a]
                continue
            if os.environ.get("INPLACE"):  # the op writes into the identity buffer and returns None
                lines.append(f"        add_op({var[bb]}, {var[a]})")
                var[name] = var[bb]
                continue
            lines.append(f"        {name} = add_op({var[bb]}, {var[a]})")
        var[op[1]] = op[1]
    last = var[ops[-1][1]]
    oh, ow, ob = shapes[ops[-1][1]]
    odt = "float32x64" if ops[-1][0] == "pool" else "int8x64"
    lines += [f'        o = A.alloc_buffer(({B}, {oh}, {ow}, {ob}), "{odt}", scope=A.DDR)',
              f"        axol.atomic.copy({last}, output=o)", "        A.output(o)"]
    return "\n".join(lines) + "\n"


def main():
    if STAGE == "A":
        ops = stage_a_spec()
        img = rng.integers(-64, 64, (B, 224, 224, 3)).astype(np.int8)
        global STEM_U
        STEM_U = stem_unpacked(img)
        x = (stem_input_sw if STEM_SW else stem_input_col if STEM_COL else stem_input)(img)
    else:
        ops = stage_b_spec()
        x = rng.integers(-64, 64, (B, 28, 28, 512)).astype(np.int8)
        x[x < 0] = 0  # post-relu activations
    params, cal = build_params(ops, x)
    # the 7x7 fc conv has no padding: recompute its reference without pad
    acts = run_reference_nopad_fc(ops, params, x)
    shapes = {k: (v.shape[1], v.shape[2], v.shape[3] // 64) for k, v in acts.items()}
    from axelera.compiler.alto.axol.core.dwpu_pooling import DwpuPoolType
    from axelera.compiler.alto.axol.atomic.pooling import PoolType
    ns = dict(A=A, axol=axol, cdc=cdc, conv_op=conv_op, add_op=add_op, P=params, PoolType=PoolType,
              DwpuPoolType=DwpuPoolType, BufferInfo=BufferInfo)
    src = build_source(ops, shapes, ns)
    (WORK / "module_src.py").write_text(src)
    exec(compile(src, str(WORK / "module_src.py"), "exec"), ns)
    t0 = time.time()
    axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                             generation=HardwareGeneration.OMEGA, num_cores=1,
                                             **__import__("json").loads(os.environ.get("CFG", "{}"))))
    print(f"compiled {len(ops)} ops in {time.time() - t0:.0f} s", flush=True)
    if os.environ.get("CONST_DDR"):  # the constant pool is emitted as "l2"; place it in card DDR
        import subprocess
        patched = WORK / "model_ddr.axm"
        subprocess.run([sys.executable, str(Path(__file__).with_name("axm_pool.py")), str(axm),
                        str(patched), "l2_constant", "ddr"], check=True)
        axm = patched
    ctx = Context()
    m = ctx.load_model(str(axm))
    inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(m, num_sub_devices=1, aipu_cores=1)
    xin = x.reshape(x.shape[:3] + (x.shape[3] // 64, 64))
    last = ops[-1][1]
    ref = acts[last]
    out = [np.zeros(ref.shape[:3] + (ref.shape[3] // 64, 64), ref.dtype)]
    for _ in range(3):
        inst.run([xin], out)
    dev = ctx.list_devices()[0]
    ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
    walls = []
    for _ in range(10):
        t = time.perf_counter(); inst.run([xin], out); walls.append(time.perf_counter() - t)
    cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles",
                                             ctx.device_peek_log(dev, "aicore0")))
    c = cyc[len(cyc) // 2]
    got = out[0].reshape(ref.shape).astype(np.float64)
    d = np.abs(got - ref.astype(np.float64))
    if ops[-1][0] == "pool":  # float logits: compare the 1000 real classes, report argmax agreement
        g, r = got.reshape(B, -1)[:, :1000], ref.astype(np.float64).reshape(B, -1)[:, :1000]
        print(f"logits: max |diff| {np.abs(g - r).max():.3f} (ref range {r.min():.1f}..{r.max():.1f}), "
              f"argmax agree {np.mean(g.argmax(1) == r.argmax(1)):.2f}", flush=True)
    print(f"stage {STAGE}, B={B}, {len(ops)} ops: device {c} cycles = {c/800:.0f} us, {c/800/B:.0f} us/image; "
          f"wall {statistics.median(walls)*1e6/B:.0f} us/image; exact {np.mean(d == 0):.4f}, "
          f"<=1 {np.mean(d <= 1):.4f}, max err {d.max()}", flush=True)
    T = int(os.environ.get("THREADS", "0"))
    if T:
        R = int(os.environ.get("R", "50"))
        insts = [inst] + [ctx.device_connect(None, num_sub_devices=1).load_model_instance(
            m, num_sub_devices=1, aipu_cores=1) for _ in range(T - 1)]
        slots = [[np.zeros_like(out[0])] for _ in range(T)]
        for it, sl in zip(insts, slots):
            it.run([xin], sl)
        def work(it, sl):
            for _ in range(R):
                it.run([xin], sl)
        th = [threading.Thread(target=work, args=a) for a in zip(insts, slots)]
        t = time.perf_counter(); [h.start() for h in th]; [h.join() for h in th]
        dt = time.perf_counter() - t
        print(f"threads={T}: {R*T*B/dt:.0f} images/s through stage {STAGE}", flush=True)


def run_reference_nopad_fc(ops, params, x):
    acts = {"x": x}
    for op in ops:
        if op[0] == "conv":
            _, name, src, ci, co, k, s, relu, icr = op
            w, m, b = params[name]
            pad = conv_pad(name, k)
            relu_op, f16, _, _ = epi(name, relu)
            acc = (conv_int(STEM_U, w, 2, 0)[:, :113, :113] if name == "stem" and STEM_SW
                   else conv_int(acts[src], w, s, pad))
            acts[name] = conv_epilogue(acc, m, b, relu_op, f16)
        elif op[0] == "pool":
            acts[op[1]] = pool_ref(acts[op[2]])
        elif op[0] == "maxpool":
            acts[op[1]] = maxpool_ref(acts[op[2]])
        else:
            acts[op[1]] = add_epilogue(acts[op[3]], acts[op[2]])
    return acts


if __name__ == "__main__":
    main()
