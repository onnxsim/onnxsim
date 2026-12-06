"""Conv ops that read/write channel-block slots of wider L1 buffers, for a residual add fused into the MVM.

Layout per fused bottleneck block: z = [conv b output (CB blocks) | identity (OB blocks)], T = CB + OB
channel blocks per pixel. (The memory analyzer rejects strided views of a buffer, so producers write
into the full-width z at a channel-block offset instead.)

* slot_conv: any conv + DPU chain (incl. ICR) whose output goes to channel blocks [off, off + OBout) of a
  wider buffer.
* res_conv: 1x1 conv over z with the residual add in the accumulator. Per pixel the IFD0 pushes all T
  blocks of z, n_copies times (one IFD0 sequence per pixel feeds every output block; one IFD stream reads
  one buffer, so data and identity have to share z). IMC tile (copy r, block j, output block ob) =
  the conv weight for r == 0 and j < CB; diag(K_r) for j == CB + ob; 0 otherwise, with sum_r K_r = K.
  With the chain [mul(1/K), add(b)] that is m*acc + identity + b: no DPU op and no pass for the add.
"""
from math import ceil

import numpy as np
from tvm import tir

import axelera.compiler.alto.script as A
from axelera.compiler.alto.axol import atomic
from axelera.compiler.alto.compiler.op_registry import Arg, register_op
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.compiler.axten.ops.vision.convolution_dpu_chain import (
    ConvolutionDPUChain, _emit_dpu_chain, _ifd0_load, _imc_element, _odr_index, _odr_valid,
    _param_element, _split_output_tripcount_vars)
from axelera.config import HardwareGeneration


# chain-constant scope: L2 when set (CP_L2=1); per-conv constants in L1 are static, so a program with
# four stage-A copies would hold four sets of them in L1
CP_SCOPE = __import__("axelera.compiler.alto.script", fromlist=["L2"]).L2 if __import__("os").environ.get("CP_L2") == "1" else None


PLAIN_ODR = __import__("os").environ.get("PLAIN_ODR") == "1"
DPU_RES = __import__("os").environ.get("DPU_RES", "1") == "1"  # chain operands DPU-resident, indexed by output block
# ... only for weights up to RES_MAX bytes: bigger convs get their output-block loop tiled by the compiler, and a
# DPU-resident read cannot be indexed by a loop var bound outside the DPU block
RES_MAX = int(__import__("os").environ.get("RES_MAX", str(600 * 1024)))


def _use_resident(wpk):
    return int(DPU_RES and wpk.nbytes <= RES_MAX)


class _Resident:
    """DPU-resident chain operands: step `slot` of this datapath's output block, read inside the DPU
    (indexed by the output-block loop var) instead of streamed through IFD1 per output PWORD."""

    def __init__(self, chain_params, base, width):
        self.p, self.base, self.width = chain_params, base, width

    def __getitem__(self, slot):
        return self.p[self.base * self.width + slot]


def _resident(plan, chain_params, loop_vars, width):
    _leading, _spatial, _icr, oc_var = _split_output_tripcount_vars(loop_vars, plan.dimensionality)
    return _Resident(chain_params, oc_var, width)  # per output-channel block (not per ICR replica)


def _odr_index_off(plan, loop_vars, off):
    idx = tuple(_odr_index(plan, loop_vars))
    return idx[:-1] + (idx[-1] + off,)


def _z_load(plan, z_buffer, loop_vars, j):
    """block j of this output pixel's z (1x1 stride-1 conv: input pixel == output pixel)."""
    idx = tuple(_odr_index(plan, loop_vars))
    return A.BufferLoad(z_buffer, idx[:-1] + (j,))


def _row_imc(plan, matrix_imc, loop_vars, row):
    _leading, _spatial, out_icr_var, oc_var = _split_output_tripcount_vars(loop_vars, plan.dimensionality)
    return matrix_imc[row, out_icr_var * plan.output_last_dim + oc_var]


class SlotConvDPUChain(ConvolutionDPUChain):
    out_offset = Arg(int, default=0, kw=True, description="Output channel-block offset in the output buffer.")
    res_copies = Arg(int, default=0, kw=True, description="0: plain conv; n > 0: fused residual over z.")
    z_blocks = Arg(int, default=0, kw=True, description="T: channel blocks per pixel of z (fused).")
    resident = Arg(int, default=0, kw=True, description="1: chain operands DPU-resident (DPU_RES), else streamed.")
    bias_row = Arg(int, default=0, kw=True, description="1: one extra reduction row of constant -128 input "
                   "(the bias, packed as the last IMC row block), see r50q.mvm_bias.")
    shared_tap = Arg(int, default=0, kw=True, description="dw: every kernel tap uses IMC row block 0 (an all-ones "
                     "kernel). DO NOT USE: compiles, but the card goes DEVICE_LOST (dw_test.py SHARED=1, 7x7 and 56x56)")
    in_blocks = Arg(int, default=0, kw=True, description="dw: number of input channel blocks this op reads (0: 1)")
    out_stride = Arg(int, default=1, kw=True, description="output pixel (i, j) goes to (s*i + out_py, s*j + out_px) "
                     "(one phase of a transposed conv with kernel == stride)")
    out_py = Arg(int, default=0, kw=True, description="see out_stride")
    out_px = Arg(int, default=0, kw=True, description="see out_stride")
    in_offset = Arg(int, default=0, kw=True, description="dw: first input channel block (the op covers one block)")
    pad_val = Arg(int, default=0, kw=True, description="int8 value read for padding (-128: offset-stored input)")
    dw = Arg(int, default=0, kw=True, description="1: depthwise: output block ob reads only input block ob "
             "(IMC rows per output block: kh * kw' diagonal 64x64 tiles)")

    def validate(self) -> None:
        """The base checks assume output shape == conv shape and IMC rows == kernel * Cin; neither holds."""

    def _plan(self):
        plan = super()._plan()
        last = int(self.output_channels) // 64  # logical output blocks, not the wide buffer's
        osl = plan.output_second_last
        tripc = plan.output_icr_tripc[:-3] + (ceil(osl / plan.icr_factor), plan.icr_factor, last)
        plan = plan._replace(output_last_dim=last, output_icr_tripc=tripc)
        if int(self.bias_row) and not int(self.res_copies):  # one more input-channel block: the bias row
            plan = plan._replace(inner_grid=plan.inner_grid[:-1] + (plan.inner_grid[-1] + 1,),
                                 input_channels=plan.input_channels + 64)
        if int(self.dw):  # a fixed range of input blocks (in_offset, in_blocks) for every output block of this op
            nb = max(1, int(self.in_blocks))
            plan = plan._replace(inner_grid=plan.inner_grid[:-1] + (nb,), input_channels=64 * nb)
        if int(self.out_stride) > 1:  # loop over the conv's own output grid, not the (larger) output buffer
            oh = (int(self.spatial_dims[0]) + 2 * int(self.padding[0]) - int(self.kernel_window[0])) // int(self.stride[0]) + 1
            ow = (int(self.spatial_dims[1]) + 2 * int(self.padding[1]) - int(self.kernel_window[1])) // int(self.stride[1]) + 1
            icr = plan.icr_factor
            tripc = plan.output_icr_tripc[:-4] + (oh, ceil(ow / icr), icr, plan.output_last_dim)  # (B, H, W/icr, icr, CB)
            plan = plan._replace(output_icr_tripc=tripc, output_second_last=ow)
        return plan

    def _odr(self, plan, loop_vars, off):
        idx = _odr_index_off(plan, loop_vars, off)
        s = int(self.out_stride)
        if s == 1:
            return idx
        return idx[:-3] + (idx[-3] * s + int(self.out_py), idx[-2] * s + int(self.out_px), idx[-1])

    def _load(self, plan, buf, loop_vars, reduce_vars):
        if int(self.dw):  # input blocks in_offset .. in_offset + in_blocks, whatever the output block
            reduce_vars = tuple(reduce_vars[:-1]) + (reduce_vars[-1] + int(self.in_offset),)
        r = _ifd0_load(plan, buf, loop_vars, reduce_vars)
        if int(self.pad_val) and any(int(p) for p in plan.padding):  # if_then_else(in bounds, data, 0)
            r = A.if_then_else(r.args[0], r.args[1], A.Broadcast(A.int8(int(self.pad_val)), 64))
        if int(self.dw):
            return r
        if not int(self.bias_row):
            return r
        real_cb = int(self.matrix_ifd.buffer.shape[-1])
        cond = reduce_vars[-1] < real_cb
        if any(int(p) for p in plan.padding):
            cond = tir.all(cond, r.args[0])
        return A.if_then_else(cond, r.args[1], A.Broadcast(A.int8(-128), 64))

    def _imc(self, plan, matrix_imc, loop_vars, reduce_vars):
        if int(self.shared_tap):
            _leading, _spatial, out_icr_var, oc_var = _split_output_tripcount_vars(loop_vars, plan.dimensionality)
            return matrix_imc[reduce_vars[-1], out_icr_var * plan.output_last_dim + oc_var]
        return _imc_element(plan, matrix_imc, loop_vars, reduce_vars)

    def _impl_streamed(self) -> None:
        if int(self.res_copies) and int(self.resident):
            self._impl_res_dpu()
        elif int(self.res_copies):
            self._impl_res()
        elif int(self.resident):
            self._impl_slot_dpu()
        else:
            self._impl_slot()

    def _impl_res_dpu(self) -> None:
        """_impl_res with the (single, per-channel) mul operand read inside the DPU, indexed by the output
        block, instead of streamed through IFD1 for every output PWORD."""
        plan = self._plan()
        chain = self._chain()
        width = plan.width
        output_icr_tripc = plan.output_icr_tripc
        core = self.core
        out_dtype = self.output.dtype
        z_buffer = self.matrix_ifd.buffer
        matrix_imc = self.matrix_imc
        chain_params = self.chain_params
        output_buffer = self.output
        off = int(self.out_offset)
        n_copies = int(self.res_copies)
        n_t = int(self.z_blocks)
        n_j = n_t + int(self.bias_row)

        with A.script():
            for loop_vars in A.grid(*output_icr_tripc, always_tuple=True):
                with A.Datapath(kind=A.DP_MVMEXE, core=core):
                    ifd_stream = A.decl_stream("int8x64")
                    iau_stream = A.decl_stream("int32x64")
                    dpu_stream = A.decl_stream(out_dtype)
                    for rr, j in A.grid(n_copies, n_j):
                        with A.IFD(num=0):
                            ifd_stream.push(A.if_then_else(j < n_t, _z_load(plan, z_buffer, loop_vars, j),
                                                           A.Broadcast(A.int8(-128), 64)))
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for rr, j in A.grid(n_copies, n_j):
                            acc += A.mvm_1x1(ifd_stream.pop(), _row_imc(plan, matrix_imc, loop_vars, rr * n_j + j))
                        iau_stream.push(acc)
                    with A.DPU():
                        regs = A.array("float18x64", 2)
                        regs[0] = A.cast(iau_stream.pop(), "float18x64")
                        dpu_stream.push(A.cast(_emit_dpu_chain(chain, regs, _resident(plan, chain_params, loop_vars, width),
                                                               None, None, None), out_dtype))
                    with A.ODR():
                        A.buffer_store(output_buffer.buffer, dpu_stream.pop(), _odr_index_off(plan, loop_vars, off))

    def _impl_slot(self) -> None:
        plan = self._plan()
        chain = self._chain()
        output_icr_tripc = plan.output_icr_tripc
        inner_grid = plan.inner_grid
        width = plan.width
        core = self.core
        out_dtype = self.output.dtype
        params_dtype = self.chain_params.dtype
        matrix_ifd_buffer = self.matrix_ifd.buffer
        matrix_imc = self.matrix_imc
        chain_params = self.chain_params
        lut_params = self.lut_params
        output_buffer = self.output
        off = int(self.out_offset)

        with A.script():
            for loop_vars in A.grid(*output_icr_tripc, always_tuple=True):
                with A.Datapath(kind=A.DP_MVMEXE, core=core):
                    ifd_stream = A.decl_stream("int8x64")
                    param_stream = A.decl_stream(params_dtype)
                    iau_stream = A.decl_stream("int32x64")
                    dpu_stream = A.decl_stream(out_dtype)
                    for reduce_vars in A.grid(*inner_grid, always_tuple=True):
                        with A.IFD(num=0):
                            ifd_stream.push(self._load(plan, matrix_ifd_buffer, loop_vars, reduce_vars))
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for reduce_vars in A.grid(*inner_grid, always_tuple=True):
                            acc += A.mvm_1x1(ifd_stream.pop(), self._imc(plan, matrix_imc, loop_vars, reduce_vars))
                        iau_stream.push(acc)
                    for slot in A.serial(width):
                        with A.IFD(num=1):
                            param_stream.push(_param_element(plan, chain_params, loop_vars, slot))
                    with A.DPU():
                        regs = A.array("float18x64", 2)
                        lut_tmp = A.var("float18x64")
                        lut_acc = A.var("float18x64")
                        regs[0] = A.cast(iau_stream.pop(), "float18x64")
                        dpu_stream.push(A.cast(_emit_dpu_chain(chain, regs, param_stream, lut_params,
                                                               lut_tmp.buffer, lut_acc.buffer), out_dtype))
                    with A.ODR():
                        A.where(_odr_valid(plan, loop_vars))
                        with A.If(_odr_valid(plan, loop_vars)):
                            with A.Then():
                                A.buffer_store(output_buffer.buffer, dpu_stream.pop(), self._odr(plan, loop_vars, off))
                            with A.Else():
                                A.drop(dpu_stream.pop())

    def _impl_slot_dpu(self) -> None:
        plan = self._plan()
        chain = self._chain()
        output_icr_tripc = plan.output_icr_tripc
        inner_grid = plan.inner_grid
        width = plan.width
        core = self.core
        out_dtype = self.output.dtype
        params_dtype = self.chain_params.dtype
        matrix_ifd_buffer = self.matrix_ifd.buffer
        matrix_imc = self.matrix_imc
        chain_params = self.chain_params
        lut_params = self.lut_params
        output_buffer = self.output
        off = int(self.out_offset)

        with A.script():
            for loop_vars in A.grid(*output_icr_tripc, always_tuple=True):
                with A.Datapath(kind=A.DP_MVMEXE, core=core):
                    ifd_stream = A.decl_stream("int8x64")
                    iau_stream = A.decl_stream("int32x64")
                    dpu_stream = A.decl_stream(out_dtype)
                    for reduce_vars in A.grid(*inner_grid, always_tuple=True):
                        with A.IFD(num=0):
                            ifd_stream.push(self._load(plan, matrix_ifd_buffer, loop_vars, reduce_vars))
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for reduce_vars in A.grid(*inner_grid, always_tuple=True):
                            acc += A.mvm_1x1(ifd_stream.pop(), self._imc(plan, matrix_imc, loop_vars, reduce_vars))
                        iau_stream.push(acc)
                    with A.DPU():
                        regs = A.array("float18x64", 2)
                        lut_tmp = A.var("float18x64")
                        lut_acc = A.var("float18x64")
                        regs[0] = A.cast(iau_stream.pop(), "float18x64")
                        dpu_stream.push(A.cast(_emit_dpu_chain(chain, regs, _resident(plan, chain_params, loop_vars, width),
                                                               lut_params, lut_tmp.buffer, lut_acc.buffer), out_dtype))
                    with A.ODR():
                        A.where(_odr_valid(plan, loop_vars))
                        with A.If(_odr_valid(plan, loop_vars)):
                            with A.Then():
                                A.buffer_store(output_buffer.buffer, dpu_stream.pop(), self._odr(plan, loop_vars, off))
                            with A.Else():
                                A.drop(dpu_stream.pop())

    def _impl_res(self) -> None:
        plan = self._plan()
        chain = self._chain()
        output_icr_tripc = plan.output_icr_tripc
        width = plan.width
        core = self.core
        out_dtype = self.output.dtype
        params_dtype = self.chain_params.dtype
        z_buffer = self.matrix_ifd.buffer
        matrix_imc = self.matrix_imc
        chain_params = self.chain_params
        lut_params = self.lut_params
        output_buffer = self.output
        off = int(self.out_offset)
        n_copies = int(self.res_copies)
        n_t = int(self.z_blocks)
        n_j = n_t + int(self.bias_row)  # bias rows: z "blocks" >= n_t read the constant -128 (only the first has weights)
        plain_odr = PLAIN_ODR

        with A.script():
            for loop_vars in A.grid(*output_icr_tripc, always_tuple=True):
                with A.Datapath(kind=A.DP_MVMEXE, core=core):
                    ifd_stream = A.decl_stream("int8x64")
                    param_stream = A.decl_stream(params_dtype)
                    iau_stream = A.decl_stream("int32x64")
                    dpu_stream = A.decl_stream(out_dtype)
                    for rr, j in A.grid(n_copies, n_j):
                        with A.IFD(num=0):
                            if n_j > n_t:
                                ifd_stream.push(A.if_then_else(j < n_t, _z_load(plan, z_buffer, loop_vars, j),
                                                               A.Broadcast(A.int8(-128), 64)))
                            else:
                                ifd_stream.push(_z_load(plan, z_buffer, loop_vars, j))
                    with A.pseudo.MatMul():
                        acc = A.mvm_accumulator()
                        A.reset_accumulator(acc)
                        for rr, j in A.grid(n_copies, n_j):
                            acc += A.mvm_1x1(ifd_stream.pop(), _row_imc(plan, matrix_imc, loop_vars, rr * n_j + j))
                        iau_stream.push(acc)
                    for slot in A.serial(width):
                        with A.IFD(num=1):
                            param_stream.push(_param_element(plan, chain_params, loop_vars, slot))
                    with A.DPU():
                        regs = A.array("float18x64", 2)
                        lut_tmp = A.var("float18x64")
                        lut_acc = A.var("float18x64")
                        regs[0] = A.cast(iau_stream.pop(), "float18x64")
                        dpu_stream.push(A.cast(_emit_dpu_chain(chain, regs, param_stream, lut_params,
                                                               lut_tmp.buffer, lut_acc.buffer), out_dtype))
                    if plain_odr:  # every output index is valid (no ICR remainder): unpredicated store
                        with A.ODR():
                            A.buffer_store(output_buffer.buffer, dpu_stream.pop(), _odr_index_off(plan, loop_vars, off))
                    else:
                        with A.ODR():
                            A.where(_odr_valid(plan, loop_vars))
                            with A.If(_odr_valid(plan, loop_vars)):
                                with A.Then():
                                    A.buffer_store(output_buffer.buffer, dpu_stream.pop(), _odr_index_off(plan, loop_vars, off))
                                with A.Else():
                                    A.drop(dpu_stream.pop())


atomic_slot_conv = register_op(SlotConvDPUChain, "user.atomic.slot_convolution_dpu_chain",
                               generation=HardwareGeneration.OMEGA, atomic=True)


# ----------------------------------------------------------------------------- weights
def bias_block(rows):
    """R (Co,) -> (OB, 64 in lanes, 64 out lanes) int8 whose lane sums are R (times the -128 input = bias)."""
    r = np.asarray(rows, np.int64).reshape(-1, 64)  # (OB, out lane)
    base = np.floor_divide(r, 64)
    rem = r - 64 * base
    lane = np.arange(64).reshape(1, 64, 1)
    blk = base[:, None, :] + (lane < rem[:, None, :])
    assert np.abs(blk).max() <= 127
    return blk.astype(np.int8)


def append_bias(wpk, rows):
    """1x1 packed weight (OB, 1, 1, CI, 64) -> (OB, 1, 1, CI + 64, 64) with the bias row block last."""
    return np.concatenate([wpk, bias_block(rows)[:, None, None]], axis=3)


def pack_res_weight(w, parts, cb, rows=None):
    """1x1 weight (Co, CB*64, 1, 1) + identity tiles parts (n, Co) -> (OB, n*T*64, 64) IMC rows per output
    block, T = CB + OB (see the module doc). With rows (bias row R): (OB, n*(T+1)*64, 64), the bias block
    as z block T of copy 0."""
    co = w.shape[0]
    ob = co // 64
    t = cb + ob
    n = parts.shape[0]
    out = np.zeros((ob, n, t + (rows is not None), 64, 64), np.int8)  # [out block, copy, z block, in lane, out lane]
    if rows is not None:
        out[:, 0, t] = bias_block(rows)
    out[:, 0, :cb] = w.reshape(ob, 64, cb, 64).transpose(0, 2, 3, 1)
    lane = np.arange(64)
    for r in range(n):
        for blk in range(ob):
            out[blk, r, cb + blk, lane, lane] = parts[r, blk * 64:(blk + 1) * 64]
    return out.reshape(ob, -1, 64)


def widen_input(w, cb):
    """A conv reading z (T blocks) whose real input is the identity slot: zero weights on the first CB blocks."""
    co, ci, kh, kw = w.shape
    out = np.zeros((co, cb * 64 + ci, kh, kw), np.int8)
    out[:, cb * 64:] = w
    return out


# ----------------------------------------------------------------------------- wrappers
def _imc(wpk):
    """packed weight (OBtot, ..., 64) constant -> loaded IMC (rows, OBtot)."""
    obt = int(wpk.shape[0])
    rows = int(np.prod(wpk.shape[1:-1])) // 64
    weight = A.alloc_constant(wpk, dtype="int8x64")
    rw = A.alloc_buffer((obt, rows * 64), "int8x64", data=weight.data)
    imc = A.alloc_imc((rows, obt))
    atomic.load_imc(rw, imc, input_is_transposed=True)
    return imc


def slot_conv(data, wpk, kernel, stride, padding, chain, icr, out_buf, out_offset, bias_row=0, dw=0, pad_val=0,
              in_offset=0, shared_tap=0, in_blocks=0, out_stride=1, out_py=0, out_px=0):
    """conv (+ICR) + DPU chain; output into channel blocks [out_offset, ...) of out_buf. dw=1: depthwise on ONE
    channel block (input block in_offset; wpk = pack_weight(dw_dense(w)) for that block): with several output
    blocks the SDK's lower_virtual_imc assumes the input stream repeats per output block and fails."""
    cout = int(wpk.shape[0]) // icr * 64
    spatial = tuple(int(d) for d in data.shape[1:-1])
    spec, cparams, lparams = cdc.compile_chain(chain, cout)
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=CP_SCOPE or data.scope())
    lp = None if lparams is None else A.alloc_constant(lparams, dtype="float32x64", scope=CP_SCOPE or data.scope())
    imc = _imc(wpk)
    atomic_slot_conv(
        data, imc, dimensionality=2, batch_size=int(data.shape[0]), input_channels=int(data.shape[-1]) * 64,
        output_channels=cout, spatial_dims=spatial, kernel_window=kernel, stride=stride,
        dilation=(1, 1), padding=padding, icr_factor=icr, swicr=False, output=out_buf,
        chain=spec, chain_params=cp, lut_params=lp, out_offset=out_offset, bias_row=bias_row,
        resident=_use_resident(wpk), dw=dw, pad_val=pad_val, in_offset=in_offset, shared_tap=shared_tap,
        in_blocks=in_blocks, out_stride=out_stride, out_py=out_py, out_px=out_px)


def dw_dense(w):
    """depthwise weight (C, 1, kh, kw) -> per-block dense (C, 64, kh, kw): diagonal 64x64 tiles (for pack_weight)"""
    c, _, kh, kw = w.shape
    out = np.zeros((c, 64, kh, kw), np.int8)
    lane = np.arange(c) % 64
    out[np.arange(c), lane] = w[:, 0]
    return out


def res_conv(z, wext, chain, n_copies, cb, out_buf, out_offset, bias_row=0):
    """Fused 1x1 conv + residual over z (T = cb + OB blocks); int8 output into out_buf at out_offset."""
    ob = int(wext.shape[0])
    cout = ob * 64
    spatial = tuple(int(d) for d in z.shape[1:-1])
    spec, cparams, _ = cdc.compile_chain(chain, cout)
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=CP_SCOPE or z.scope())
    imc = _imc(wext)
    atomic_slot_conv(
        z, imc, dimensionality=2, batch_size=int(z.shape[0]), input_channels=int(z.shape[-1]) * 64,
        output_channels=cout, spatial_dims=spatial, kernel_window=(1, 1), stride=(1, 1),
        dilation=(1, 1), padding=(0, 0), icr_factor=1, swicr=False, output=out_buf,
        chain=spec, chain_params=cp, lut_params=None, out_offset=out_offset,
        res_copies=n_copies, z_blocks=cb + ob, bias_row=bias_row, resident=_use_resident(wext))


def pack_1x1_bias(w, rows):
    """1x1 weight (Co, C*64, 1, 1) + bias row R -> (OB, (C+1)*64, 64) rows for conv1x1_bias."""
    co, ci = w.shape[:2]
    ob, c = co // 64, ci // 64
    out = np.zeros((ob, c + 1, 64, 64), np.int8)
    out[:, :c] = w[:, :, 0, 0].reshape(ob, 64, c, 64).transpose(0, 2, 3, 1)
    out[:, c] = bias_block(rows)
    return out.reshape(ob, -1, 64)


def conv1x1_bias(data, wrows, chain, out_buf, out_offset):
    """Stride-1 1x1 conv over all C blocks of data with the bias as an MVM row (the res datapath with
    one copy and no identity tiles). Needs C >= 2: with a 1-block input the -128 row misreads on the device
    (bias_test2.py H 1 OB; also with 2 bias rows, other predicate forms or a clamped index)."""
    ob = int(wrows.shape[0])
    c = int(data.shape[-1])
    spec, cparams, _ = cdc.compile_chain(chain, ob * 64)
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=CP_SCOPE or data.scope())
    imc = _imc(wrows)
    atomic_slot_conv(
        data, imc, dimensionality=2, batch_size=int(data.shape[0]), input_channels=c * 64,
        output_channels=ob * 64, spatial_dims=tuple(int(d) for d in data.shape[1:-1]), kernel_window=(1, 1),
        stride=(1, 1), dilation=(1, 1), padding=(0, 0), icr_factor=1, swicr=False, output=out_buf,
        chain=spec, chain_params=cp, lut_params=None, out_offset=out_offset,
        res_copies=1, z_blocks=c, bias_row=1, resident=_use_resident(wrows))


# ----------------------------------------------------------------------------- elementwise with a broadcast rhs
from axelera.compiler.axten.ops.vision.binary_dpu_chain import BinaryDPUChain  # noqa: E402
from axelera.compiler.axten.ops.vision.convolution_dpu_chain import _TIR_OPS, compile_scalar_chain  # noqa: E402


def _bcast_load(buf, loop_vars):
    """rhs (N, 1, 1, CB) read at the lhs position's (n, 0, 0, cb)"""
    return buf[loop_vars[0], 0, 0, loop_vars[3]]


class BcastBinaryDPUChain(BinaryDPUChain):
    """binary_dpu_chain whose rhs is (N, 1, 1, CB), broadcast over H and W (a squeeze-excite gate)"""

    def validate(self) -> None:
        ls, rs = [int(d) for d in self.lhs.shape], [int(d) for d in self.rhs.shape]
        assert len(ls) == 4 and rs == [ls[0], 1, 1, ls[3]], f"bcast rhs {rs} vs lhs {ls}"

    def implementation(self) -> None:
        chain = self._chain()
        shape = tuple(int(d) for d in self.lhs.shape)
        base = _TIR_OPS[self.base_op]
        core = self.core
        lhs_dtype = "int32x64" if self.lhs.dtype == "int8x64" else self.lhs.dtype
        rhs_dtype = "int32x64" if self.rhs.dtype == "int8x64" else self.rhs.dtype
        out_dtype = self.output.dtype
        lhs, rhs, chain_params, lut_params = self.lhs, self.rhs, self.chain_params, self.lut_params
        output_buffer = self.output
        with A.script():
            for loop_vars in A.grid(*shape, always_tuple=True):
                with A.Datapath(core=core):
                    ifd0_stream = A.decl_stream(lhs_dtype)
                    ifd1_stream = A.decl_stream(rhs_dtype)
                    dpu_stream = A.decl_stream(out_dtype)
                    with A.IFD(num=0):
                        ifd0_stream.push(lhs[loop_vars])
                    with A.IFD(num=1):
                        ifd1_stream.push(_bcast_load(rhs, loop_vars))
                    with A.DPU():
                        regs = A.array("float18x64", 2)
                        lut_tmp = A.var("float18x64")
                        lut_acc = A.var("float18x64")
                        regs[0] = A.cast(ifd0_stream.pop(), "float18x64")
                        regs[1] = A.cast(ifd1_stream.pop(), "float18x64")
                        regs[0] = base(regs[0], regs[1])
                        dpu_stream.push(A.cast(_emit_dpu_chain(chain, regs, chain_params, lut_params,
                                                               lut_tmp.buffer, lut_acc.buffer), out_dtype))
                    with A.ODR():
                        output_buffer[loop_vars] = dpu_stream.pop()


atomic_bcast_binary = register_op(BcastBinaryDPUChain, "user.atomic.bcast_binary_dpu_chain",
                                  generation=HardwareGeneration.OMEGA, atomic=True)


def binary_chain(lhs, rhs, base_op, chain, out_buf, bcast=0):
    """chain(base_op(lhs, rhs)) into out_buf; chain constants per tensor; bcast: rhs is (N, 1, 1, CB)"""
    spec, params_np, lut_np = compile_scalar_chain(chain)
    cp = None if params_np is None else A.alloc_constant(params_np, dtype="float32x64", scope=CP_SCOPE or lhs.scope())
    lp = None if lut_np is None else A.alloc_constant(lut_np, dtype="float32x64", scope=CP_SCOPE or lhs.scope())
    op = atomic_bcast_binary if bcast else __import__(
        "axelera.compiler.axten.ops.vision.binary_dpu_chain", fromlist=["x"]).atomic_binary_dpu_chain
    op(lhs, rhs, base_op=base_op, chain=spec, chain_params=cp, lut_params=lp, output=out_buf)


# ----------------------------------------------------------------------------- bilinear resize, output-tiled
def bilinear_resize_tiled(data, in_hw, out_hw, align_corners=False, tile=64):
    """axten bilinear_resize with every matmul's output columns split into <= `tile` lanes (the SDK op's executor
    fails to load once a padded output side reaches 128, e.g. 64x64 -> 96x96; rs_test.py). Same numerics: int8
    blend matrices (1/127), int8 between the passes. data (B, H, W, CB) int8x64 -> (B, OH, OW, CB) int8x64."""
    from axelera.compiler.axten.ops.vision.bilinear_resize import COEFF_SCALE, resize_matrix_int8
    from axelera.compiler.alto import axol
    from axelera.compiler.alto.compiler.op_registry import BufferInfo  # noqa: F811
    b, in_h, in_w, cb = (int(v) for v in data.shape)
    if cb > 1:  # one channel block at a time (several blocks fail to load: 28x28x4 -> 56x56, rs_test.py)
        out_h, out_w = (int(v) for v in out_hw)
        out = A.alloc_buffer((b, out_h, out_w, cb), "int8x64", scope=data.scope())
        for k in range(cb):
            part = bilinear_resize_tiled(axol.atomic.slice(data, dim=3, start=k, end=k + 1), in_hw, out_hw,
                                         align_corners, tile)
            axol.atomic.strided_write(out, part, offset=k, dim=3)
        return out
    hp, wp = ceil(in_h / 64) * 64, ceil(in_w / 64) * 64
    if (hp, wp) != (in_h, in_w):
        data = axol.atomic.pad(data, pad=((0, 0), (0, hp - in_h), (0, wp - in_w), (0, 0)), mode="constant", value=0)
    out_h, out_w = (int(v) for v in out_hw)
    mp, pp = ceil(out_w / 64) * 64, ceil(out_h / 64) * 64
    wm = resize_matrix_int8(in_w, out_w, align_corners, pad_n=wp, pad_m=mp)  # (wp, mp/64, 64)
    hm = resize_matrix_int8(in_h, out_h, align_corners, pad_n=hp, pad_m=pp)

    def mm(a, mat, n_rows):
        """a (B, X, Y, K_b) @ mat (K, N_b, 64) in N tiles -> int8 (B, X, Y, N_b) after * 1/127"""
        nb = mat.shape[1]
        acc = A.alloc_buffer((b, int(a.shape[1]), int(a.shape[2]), nb), "float32x64", scope=a.scope())
        for j in range(0, nb, tile // 64):
            m_j = A.alloc_constant(np.ascontiguousarray(mat[:, j:j + tile // 64]), dtype="int8x64")
            part = axol.core.matmul(a, m_j, BufferInfo(dtype="float32x64"))
            axol.atomic.strided_write(acc, part, offset=j, dim=3)
        return axol.atomic.dpu_cast(axol.atomic.mul(acc, 1.0 / COEFF_SCALE), BufferInfo(dtype="int8x64"))

    t = axol.core.transpose(data, dims=(0, 1, 3, 2))   # (B, H, C, W_b)
    y = mm(t, wm, wp)                                   # (B, H, C, M_b)
    t2 = axol.core.transpose(y, dims=(0, 2, 3, 1))     # (B, C, M, H_b)
    # the H pass in 64-row output tiles, each transposed on its own: a 128 x 128 (P, M) transpose does not load
    # ... and per 64-channel block (a 64 x 128 x 2-block transpose does not load either)
    out = A.alloc_buffer((b, pp, mp, cb), "int8x64", scope=data.scope())
    for j in range(pp // 64):
        rows = A.alloc_buffer((b, 64, mp, cb), "int8x64", scope=data.scope()) if cb > 1 else None
        for k in range(cb):
            t2k = axol.atomic.slice(t2, dim=1, start=64 * k, end=64 * k + 64) if cb > 1 else t2
            y2 = mm(t2k, hm[:, j:j + 1], hp)                 # (B, 64, M, 1)
            part = axol.core.transpose(y2, dims=(0, 3, 2, 1))  # (B, 64 rows, M, 1)
            if cb > 1:
                axol.atomic.strided_write(rows, part, offset=k, dim=3)
            else:
                rows = part
        axol.atomic.strided_write(out, rows, offset=j * 64, dim=1)
    if pp != out_h:
        out = axol.atomic.slice(out, dim=1, start=0, end=out_h)
    if mp != out_w:
        out = axol.atomic.slice(out, dim=2, start=0, end=out_w)
    return out
