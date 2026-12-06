#!/usr/bin/env python3
"""One conv layer (int8, fused scale->int8 epilogue) at batch B via axten's convolution_dpu_chain.
Weights are loaded into the IMC once and reused for all B images.
Usage: conv_batch.py B H W CIN COUT K STRIDE   (env DEVLOG=1 for device cycles)"""
import os, re, statistics, sys, tempfile, time
from pathlib import Path
B, H, W, CIN, COUT, KS, ST = map(int, sys.argv[1:8])
PAD = KS // 2
WORK = Path(tempfile.mkdtemp(prefix="convb-", dir=os.path.expanduser("~/layerprof")))
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.config import HardwareGeneration
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.compiler.alto.axol import atomic
from axelera.runtime import Context

CB, OB = CIN // 64, COUT // 64
OH = (H + 2 * PAD - KS) // ST + 1
OW = (W + 2 * PAD - KS) // ST + 1
rng = np.random.default_rng(0)
Wt = rng.integers(-4, 4, (COUT, CIN, KS, KS), dtype=np.int8)        # torch layout
WPK = Wt.reshape(OB, 64, CIN, KS, KS).transpose(0, 3, 4, 2, 1).copy()  # (OB, kh, kw, CIN, 64)
X = rng.integers(-8, 8, (B, H, W, CIN), dtype=np.int8)
ICR = int(os.environ.get("ICR", "1"))
if ICR > 1:
    # Dense-kernel ICR: the IFD reads a window widened by (ICR-1)*stride along x, and IMC column block
    # r*OB + ob holds replica r: the kernel shifted right by r*stride inside that window, zeros elsewhere.
    from axelera.compiler.alto.axol.utils import calculate_new_icr_params, icr_has_dense_kernel
    assert icr_has_dense_kernel(ICR, KS, ST, 1), "only the dense-kernel ICR case is handled"
    NKX, _ = calculate_new_icr_params(ICR, KS, ST, 1)
    assert NKX == KS + (ICR - 1) * ST, (NKX, KS, ICR, ST)
    Wr = np.zeros((ICR, COUT, CIN, KS, NKX), np.int8)
    for r in range(ICR):
        Wr[r, :, :, :, r * ST:r * ST + KS] = Wt
    WPK = Wr.reshape(ICR * OB, 64, CIN, KS, NKX).transpose(0, 3, 4, 2, 1).copy()
SCALE = 1.0 / 256
QP = np.tile(np.array([[SCALE], [0.0]], np.float32), (OB, 64))  # [scale, zp] per output block
CFG = __import__("json").loads(os.environ.get("CFG", "{}"))

OPLINE = {
    "chain": ('conv_icr(xs, WPK, (KS, KS), (ST, ST), (PAD, PAD), [cdc.mul(SCALE)], ICR)' if ICR > 1 else
              'cdc.convolution_dpu_chain(xs, WPK, stride=(ST, ST), padding=(PAD, PAD), chain=[cdc.mul(SCALE)], output_dtype="int8x64")'),
    "core": 'axol.core.convolution(xs, WPK, stride=(ST, ST), dilation=(1, 1), padding=(PAD, PAD), output=BufferInfo(dtype="int8x64"))',
    # fused per-channel requantize round_clip(acc*scale+zp) (no relu step)
    "coreq": 'axol.core.convolution(xs, WPK, stride=(ST, ST), dilation=(1, 1), padding=(PAD, PAD), qparams=A.alloc_constant(QP, dtype="float32x64", scope=A.L1))',
    "chainx": 'cdc.convolution_dpu_chain(xs, WPK, stride=(ST, ST), padding=(PAD, PAD), chain=CHAIN, output_dtype="int8x64")',
    "chain3": 'cdc.convolution_dpu_chain(xs, WPK, stride=(ST, ST), padding=(PAD, PAD), chain=[cdc.mul(SCALE), cdc.add(1.0), cdc.relu()], output_dtype="int8x64")',
}[os.environ.get("CONVOP", "chain")]
# The prim_func body is PARSED, not executed: choose the op here, in the source text, never with a Python
# conditional inside the body (both branches would be emitted).
SRC = f"""@A.ir_module
class Conv:
    @A.prim_func
    def main(x: A.Buffer(({B}, {H}, {W}, {CB}), "int8x64", scope=A.DDR)):
        o = A.alloc_buffer(({B}, {OH}, {OW}, {OB}), "int8x64", scope=A.DDR)
        xs = A.alloc_buffer(({B}, {H}, {W}, {CB}), "int8x64", scope=A.L1)
        axol.atomic.copy(x, output=xs)
        y = {OPLINE}
        axol.atomic.copy(y, output=o)
        A.output(o)
"""
(WORK / "module_src.py").write_text(SRC)
from axelera.compiler.alto.compiler.op_registry import BufferInfo
from axelera.compiler.alto.axol.utils import calculate_convolution_output_shape


def conv_icr(data, wpk, kernel, stride, padding, chain, icr):
    """convolution_dpu_chain for dense-kernel ICR: the IMC gets the widened, replicated weight
    (icr*OB, kh, kw + (icr-1)*sx, CIN, 64) while the op is told the ORIGINAL kernel window."""
    weight = A.alloc_constant(wpk, dtype="int8x64")
    ob_total = wpk.shape[0]
    rows = int(np.prod(wpk.shape[1:-1])) // 64
    cin = int(data.shape[-1]) * 64
    cout = ob_total // icr * 64
    spatial = tuple(int(d) for d in data.shape[1:-1])
    spec, cparams, lparams = cdc.compile_chain(chain, cout)
    out = BufferInfo(shape=calculate_convolution_output_shape(int(data.shape[0]), cout, kernel, spatial,
                                                              stride, padding, (1, 1)),
                     dtype="int8x64", scope=data.scope())
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=data.scope())
    rw = A.alloc_buffer((ob_total, rows * 64), "int8x64", data=weight.data)
    imc = A.alloc_imc((rows, ob_total))
    atomic.load_imc(rw, imc, input_is_transposed=True)
    return cdc.atomic_convolution_dpu_chain(
        data, imc, dimensionality=2, batch_size=int(data.shape[0]), input_channels=cin,
        output_channels=cout, spatial_dims=spatial, kernel_window=kernel, stride=stride,
        dilation=(1, 1), padding=padding, icr_factor=icr, swicr=False, output=out,
        chain=spec, chain_params=cp, lut_params=None)
ns = dict(A=A, axol=axol, cdc=cdc, WPK=WPK, QP=QP, CHAIN=eval(os.environ.get('CHAIN', '[]'), dict(cdc=cdc, np=np, SCALE=SCALE, COUT=COUT)), SCALE=SCALE, ST=ST, PAD=PAD, ICR=ICR, KS=KS, BufferInfo=BufferInfo, conv_icr=conv_icr)
exec(compile(SRC, str(WORK / "module_src.py"), "exec"), ns)
Conv = ns["Conv"]

axm = alto_compile(Conv, AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                    generation=HardwareGeneration.OMEGA, num_cores=1, **CFG))
ctx = Context(); m = ctx.load_model(str(axm))
conn = ctx.device_connect(None, num_sub_devices=1)
inst = conn.load_model_instance(m, num_sub_devices=1, aipu_cores=1)
xin = X.reshape(B, H, W, CB, 64)
out = [np.zeros((B, OH, OW, OB, 64), np.int8)]
for _ in range(3): inst.run([xin], out)
dev = ctx.list_devices()[0]
ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
walls = []
for _ in range(10):
    t0 = time.perf_counter(); inst.run([xin], out); walls.append(time.perf_counter() - t0)
cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles", ctx.device_peek_log(dev, "aicore0")))
# reference
xp = np.pad(X.astype(np.int64), ((0, 0), (PAD, PAD), (PAD, PAD), (0, 0)))
acc = np.zeros((B, OH, OW, COUT), np.int64)
Wk = Wt.astype(np.int64)
for ky in range(KS):
    for kx in range(KS):
        patch = xp[:, ky:ky + ST * OH:ST, kx:kx + ST * OW:ST, :]
        acc += patch @ Wk[:, :, ky, kx].T
ref = np.clip(np.round(acc * SCALE), -128, 127)
got = out[0].reshape(B, OH, OW, COUT).astype(np.int64)
d = np.abs(got - ref)
macs = B * OH * OW * COUT * CIN * KS * KS
c = cyc[len(cyc) // 2] if cyc else 0
print(f"ICR={ICR} B={B} {H}x{W} {CIN}->{COUT} k{KS} s{ST}: device {c} cycles = {c/800:.0f} us, {c/B:.0f} cycles/image, "
      f"MVM util {macs/(c*32768) if c else 0:.1%}, wall {statistics.median(walls)*1e6:.0f} us, "
      f"exact {np.mean(d == 0):.4f}, max err {d.max()}", flush=True)
