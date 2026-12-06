"""1x1 slot_conv with a bias row over a C-block input: bias_test2.py H C OB"""
import os, sys, tempfile
from pathlib import Path
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.config import HardwareGeneration
from axelera.runtime import Context
import fused_conv, r50q

H, C, OB = map(int, sys.argv[1:4])
RES = os.environ.get("RES") == "1"
WORK = Path(tempfile.mkdtemp(prefix="bt2-", dir=os.path.expanduser("~/layerprof")))
rng = np.random.default_rng(0)
w = np.clip(np.round(rng.normal(0, 24, (OB * 64, C * 64, 1, 1))), -127, 127).astype(np.int8)
m = np.full(OB * 64, 0.002, np.float32)
r = rng.integers(-300, 300, OB * 64)
x = rng.integers(-60, 60, (1, H, H, C * 64)).astype(np.int8)
acc = r50q.conv_int(x, w, 1, 0)
ref = r50q.round_clip(r50q.rf18(r50q.rf18((acc - 128 * r).astype(np.float32)) * r50q.rf18(m)))
pk = lambda w: w.reshape(w.shape[0] // 64, 64, *w.shape[1:]).transpose(0, 3, 4, 2, 1).copy()
if RES:  # via the res path: n_copies=1 with no identity tiles == plain 1x1 over all C blocks
    wr = fused_conv.pack_1x1_bias(w, r)
    if os.environ.get("NOBIAS"):
        raise SystemExit("NOBIAS dropped")
        ref = r50q.round_clip(r50q.rf18(r50q.rf18(acc.astype(np.float32)) * r50q.rf18(m)))
    WP = wr
    call = f"fused_conv.conv1x1_bias(xs, WP, [cdc.mul(M)], y, 0)"
else:
    WP = fused_conv.append_bias(pk(w), r)
    call = f"fused_conv.slot_conv(xs, WP, (1, 1), (1, 1), (0, 0), [cdc.mul(M)], 1, y, 0, 1)"
if os.environ.get("CHAIN") is not None:  # timing: plain conv_dpu_chain with this chain (no bias row)
    WP = np.ascontiguousarray(pk(w))
    nrep = int(os.environ.get("REP", "1"))
    call = "\n        ".join(f"y{i} = cdc.convolution_dpu_chain(xs, WP, chain={os.environ['CHAIN']}, output_dtype='int8x64')"
                             for i in range(nrep)) + f"\n        y = y{nrep - 1}"
    os.environ.pop("REP", None)
if os.environ.get("BASE") == "1":
    call = "axol.atomic.copy(xs, output=y)"
elif os.environ.get("REP"):
    call = "\n        ".join([call] * int(os.environ["REP"]))
SRC = f"""@A.ir_module
class Net:
    @A.prim_func
    def main(x: A.Buffer((1, {H}, {H}, {C}), "int8x64", scope=A.DDR)):
        xs = A.alloc_buffer((1, {H}, {H}, {C}), "int8x64", scope=A.L1)
        axol.atomic.copy(x, output=xs)
        {'' if os.environ.get("CHAIN") is not None else f'y = A.alloc_buffer((1, {H}, {H}, {OB}), "int8x64", scope=A.L1)'}
        {call}
        o = A.alloc_buffer((1, {H}, {H}, {OB}), "int8x64", scope=A.DDR)
        axol.atomic.copy(y, output=o)
        A.output(o)
"""
(WORK / "m.py").write_text(SRC)
ns = dict(A=A, axol=axol, cdc=cdc, fused_conv=fused_conv, WP=WP, M=m)
exec(compile(SRC, str(WORK / "m.py"), "exec"), ns)
axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                         generation=HardwareGeneration.OMEGA, num_cores=1))
ctx = Context()
inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(ctx.load_model(str(axm)), num_sub_devices=1, aipu_cores=1)
out = [np.zeros((1, H, H, OB, 64), np.int8)]
import re
dev = ctx.list_devices()[0]
for c_ in range(4):
    ctx.device_set_log_level(dev, f"aicore{c_}", "wrn"); ctx.device_clear_log(dev, f"aicore{c_}")
for _ in range(5):
    inst.run([x.reshape(1, H, H, C, 64)], out)
cyc = sorted(int(v) for c_ in range(4) for v in re.findall(r"ai_core_kernel_\d+ (\d+) cycles", ctx.device_peek_log(dev, f"aicore{c_}")))
print(f"device {cyc[len(cyc)//2]} cycles = {cyc[len(cyc)//2] / (H*H*OB):.2f} per output PWORD", flush=True)
got = out[0].reshape(ref.shape)
print(f"H={H} C={C} OB={OB} RES={RES}: exact {np.array_equal(got, ref)} match {np.mean(got == ref):.3f}", flush=True)
if not np.array_equal(got, ref):
    bbk = fused_conv.bias_block(r).astype(np.int64)  # (OB, in, out)
    E0 = lambda a: r50q.round_clip(r50q.rf18(r50q.rf18(a.astype(np.float32)) * r50q.rf18(m)))
    xf = x.reshape(-1, C * 64).astype(np.int64)
    bias_c = lambda v: np.concatenate([np.full((1, 64), v, np.int64) @ bbk[o] for o in range(OB)], -1)
    for name, extra in (("data block 0 of same pixel", np.concatenate([xf[:, :64] @ bbk[o] for o in range(OB)], -1)),
                        ("constant 0", 0 * bias_c(0)), ("constant +127", bias_c(127)), ("constant -1", bias_c(-1)),
                        ("constant 1", bias_c(1))):
        h = E0(acc + extra.reshape(acc.shape[:-1] + (-1,)) if np.ndim(extra) else acc)
        print(f"  bias row = {name}: match {np.mean(got == h):.3f}")
    wd = w[:, :, 0, 0].astype(np.int64)  # (Co, Ci)
    bias_full = np.concatenate([bbk[o] for o in range(OB)], -1)  # (64 in, Co)
    data_term = xf @ wd.T
    cands = {"swapped rows": -128 * wd.sum(1)[None, :] + xf[:, :64] @ bias_full,
             "only bias": -128 * bias_full.sum(0)[None, :] + 0 * data_term,
             "only data": data_term,
             "data + data@bias": data_term + xf[:, :64] @ bias_full,
             "bias twice": data_term - 256 * bias_full.sum(0)[None, :],
             "-128 everywhere": -128 * wd.sum(1)[None, :] - 128 * bias_full.sum(0)[None, :]}
    for k, a in cands.items():
        print(f"  {k}: match {np.mean(got == E0(a.reshape(acc.shape))):.3f}")
