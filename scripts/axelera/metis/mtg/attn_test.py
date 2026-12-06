"""one SDK SDPA (one head), DDR in -> DDR out: card vs the SDK emulation vs nn.sdpa_np.
    python attn_test.py B N D [NQ]     (N keys, NQ queries (default N), head dim D, a multiple of 64)"""
import os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.axol.core.scaled_dot_product_attention import _sdpa_emulation
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.config import HardwareGeneration
from axelera.runtime import Context

import nn

B, N, D = (int(v) for v in sys.argv[1:4])
NQ = int(sys.argv[4]) if len(sys.argv) > 4 else N
DB, CTX = D // 64, -(-N // 64) * 64
rng = np.random.default_rng(0)
q = rng.integers(-64, 64, (B, NQ, D)).astype(np.int8)
k = rng.integers(-64, 64, (B, N, D)).astype(np.int8)
v = rng.integers(-128, 128, (B, N, D)).astype(np.int8)
qk = q.astype(np.int64) @ k.transpose(0, 2, 1)
scale = float(8.0 / np.percentile(np.abs(qk), 99.9))
exp_l, inv_l = nn.exp_luts(float(np.log(254.0))), nn.inv_luts(float(CTX))
oqs = np.full(D, 0.9, np.float32)
nn.DEVICE_SDPA = False
emu_port = nn.sdpa_np(q, k, v, scale, exp_l, inv_l, 127.0, 1 / 127.0, oqs)
nn.DEVICE_SDPA = True
ref = nn.sdpa_np(q, k, v, scale, exp_l, inv_l, 127.0, 1 / 127.0, oqs)


def bc(x):
    return np.full((1, 1, 1, 1, 64), x, np.float32)


EXP = np.stack([l.table() for l in exp_l])
INV = np.stack([l.table() for l in inv_l])
SDQ, WQ, ODQ, ZP = bc(scale), bc(127.0), bc(1 / 127.0), bc(0.0)
QMIN, QMAX = bc(-128.0), bc(127.0)
OQ = np.zeros((2 * DB, 64), np.float32)
OQ[0::2] = oqs.reshape(DB, 64)
MASK = np.zeros((NQ, CTX // 64, 64), np.int8)
MASK.reshape(NQ, CTX)[:, N:] = -127

# the SDK's own emulation
emu_out = np.zeros((B, 1, NQ, DB, 64), np.int8)
pk = lambda x, n: np.pad(x, ((0, 0), (0, n - x.shape[1]), (0, 0))).reshape(B, 1, n, DB, 64)
_sdpa_emulation(pk(q, NQ), pk(k, CTX), pk(v, CTX), SDQ, EXP, INV, WQ, ZP, QMIN, QMAX, ODQ, ZP, ZP, MASK, emu_out,
                is_causal=False, enable_gqa=False, use_newton_raphson=True, scale=1.0, neg_exp_method="additive",
                inv_method="additive", generation=HardwareGeneration.OMEGA, output_quantizer=OQ)
emu_out = emu_out.reshape(B, NQ, D)
print(f"nn.sdpa_np(DEVICE_SDPA=False) vs SDK emulation: exact {np.array_equal(emu_port, emu_out)}", flush=True)

pad = CTX - N
src = f'''@A.ir_module
class Net:
    @A.prim_func
    def main(q: A.Buffer(({B}, 1, {NQ}, {DB}), "int8x64", scope=A.DDR), k: A.Buffer(({B}, 1, {N}, {DB}), "int8x64", scope=A.DDR),
             v: A.Buffer(({B}, 1, {N}, {DB}), "int8x64", scope=A.DDR)):
        kc = axol.aten.constant_pad_nd(k, (0, 0, 0, {pad}), 0) if {pad} else k
        vc = axol.aten.constant_pad_nd(v, (0, 0, 0, {pad}), 0) if {pad} else v
        o = axol.core.scaled_dot_product_attention(q, kc, vc, A.alloc_constant(SDQ, "float32x64"),
            A.alloc_constant(EXP, "float32x64"), A.alloc_constant(INV, "float32x64"), A.alloc_constant(WQ, "float32x64"),
            A.alloc_constant(ZP, "float32x64"), A.alloc_constant(QMIN, "float32x64"), A.alloc_constant(QMAX, "float32x64"),
            A.alloc_constant(ODQ, "float32x64"), A.alloc_constant(ZP, "float32x64"), A.alloc_constant(ZP, "float32x64"),
            A.alloc_constant(MASK, "int8x64"), is_causal=False, scale=1.0, use_newton_raphson=True,
            neg_exp_method=ChainedLUTMethod.ADDITIVE, inv_method=ChainedLUTMethod.ADDITIVE,
            attention_output_quantizer=A.alloc_constant(OQ, "float32x64"){os.environ.get("EXTRA", "")})
        A.evaluate(A.output(o))
'''
from axelera.compiler.alto.axol.utils.lut_chain import ChainedLUTMethod
wd = tempfile.mkdtemp(prefix="attn-", dir=HERE)
open(f"{wd}/src.py", "w").write(src)
ns = dict(A=A, axol=axol, SDQ=SDQ, EXP=EXP, INV=INV, WQ=WQ, ZP=ZP, QMIN=QMIN, QMAX=QMAX, ODQ=ODQ, MASK=MASK, OQ=OQ,
          ChainedLUTMethod=ChainedLUTMethod)
exec(compile(src, f"{wd}/src.py", "exec"), ns)
axm = alto_compile(ns["Net"], AltoConfig(output_dir=wd, clean_output_dir=True, generation=HardwareGeneration.OMEGA,
                                         num_cores=1))
ctx = Context()
m = ctx.load_model(str(axm))
inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(m, num_sub_devices=1, aipu_cores=1)
out = np.zeros((B, 1, NQ, DB, 64), np.int8)
inst.run([q.reshape(B, 1, NQ, DB, 64), k.reshape(B, 1, N, DB, 64), v.reshape(B, 1, N, DB, 64)], [out])
out = out.reshape(B, NQ, D)
np.savez(os.path.join(HERE, "attn_last.npz"), q=q, k=k, v=v, out=out, scale=scale)
for name, r in (("SDK emulation", emu_out), ("nn.sdpa_np", ref)):
    print(f"card vs {name}: exact {np.array_equal(out, r)} (mismatch {np.mean(out != r):.4f}, "
          f"max {np.abs(out.astype(int) - r).max()})")
f = np.exp((qk * scale) - (qk * scale).max(-1, keepdims=True))
real = np.clip(np.rint((f / f.sum(-1, keepdims=True)) @ v * 0.9), -128, 127)
print(f"card vs float softmax attention: max |diff| {np.abs(out - real).max():.0f}, "
      f"mean |diff| {np.abs(out - real).mean():.3f} LSB")
