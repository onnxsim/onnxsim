"""compile + run one depthwise slot_conv per shape; check against numpy. args: H CB STRIDE [batch]"""
import os, sys, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.config import HardwareGeneration
from axelera.runtime import Context
import fused_conv
from metis import pack_weight
H, CB, S = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
ICR = int(os.environ.get("ICR", "1"))
SHARED = int(os.environ.get("SHARED", "0"))  # all-ones kernel, one identity tile, kernel = whole map (a pool)
K = H if SHARED else 3
B = int(sys.argv[4]) if len(sys.argv) > 4 else 1
OH = 1 if SHARED else (H + 2 - 3) // S + 1
rng = np.random.default_rng(0)
w = np.ones((CB * 64, 1, K, K), np.int8) if SHARED else rng.integers(-60, 60, (CB * 64, 1, 3, 3)).astype(np.int8)
ns = dict(A=A, axol=axol, cdc=cdc, fused_conv=fused_conv,
          W=[np.eye(64, dtype=np.int8).reshape(1, 1, 1, 64, 64) if SHARED else
             pack_weight(fused_conv.dw_dense(w[b * 64:(b + 1) * 64]), ICR, S) for b in range(CB)],
          M=np.full(CB * 64, 1 / 256, np.float32))
src = f'''@A.ir_module
class Net:
    @A.prim_func
    def main(x: A.Buffer(({B}, {H}, {H}, {CB}), "int8x64", scope=A.DDR)):
        xl = A.alloc_buffer(({B}, {H}, {H}, {CB}), "int8x64", scope=A.L1)
        axol.atomic.copy(x, output=xl)
        y = A.alloc_buffer(({B}, {OH}, {OH}, {CB}), "int8x64", scope=A.L1)
{chr(10).join(f"        fused_conv.slot_conv(xl, W[{b}], ({K}, {K}), ({S}, {S}), ({0 if SHARED else 1}, {0 if SHARED else 1}), [cdc.mul(M[{b * 64}:{b * 64 + 64}])], {ICR}, y, {b}, 0, 1, 0, {b}, {SHARED})" for b in range(CB))}
        o = A.alloc_buffer(({B}, {OH}, {OH}, {CB}), "int8x64", scope=A.DDR)
        axol.atomic.copy(y, output=o)
        A.output(o)
'''
wd = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
open(f"{wd}/src.py", "w").write(src)  # the TVM script parser reads the source file
exec(compile(src, f"{wd}/src.py", "exec"), ns)
try:
    axm = alto_compile(ns["Net"], AltoConfig(output_dir=wd, clean_output_dir=True, generation=HardwareGeneration.OMEGA, num_cores=1))
except Exception as e:
    print(f"H={H} CB={CB} S={S} B={B}: COMPILE FAIL {str(e).splitlines()[-1][:120]}"); sys.exit()
x = rng.integers(-128, 128, (B, H, H, CB * 64)).astype(np.int8)
ctx = Context(); m = ctx.load_model(str(axm))
inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(m, num_sub_devices=1, aipu_cores=1)
out = np.zeros((B, OH, OH, CB, 64), np.int8)
inst.run([x.reshape(B, H, H, CB, 64)], [out])
P = 0 if SHARED else 1
xp = np.pad(x.astype(np.int64), ((0, 0), (P, P), (P, P), (0, 0)))
acc = sum(xp[:, ky:ky + S * OH:S, kx:kx + S * OH:S, :] * w[:, 0, ky, kx] for ky in range(K) for kx in range(K))
import nn
ref = np.clip(np.round(nn.rf18_np(nn.rf18_np(acc.astype(np.float32)) * nn.rf18_np(np.float32(1 / 256)))), -128, 127)
import re
dev = ctx.list_devices()[0]
ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
for _ in range(5):
    inst.run([x.reshape(B, H, H, CB, 64)], [out])
cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles", ctx.device_peek_log(dev, "aicore0")))
c = cyc[len(cyc) // 2] if cyc else 0
print(f"H={H} CB={CB} S={S} B={B} ICR={ICR}: exact {np.array_equal(out.reshape(ref.shape), ref)}, {c} cycles = "
      f"{c / (B * OH * OH * CB):.1f} per output PWORD")
