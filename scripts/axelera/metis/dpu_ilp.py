"""Is the DPU's ~4 cycles per dependent op latency or throughput?

dpu_ilp.py NOPS U  -- stream N int8 PWORDs through a DPU program of NOPS dependent float18 muls
(x * 1.0, exact), U independent PWORDs per datapath iteration (U-way interleave). Prints device
cycles per PWORD per op. Data stays in L1; DDR copies are timed separately with NOPS=0."""
import os, re, sys, tempfile
from pathlib import Path
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.config import HardwareGeneration
from axelera.runtime import Context

NOPS, U = int(sys.argv[1]), int(sys.argv[2])
N = 12544  # PWORDs (layer1 64->256 output at 56x56)
ROWS = N // U
WORK = Path(tempfile.mkdtemp(prefix="ilp-", dir=os.path.expanduser("~/layerprof")))

dpu = [f"                    r = A.array('float18x64', {U})"]
for u in range(U):
    dpu.append(f"                    r[{u}] = A.cast(s{u}.pop(), 'float18x64')")
for k in range(NOPS):
    for u in range(U):  # op k on every lane group before op k+1: independent chains interleave
        dpu.append(f"                    r[{u}] = r[{u}] + r[{u}]")
for u in range(U):
    dpu.append(f"                    o{u}.push(A.cast(r[{u}], 'int8x64'))")
decl = "\n".join(f"                s{u} = A.decl_stream('int32x64')\n"
                 f"                o{u} = A.decl_stream('int8x64')" for u in range(U))
ifd = "\n".join(f"                    s{u}.push(a[i, {u}])" for u in range(U))
odr = "\n".join(f"                    b[i, {u}] = o{u}.pop()" for u in range(U))
SRC = f"""@A.ir_module
class Net:
    @A.prim_func
    def main(x: A.Buffer(({ROWS}, {U}), "int8x64", scope=A.DDR)):
        a = A.alloc_buffer(({ROWS}, {U}), "int8x64", scope=A.L1)
        b = A.alloc_buffer(({ROWS}, {U}), "int8x64", scope=A.L1)
        axol.atomic.copy(x, output=a)
        for i in A.grid({ROWS}):
            with A.Datapath():
{decl}
                with A.IFD(num=0):
{ifd}
                with A.DPU():
{chr(10).join(dpu)}
                with A.ODR():
{odr}
        o = A.alloc_buffer(({ROWS}, {U}), "int8x64", scope=A.DDR)
        axol.atomic.copy(b, output=o)
        A.output(o)
"""
(WORK / "m.py").write_text(SRC)
ns = dict(A=A, axol=axol)
exec(compile(SRC, str(WORK / "m.py"), "exec"), ns)
axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                         generation=HardwareGeneration.OMEGA, num_cores=1))
ctx = Context()
m = ctx.load_model(str(axm))
inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(m, num_sub_devices=1, aipu_cores=1)
x = np.random.default_rng(0).integers(-100, 100, (ROWS, U, 64)).astype(np.int8)
out = [np.zeros_like(x)]
for _ in range(3):
    inst.run([x], out)
dev = ctx.list_devices()[0]
ctx.device_set_log_level(dev, "aicore0", "wrn"); ctx.device_clear_log(dev, "aicore0")
for _ in range(8):
    inst.run([x], out)
cyc = sorted(int(v) for v in re.findall(r"ai_core_kernel_0 (\d+) cycles", ctx.device_peek_log(dev, "aicore0")))
c = cyc[len(cyc) // 2]
print(f"NOPS={NOPS} U={U}: {c} cycles, {c / N:.2f} cycles/PWORD", flush=True)
