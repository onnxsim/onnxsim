#!/usr/bin/env python3
"""Is a DDR *input* buffer slower to read than an on-card DDR buffer?
SRC=input : copy x (host input, M x KB) -> L1, emit 64 rows.
SRC=internal : fill an internal DDR buffer from a small input repeated (on-card), copy it -> L1, emit 64 rows.
SRC=none : only emit 64 rows of a small input (baseline).
Usage: SRC=input python ddr.py M"""
import os, statistics, sys, tempfile, time
from pathlib import Path
M = int(sys.argv[1]); KB = 8; R = 64
SRC = os.environ.get("SRC", "input")
WORK = Path(tempfile.mkdtemp(prefix="ddr-", dir=os.path.expanduser("~/layerprof")))
TRACE = WORK / "host_trace.log"
os.environ["AXE_LZ_PERF_LOG_PATH"] = str(TRACE)
os.environ["AXE_PROFILING_CONFIG"] = "HOST_TEMPLATE"
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.config import HardwareGeneration
from axelera.runtime import Context

XM = M if SRC == "input" else R
b = [f'        s = A.alloc_buffer(({M if SRC != "none" else R}, {KB}), "int8x64", scope=A.L1)']
if SRC == "input":
    b += ["        axol.atomic.copy(x, output=s)"]
elif SRC == "internal":
    b += [f'        t = A.alloc_buffer(({M}, {KB}), "int8x64", scope=A.DDR)']
    b += [f"        axol.atomic.copy(x, output=t[{i*R}:{(i+1)*R}, 0:{KB}])" for i in range(M // R)]
    b += ["        axol.atomic.copy(t, output=s)"]
else:
    b += ["        axol.atomic.copy(x, output=s)"]
b += [f'        o = A.alloc_buffer(({R}, {KB}), "int8x64", scope=A.DDR)',
      f"        axol.atomic.copy(s[{M - R if SRC != 'none' else 0}:{M if SRC != 'none' else R}, 0:{KB}], output=o)",
      "        A.output(o)"]
SRCT = ("@A.ir_module\nclass D:\n    @A.prim_func\n"
        f"    def main(x: A.Buffer(({XM}, {KB}), \"int8x64\", scope=A.DDR)):\n" + "\n".join(b) + "\n")
(WORK / "module_src.py").write_text(SRCT)
ns = {"A": A, "axol": axol}
exec(compile(SRCT, str(WORK / "module_src.py"), "exec"), ns)
axm = alto_compile(ns["D"], AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                     generation=HardwareGeneration.OMEGA, num_cores=1))
ctx = Context()
m = ctx.load_model(str(axm))
conn = ctx.device_connect(None, num_sub_devices=1)
inst = conn.load_model_instance(m, num_sub_devices=1, aipu_cores=1, host_profiling=True)
x = np.random.default_rng(0).integers(-128, 128, (XM, KB, 64), dtype=np.int8)
outs = [np.zeros((R, KB, 64), dtype=np.int8)]
for _ in range(5):
    inst.run([x], outs)
off = TRACE.stat().st_size if TRACE.exists() else 0
for _ in range(30):
    inst.run([x], outs)
rows = []
for raw in TRACE.read_bytes()[off:].splitlines():
    f = dict(p.split(":", 1) for p in raw.decode().split()[1:] if ":" in p)
    if "krn" in f:
        rows.append({k: int(f[k], 16) / 1000 for k in ("inp", "krn", "out")})
med = {k: statistics.median(r[k] for r in rows) for k in ("inp", "krn", "out")}
ok = np.array_equal(outs[0], x[-R:]) if SRC != "none" else np.array_equal(outs[0], x[:R])
print(f"ddr SRC={SRC} M={M} ({M*KB*64/2**20:.2f} MiB): inp {med['inp']:.1f} us, krn {med['krn']:.1f} us, out {med['out']:.1f} us, correct={ok}", flush=True)
