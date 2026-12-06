#!/usr/bin/env python3
"""Micro-benchmark of fixed costs on Metis: which statement dominates a small GEMM call.
MODE: empty (copy x -> L1 -> cast out), wcopy (+ weight copy to L1), wimc (+ load_imc), mm (+ matmul + mul + cast)
Usage: python micro.py MODE M K N"""
import os, statistics, sys, tempfile, time
from pathlib import Path
MODE, M, K, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
KB, NB = K // 64, N // 64
WORK = Path(tempfile.mkdtemp(prefix="micro-", dir=os.path.expanduser("~/layerprof")))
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

b = [f'        s = A.alloc_buffer(({M}, {KB}), "int8x64", scope=A.L1)',
     "        axol.atomic.copy(x, output=s)"]
if MODE in ("wcopy", "wimc", "mm"):
    b += [f'        w_l1 = A.alloc_buffer(({K}, {NB}), "int8x64", scope=A.L1)', "        axol.atomic.copy(w, output=w_l1)"]
if MODE in ("wimc", "mm"):
    b += ["        w_imc = axol.atomic.load_imc(w_l1)"]
b += [f'        o = A.alloc_buffer(({M}, {NB}), "int8x64", scope=A.DDR)']
REP = int(os.environ.get("REP", "1"))
if MODE == "mm":
    for r in range(REP - 1):
        b += [f"        acc_{r} = axol.atomic.matmul(matrix_ifd=s, matrix_imc=w_imc)",
              f"        sc_{r} = axol.atomic.mul(acc_{r}, 0.000244140625)",
              "        axol.atomic.dpu_cast(sc_%d, o)" % r]
    b += ["        acc = axol.atomic.matmul(matrix_ifd=s, matrix_imc=w_imc)",
          "        sc = axol.atomic.mul(acc, 0.000244140625)",
          "        axol.atomic.dpu_cast(sc, o)"]
else:
    b += [f"        axol.atomic.copy(s[0:{M}, 0:{NB}], output=o)" if NB <= KB else "        axol.atomic.copy(s, output=o)"]
b += ["        A.output(o)"]
SRC = ("@A.ir_module\nclass Micro:\n    @A.prim_func\n"
       f"    def main(x: A.Buffer(({M}, {KB}), \"int8x64\", scope=A.DDR), w: A.Buffer(({K}, {NB}), \"int8x64\", scope=A.DDR)):\n"
       + "\n".join(b) + "\n")
(WORK / "module_src.py").write_text(SRC)
ns = {"A": A, "axol": axol}
exec(compile(SRC, str(WORK / "module_src.py"), "exec"), ns)
axm = alto_compile(ns["Micro"], AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                         generation=HardwareGeneration.OMEGA, num_cores=1))
ctx = Context()
m = ctx.load_model(str(axm))
conn = ctx.device_connect(None, num_sub_devices=1)
NI = int(os.environ.get("INST", "1"))
insts = [conn.load_model_instance(m, num_sub_devices=1, aipu_cores=1, host_profiling=(i == 0)) for i in range(NI)]
inst = insts[0]
rng = np.random.default_rng(0)
ins = [rng.integers(-128, 128, (M, KB, 64), dtype=np.int8), rng.integers(-128, 128, (K, NB, 64), dtype=np.int8)]
outs = [np.zeros((M, NB, 64), dtype=np.int8)]
for _ in range(10):
    inst.run(ins, outs)
off = TRACE.stat().st_size if TRACE.exists() else 0
walls = []
for _ in range(50):
    t0 = time.perf_counter(); inst.run(ins, outs); walls.append((time.perf_counter() - t0) * 1e6)
krn = []
for raw in TRACE.read_bytes()[off:].splitlines():
    f = dict(p.split(":", 1) for p in raw.decode().split()[1:] if ":" in p)
    if "krn" in f:
        krn.append(int(f["krn"], 16) / 1000)
if NI > 1:
    import threading
    def worker(it, n, oo):
        for _ in range(n):
            it.run(ins, oo)
    oos = [[np.zeros_like(outs[0])] for _ in range(NI)]
    for it, oo in zip(insts, oos):
        it.run(ins, oo)
    R = 50
    t0 = time.perf_counter()
    th = [threading.Thread(target=worker, args=(it, R, oo)) for it, oo in zip(insts, oos)]
    [t.start() for t in th]; [t.join() for t in th]
    dt = (time.perf_counter() - t0) / (R * NI)
    print(f"multi INST={NI}: {dt*1e6:.1f} us per call aggregate, {2*M*K*N/dt/1e12:.3f} TOPS aggregate (wall)", flush=True)
print(f"micro {MODE} REP={REP} M={M} K={K} N={N}: kernel {statistics.median(krn):.1f} us, wall {statistics.median(walls):.1f} us", flush=True)
