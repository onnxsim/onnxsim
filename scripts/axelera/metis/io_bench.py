"""Per-call host cost of trivial programs: io_bench.py  (N inputs of (1,231,16,1) or one (N,231,16,1))"""
import os, sys, tempfile, time, statistics, re
from pathlib import Path
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.config import HardwareGeneration
from axelera.runtime import Context

WORK = Path(tempfile.mkdtemp(prefix="io-", dir=os.path.expanduser("~/layerprof")))
ctx = Context()
conn = ctx.device_connect(None, num_sub_devices=1)
dev = ctx.list_devices()[0]

def build(tag, src):
    ns = dict(A=A, axol=axol)
    path = WORK / f"{tag}.py"; path.write_text(src)
    exec(compile(src, str(path), "exec"), ns)
    axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / tag, clean_output_dir=True,
                                             generation=HardwareGeneration.OMEGA, num_cores=1))
    return conn.load_model_instance(ctx.load_model(str(axm)), num_sub_devices=1, aipu_cores=1)

def bench(tag, inst, ins, outs):
    for _ in range(3): inst.run(ins, outs)
    for c in range(4):
        ctx.device_set_log_level(dev, f"aicore{c}", "wrn"); ctx.device_clear_log(dev, f"aicore{c}")
    ws = []
    for _ in range(20):
        t = time.perf_counter(); inst.run(ins, outs); ws.append(time.perf_counter() - t)
    cyc = sorted(int(v) for c in range(4) for v in re.findall(r"ai_core_kernel_\d+ (\d+) cycles", ctx.device_peek_log(dev, f"aicore{c}")))
    d = cyc[len(cyc) // 2] / 800 if cyc else float("nan")
    print(f"{tag:34s} wall {statistics.median(ws)*1e3:6.2f} ms  device {d/1e3:6.2f} ms", flush=True)

N = 4
hdr = "@A.ir_module\nclass Net:\n    @A.prim_func\n"
# 4 separate inputs
args = ", ".join(f'x{b}: A.Buffer((1, 231, 16, 1), "int8x64", scope=A.DDR)' for b in range(N))
body = "".join(f'        l{b} = A.alloc_buffer((1, 231, 16, 1), "int8x64", scope=A.L1)\n        axol.atomic.copy(x{b}, output=l{b})\n' for b in range(N))
def out(src_l, shape):
    return f'        o = A.alloc_buffer({shape}, "int8x64", scope=A.DDR)\n        axol.atomic.copy({src_l}, output=o)\n        A.output(o)\n'
src4 = hdr + f"    def main({args}):\n" + body + "".join(f"        axol.atomic.copy(l{b}, output=l0)\n" for b in range(1, N)) + out("l0", (1, 231, 16, 1))
src1 = hdr + f'    def main(x: A.Buffer(({N}, 231, 16, 1), "int8x64", scope=A.DDR)):\n' \
    + f'        l = A.alloc_buffer(({N}, 231, 16, 1), "int8x64", scope=A.L1)\n        axol.atomic.copy(x, output=l)\n' + out("l", (N, 231, 16, 1))
srcs = hdr + '    def main(x: A.Buffer((1, 1, 1, 1), "int8x64", scope=A.DDR)):\n' \
    + '        l = A.alloc_buffer((1, 1, 1, 1), "int8x64", scope=A.L1)\n        axol.atomic.copy(x, output=l)\n' + out("l", (1, 1, 1, 1))
o = [np.zeros((1, 1, 1, 1, 64), np.int8)]
xs = [np.zeros((1, 231, 16, 1, 64), np.int8) for _ in range(N)]
srcbig_tiny = hdr + f'    def main(x: A.Buffer(({N}, 231, 16, 1), "int8x64", scope=A.DDR)):\n' \
    + f'        l = A.alloc_buffer(({N}, 231, 16, 1), "int8x64", scope=A.L1)\n        axol.atomic.copy(x, output=l)\n' \
    + '        s = A.alloc_buffer((1, 1, 1, 1), "int8x64", scope=A.L1)\n        axol.atomic.copy(l[0:1, 0:1, 0:1, 0:1], output=s)\n' + out("s", (1, 1, 1, 1))
for tag, src, ins, oo in (("big in tiny out", srcbig_tiny, [np.zeros((N, 231, 16, 1, 64), np.int8)], o),
                          ("tiny in/out", srcs, [np.zeros((1, 1, 1, 1, 64), np.int8)], o),
                      ("4 inputs x 236 KB, 236 KB out", src4, xs, [np.zeros((1, 231, 16, 1, 64), np.int8)]),
                      ("1 input 945 KB, 945 KB out", src1, [np.zeros((N, 231, 16, 1, 64), np.int8)], [np.zeros((N, 231, 16, 1, 64), np.int8)])):
    try:
        bench(tag, build(re.sub(r"[^a-z0-9]+", "_", tag.split(",")[0]), src), ins, oo)
    except Exception as e:
        print(tag, "failed", str(e)[-300:])
