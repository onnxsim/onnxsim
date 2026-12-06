"""Weight-load path for stage-B-like convs: wload_bench.py MODE   (MODE: l2 | ddr | stage)
3 x (1x1 2048->512 at 7x7, batch 4) chained through a 512->2048 1x1, weights 1 MB each."""
import os, sys, re, tempfile, subprocess, statistics
from pathlib import Path
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.axol import atomic
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.axten.ops.vision import convolution_dpu_chain as cdc
from axelera.compiler.alto.compiler.op_registry import BufferInfo
from axelera.compiler.alto.axol.utils import calculate_convolution_output_shape
from axelera.config import HardwareGeneration
from axelera.runtime import Context

MODE = sys.argv[1]
B, H, NL = int(os.environ.get("B", "4")), 7, int(os.environ.get("NL", "3"))
WIDE, MID = int(os.environ.get("WIDE", "2048")), int(os.environ.get("MID", "512"))
WORK = Path(tempfile.mkdtemp(prefix="wl-", dir=os.path.expanduser("~/layerprof")))

def alto_opts():
    """extra AltoConfig fields from env ALTO="k=v,k=v" (ints/bools/floats)"""
    out = {}
    for kv in filter(None, os.environ.get("ALTO", "").split(",")):
        k, v = kv.split("=")
        out[k] = {"true": True, "false": False}.get(v.lower(), None)
        if out[k] is None:
            out[k] = float(v) if "." in v else int(v)
    return out

rng = np.random.default_rng(0)
def pk(w):  # (Co, Ci) -> (OB, 1, 1, Ci, 64)
    co, ci = w.shape
    return w.reshape(co // 64, 64, ci, 1, 1).transpose(0, 3, 4, 2, 1).copy()
Ws = {}
for i in range(NL):
    Ws[f"WD{i}"] = pk(rng.integers(-3, 4, (MID, WIDE)).astype(np.int8))
    Ws[f"WU{i}"] = pk(rng.integers(-3, 4, (WIDE, MID)).astype(np.int8))

def conv(data, wpk, chain, stage):
    if os.environ.get("NT") == "1":  # (OB, ..., 64) -> (rows*64, OB, 64): same IMC content (numbers irrelevant here)
        wpk = np.ascontiguousarray(wpk.reshape(wpk.shape[0], -1, 64).transpose(1, 0, 2))
        wpk = wpk.reshape(wpk.shape[0], wpk.shape[1], 1, 1, 64)
    weight = A.alloc_constant(wpk, dtype="int8x64")
    obt = wpk.shape[1] if os.environ.get("NT") == "1" else wpk.shape[0]
    rows = (wpk.shape[0] // 64) if os.environ.get("NT") == "1" else int(np.prod(wpk.shape[1:-1])) // 64
    cout = obt * 64
    spec, cparams, _ = cdc.compile_chain(chain, cout)
    out = BufferInfo(shape=(B, H, H, obt), dtype="int8x64", scope=data.scope())
    cp = A.alloc_constant(cparams, dtype="float32x64", scope=A.L2)
    if os.environ.get("NT") == "1":  # untransposed layout: (rows*64, OB) pwords, weight packed accordingly
        rw = A.alloc_buffer((rows * 64, obt), "int8x64", data=weight.data)
    else:
        rw = A.alloc_buffer((obt, rows * 64), "int8x64", data=weight.data)
    if stage:  # stage the weights through L1 with an explicit DMA first
        rl = A.alloc_buffer((obt, rows * 64), "int8x64", scope=A.L1)
        axol.atomic.copy(rw, output=rl)
        rw = rl
    imc = A.alloc_imc((rows, obt))
    atomic.load_imc(rw, imc, input_is_transposed=os.environ.get("NT") != "1")
    return cdc.atomic_convolution_dpu_chain(
        data, imc, dimensionality=2, batch_size=B, input_channels=int(data.shape[-1]) * 64, output_channels=cout,
        spatial_dims=(H, H), kernel_window=(1, 1), stride=(1, 1), dilation=(1, 1), padding=(0, 0), icr_factor=1,
        swicr=False, output=out, chain=spec, chain_params=cp, lut_params=None)

lines = ["@A.ir_module", "class Net:", "    @A.prim_func",
         f'    def main(x: A.Buffer(({B}, {H}, {H}, {WIDE // 64}), "int8x64", scope=A.DDR)):',
         f'        v0 = A.alloc_buffer(({B}, {H}, {H}, {WIDE // 64}), "int8x64", scope=A.L1)',
         "        axol.atomic.copy(x, output=v0)"]
st = MODE == "stage"
for i in range(NL):
    lines.append(f"        d{i} = conv(v{i}, WD{i}, [cdc.mul(0.01)], {st})")
    lines.append(f"        v{i + 1} = conv(d{i}, WU{i}, [cdc.mul(0.01)], {st})")
lines += [f'        o = A.alloc_buffer(({B}, {H}, {H}, {WIDE // 64}), "int8x64", scope=A.DDR)', f"        axol.atomic.copy(v{NL}, output=o)", "        A.output(o)"]
src = "\n".join(lines) + "\n"
(WORK / "m.py").write_text(src)
ns = dict(A=A, axol=axol, cdc=cdc, conv=conv, **Ws)
exec(compile(src, str(WORK / "m.py"), "exec"), ns)
axm = alto_compile(ns["Net"], AltoConfig(output_dir=WORK / "b", clean_output_dir=True,
                                         generation=HardwareGeneration.OMEGA, num_cores=1, **alto_opts()))
if MODE in ("ddr", "stage"):
    p = WORK / "ddr.axm"
    subprocess.run([sys.executable, str(Path(__file__).with_name("axm_pool.py")), str(axm), str(p), "l2_constant", "ddr"],
                   check=True, stdout=subprocess.DEVNULL)
    axm = p
ctx = Context(); dev = ctx.list_devices()[0]
inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(ctx.load_model(str(axm)), num_sub_devices=1, aipu_cores=1)
x = np.ones((B, H, H, WIDE // 64, 64), np.int8); o = np.zeros_like(x)
for c in range(4):
    ctx.device_set_log_level(dev, f"aicore{c}", "wrn"); ctx.device_clear_log(dev, f"aicore{c}")
for _ in range(8): inst.run([x], [o])
cyc = sorted(int(v) for c in range(4) for v in re.findall(r"ai_core_kernel_\d+ (\d+) cycles", ctx.device_peek_log(dev, f"aicore{c}")))
us = cyc[len(cyc) // 2] / 800
mb = 2 * NL * 1.0
print(f"{MODE} WIDE={WIDE} MID={MID} NL={NL}: {us:.0f} us for {2*NL} convs ({mb:.0f} MB weights) -> {mb * 2**20 / (us * 800):.1f} B/cycle", flush=True)
