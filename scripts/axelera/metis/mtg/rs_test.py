"""one SDK bilinear_resize, DDR in -> DDR out: does the executor load? args: H W OH OW CB [scope]"""
import os, sys, tempfile, numpy as np
sys.path.insert(0, os.path.expanduser("~/layerprof"))
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.compiler.axten.ops.vision.bilinear_resize import bilinear_resize
from axelera.config import HardwareGeneration
from axelera.runtime import Context
H, W, OH, OW, CB = (int(v) for v in sys.argv[1:6])
SC = sys.argv[6] if len(sys.argv) > 6 else "DDR"
src = f'''@A.ir_module
class Net:
    @A.prim_func
    def main(x: A.Buffer((1, {H}, {W}, {CB}), "int8x64", scope=A.DDR)):
        xi = A.alloc_buffer((1, {H}, {W}, {CB}), "int8x64", scope=A.{SC})
        axol.atomic.copy(x, output=xi)
        y = {"fused_conv.bilinear_resize_tiled" if os.environ.get("TILED") else "bilinear_resize"}(xi, ({H}, {W}), ({OH}, {OW}), align_corners=False{"" if os.environ.get("TILED") else ', output_dtype="int8x64"'})
        o = A.alloc_buffer((1, {OH}, {OW}, {CB}), "int8x64", scope=A.DDR)
        axol.atomic.copy(y, output=o)
        A.output(o)
'''
wd = tempfile.mkdtemp(dir=os.path.expanduser("~/layerprof/mtg"))
open(f"{wd}/src.py", "w").write(src)
import fused_conv
ns = dict(A=A, axol=axol, bilinear_resize=bilinear_resize, fused_conv=fused_conv)
exec(compile(src, f"{wd}/src.py", "exec"), ns)
axm = alto_compile(ns["Net"], AltoConfig(output_dir=wd, clean_output_dir=True, generation=HardwareGeneration.OMEGA, num_cores=1))
ctx = Context(); m = ctx.load_model(str(axm))
for db in (0, 1):
    try:
        kw = dict(double_buffer=1) if db else {}
        inst = ctx.device_connect(None, num_sub_devices=1).load_model_instance(m, num_sub_devices=1, aipu_cores=1, **kw)
        x = np.random.default_rng(0).integers(-128, 128, (1, H, W, CB, 64)).astype(np.int8)
        out = np.zeros((1, OH, OW, CB, 64), np.int8)
        inst.run([x], [out])
        sys.path.insert(0, os.path.dirname(__file__))
        import nn
        from tinygrad import Tensor
        ref = nn.resize_int(Tensor(x.reshape(1, H, W, CB * 64).transpose(0, 3, 1, 2).copy()), (OH, OW), False).numpy()
        got = out.reshape(1, OH, OW, CB * 64).transpose(0, 3, 1, 2)
        print(f"{H}x{W}->{OH}x{OW} CB={CB} {SC} db={db}: loads; exact vs nn.resize_int {np.array_equal(got, ref)} "
              f"(mismatch {np.mean(got != ref):.4f}, max {np.abs(got.astype(int) - ref).max()})")
    except Exception as e:
        print(f"{H}x{W}->{OH}x{OW} CB={CB} {SC} db={db}: {str(e)[:120]}")
