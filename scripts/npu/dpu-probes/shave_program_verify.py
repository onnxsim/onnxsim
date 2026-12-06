"""Device check of shave_task.TokenKernel.program(): RMSNorm (x / sqrt(mean(x^2) + eps) * g) on fp16 [1, S, 2560] as our
own program of SHAVE invocations, in tiles of our choosing, against numpy and the compiler's blob of the same graph.

Usage: NPU_COMPILER_SRC=... python shave_program_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile
import time

import chain_decode as C
import numpy as np
import shave_task as ST
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx import save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
work = tempfile.mkdtemp(prefix="shave_program_")
H = 2560
def rms_blob(S, g, name=None):
    p = os.path.join(work, (name or "rmsg_%d" % S) + ".onnx")
    vi = lambda n, s: h.make_tensor_value_info(n, T.FLOAT16, s)
    nodes = [h.make_node("Mul", ["x", "x"], ["sq"]), h.make_node("ReduceMean", ["sq"], ["m"], axes=[-1]),
             h.make_node("Add", ["m", "eps"], ["me"]), h.make_node("Sqrt", ["me"], ["r"]), h.make_node("Div", ["x", "r"], ["n"]),
             h.make_node("Mul", ["n", "g"], ["y"])]
    gr = h.make_graph(nodes, "g", [vi("x", [1, S, H])], [vi("y", [1, S, H])],
                      [nh.from_array(np.asarray([1e-6], np.float16), "eps"), nh.from_array(g.astype(np.float16), "g")])
    m = h.make_model(gr, opset_imports=[h.make_opsetid("", 17)]); m.ir_version = 9
    save(m, p); return zenpu.compile_tool(p, p[:-5] + ".blob", "FP16", "FP16")
rng = np.random.default_rng(0)
g = (rng.uniform(0.5, 1.5, H)).astype(np.float16)
# the template: RMSNorm with a gain the compiler keeps as one SHAVE kernel (a constant gain; a random one it splits
# between SHAVE and the DPU)
k = ST.TokenKernel(rms_blob(4, np.full(H, 1.5, np.float16), "rms_template"), layouts)
print("template roles", k.roles, "tokens", k.template_tokens())
def bench(blob, x):
    gr = zenpu.default_device().graph(blob)
    np.copyto(gr.inputs[next(iter(gr.inputs))], x.reshape(gr.inputs[next(iter(gr.inputs))].shape))
    gr.run(); ts = []
    for _ in range(50):
        t = time.perf_counter(); gr.run(); ts.append(time.perf_counter() - t)
    return np.median(ts) * 1e3
for S, tile in [(4, 2), (4, 1), (16, 1), (16, 2), (16, 4), (32, 2)]:
    blob = k.program(S, tile, constants=[g])
    x = (rng.standard_normal((1, S, H)) * 2).astype(np.float16)
    xf = x.astype(np.float32)
    ref = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + 1e-6) * g.astype(np.float32)
    try:
        a = zenpu.infer_tool(blob, x, timeout=20)[0].astype(np.float32)
    except zenpu.ZeError as e:
        print(S, tile, "DEVICE ERROR", e); break
    b = zenpu.infer_tool(open(rms_blob(S, g), "rb").read(), x)[0].astype(np.float32)
    print("S %2d tile %d (%d invocations): ours max err %.4f, compiler's %.4f, equal %s | %.3f ms vs %.3f ms" % (
        S, tile, S // tile, np.abs(a - ref.reshape(-1)).max(), np.abs(b - ref.reshape(-1)).max(), np.array_equal(a, b),
        bench(blob, x), bench(open(rms_blob(S, g), "rb").read(), x)), flush=True)
