"""Device check of shave_task.ElementwiseTemplate: the compiler's blob of Swish (x * sigmoid(x)) on fp16 [1, 4, 2560],
retargeted to other sizes, against numpy and against the compiler's own blob of each size.

Usage: NPU_COMPILER_SRC=... python shave_retarget_verify.py   (the NPU driver only; ../zenpu.py)
"""
import os
import sys
import tempfile

import chain_decode as C
import numpy as np
import shave_task as ST
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
work = tempfile.mkdtemp(prefix="shave_")
def swish_blob(S, N):
    p = os.path.join(work, "swish_%d_%d.onnx" % (S, N))
    if not os.path.exists(p[:-5] + ".blob"):
        g = h.make_graph([h.make_node("Sigmoid", ["x"], ["s"]), h.make_node("Mul", ["x", "s"], ["y"])], "g",
                         [h.make_tensor_value_info("x", T.FLOAT16, [1, S, N])], [h.make_tensor_value_info("y", T.FLOAT16, [1, S, N])])
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)]); m.ir_version = 9
        save(m, p); zenpu.compile_tool(p, p[:-5] + ".blob", "FP16", "FP16")
    return p[:-5] + ".blob"
t = ST.ElementwiseTemplate(swish_blob(4, 2560), layouts)
print("template S", t.S, "N", t.N, "units", t.units)
for S, N in [(4, 2560), (8, 2560), (2, 4096), (16, 4096), (16, 10240)]:
    ours = t.retarget(S, N, layouts)
    theirs = open(swish_blob(S, N), "rb").read()
    x = (np.random.default_rng(S + N).standard_normal((1, S, N)) * 4).astype(np.float16)
    a = zenpu.infer_tool(ours, x)[0]
    b = zenpu.infer_tool(theirs, x)[0]
    xf = x.astype(np.float32).reshape(-1)
    ref = xf / (1 + np.exp(-xf))
    print("%2d x %5d: ours max err %.4f, compiler's %.4f, ours == compiler's: %s" % (
        S, N, np.abs(a.astype(np.float32) - ref).max(), np.abs(b.astype(np.float32) - ref).max(), np.array_equal(a, b)), flush=True)
