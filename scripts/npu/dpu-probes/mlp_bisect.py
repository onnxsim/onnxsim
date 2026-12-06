"""Bisection of layer_program on the device: the MLP of mlp_verify.py built up stage by stage. One variant a process (a
failed launch fails every later one in the process).

Usage: NPU_COMPILER_SRC=... python mlp_bisect.py VARIANT [S F]
  1 RMSNorm -> gate/up -> output     2 RMSNorm -> gate/up on chip -> down (on the gates) -> output
  3 as 2 with Swish of the gates between      4 the whole MLP
  5 RMSNorm -> Swish -> gate/up -> output
"""
import os
import sys
import tempfile

import layer_program as LP
import linear_block as LB
import mixed_verify as MV
import mlp_verify as M
import numpy as np
import shave_task as ST

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import zenpu  # noqa: E402

K, EPS, e = M.K, M.EPS, 2
variant = int(sys.argv[1])
S, F = (int(a) for a in sys.argv[2:4]) if len(sys.argv) > 3 else (4, 2048)
layouts = M.layouts
work = os.path.expanduser("~/cache/mlp_bisect")
os.makedirs(work, exist_ok=True)
rng = np.random.default_rng(5)


def cached(name, make):
    p = os.path.join(work, name + ".blob")
    return p if os.path.exists(p) else make()


skeleton = cached("rmslin_4_160", lambda: MV.compile_graph(work, 4, 160, rng.integers(-127, 128, (K, 160)).astype(np.int8),
                                                           (rng.uniform(0.5, 1.5, 160) * 0.01).astype(np.float16)))
rms = ST.Kernel(skeleton, layouts, 0, 0)
swish, mul = M.swiglu_kernels(work)
c_gu, c_d = LB.chunk(K, 2 * F), LB.chunk(F, K)
t_gu = cached("lin_%d_%d" % (K, c_gu), lambda: M.linear_template(work, 4, K, c_gu, rng))
t_d = cached("lin_%d_%d" % (F, c_d), lambda: M.linear_template(work, 4, F, c_d, rng))
g = rng.uniform(0.5, 1.5, K).astype(np.float16)
Wgu = rng.integers(-127, 128, (K, 2 * F)).astype(np.int8)
sgu = (rng.uniform(0.5, 1.5, 2 * F) / np.sqrt(K) / 64).astype(np.float16)
Wd = rng.integers(-127, 128, (F, K)).astype(np.int8)
sd = (rng.uniform(0.5, 1.5, K) / np.sqrt(F) / 64).astype(np.float16)
q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731

p = LP.Program(skeleton, layouts)
p.buffer("x", S * K * e, "input")
p.buffer("g", K * e, "constant", g)
for name, size in (("xn", S * K * e), ("gu", 2 * S * F * e), ("t", S * F * e), ("hh", S * F * e)):
    p.buffer(name, size)
half = S // 2
p.shave([(rms, u % 2, [("x", s0 * K * e, (K, half), None), ("g", 0, (K, 1), None), ("xn", s0 * K * e, (K, half), None)], None)
         for u, s0 in enumerate(range(0, S, half))])
n = S * F // 2
cuts = [(u * n * e, (n,)) for u in range(2)]
x = (rng.standard_normal((1, S, K)) * 2).astype(np.float16)
xf = x.astype(np.float32).reshape(S, K)
xn = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS) * g.astype(np.float32)
gu = xn @ (Wgu.astype(np.float32) * sgu.astype(np.float32))
a, b = gu[:, :F], gu[:, F:]
Wdf = Wd.astype(np.float32) * sd.astype(np.float32)
if variant == 5:  # two SHAVE stages of kernels from two blobs, then a layer
    p.buffer("t2", S * K * e)
    p.shave([(swish, u, [("xn", u * S * K, (S * K // 2,), None), ("t2", u * S * K, (S * K // 2,), None)], None) for u in range(2)])
    p.linear(t_gu, q(Wgu, sgu), "t2", "output")
    io_out, ref = (S, 2 * F), (xn / (1 + np.exp(-xn))) @ (Wgu.astype(np.float32) * sgu.astype(np.float32))
elif variant == 1:
    p.linear(t_gu, q(Wgu, sgu), "xn", "output")
    io_out, ref = (S, 2 * F), gu
else:
    p.linear(t_gu, q(Wgu, sgu), "xn", lambda col: ("gu", (0 if col < F else S * F * e) + (col % F) * e, F * e))
    src, h_ = "gu", a
    if variant >= 3:
        p.shave([(swish, u, [("gu", off, dims, None), ("t", off, dims, None)], None) for u, (off, dims) in enumerate(cuts)])
        src, h_ = "t", a / (1 + np.exp(-a))
    if variant >= 4:
        p.shave([(mul, u, [("t", off, dims, None), ("gu", S * F * e + off, dims, None), ("hh", off, dims, None)], None)
                 for u, (off, dims) in enumerate(cuts)])
        src, h_ = "hh", h_ * b
    p.linear(t_d, q(Wd, sd), src, "output")
    io_out, ref = (S, K), h_ @ Wdf
blob = p.build(S, (S, K), io_out)
open(os.path.join(work, "v%d_%d_%d.blob" % (variant, S, F)), "wb").write(blob)
try:
    y = zenpu.infer_tool(blob, x, timeout=20)[0].astype(np.float32).reshape(ref.shape)
except zenpu.ZeError as err:
    sys.exit("variant %d S %d F %d: DEVICE ERROR %s" % (variant, S, F, err))
print("variant %d S %d F %d: relative error %.5f" % (variant, S, F, np.abs(y - ref).max() / np.abs(ref).max()), flush=True)
