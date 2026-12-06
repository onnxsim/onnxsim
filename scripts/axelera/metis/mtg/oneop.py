import sys, numpy as np
from tinygrad import Tensor
import exec_tg, lower, models, nn
HW = int(sys.argv[2]) if len(sys.argv) > 2 else 224
g = nn.trace(models.MODELS[sys.argv[1]](), (3, HW, HW))
cal = np.random.default_rng(0).integers(-64, 64, (2, 3, HW, HW)).astype(np.int8)
nn.calibrate(g, Tensor(cal))
img = np.random.default_rng(1).integers(-64, 64, (1, HW, HW, 3)).astype(np.int8)
tr = {k: v.numpy() for k, v in g.run(Tensor(img.transpose(0, 3, 1, 2).copy()), keep=True).items()}
ir = lower.lower(g)
low = {k: v.numpy() for k, v in exec_tg.run(ir, Tensor(img), keep=True).items()}
def stored(t):  # traced real value -> stored form, padded channels
    ti = ir.t[t]
    v = tr[t]
    if v.dtype == np.float16:
        return None
    out = np.full((v.shape[0], ti.c) + v.shape[2:], -128 if ti.off else 0, np.int32)
    out[:, ti.cmap] = v.astype(np.int32) - 128 * ti.off
    return out
worst = []
for op in ir.ops:
    if op.kind not in ("conv", "convres", "add") or op.a.get("stem"):
        continue
    acts = {}
    for s in op.srcs:
        st = stored(s) if s in tr and ir.producer(s).kind != "maxpool" else None
        acts[s] = Tensor(st.astype(np.int8)) if st is not None else Tensor(low[s])
    if op.kind == "add":
        from nn import rf18, round_clip_i8
        from tinygrad import dtypes
        y = round_clip_i8(rf18(acts[op.srcs[0]].cast(dtypes.float32) + acts[op.srcs[1]].cast(dtypes.float32))).numpy()
    else:
        y = exec_tg._conv(op, acts).numpy()
    ref = stored(op.name) if op.name in tr else None
    if ref is None or y.dtype == np.float16:
        continue
    d = np.abs(y.astype(np.int32) - ref)[:, ir.t[op.name].cmap]
    worst.append((op.name, d.max(), np.mean(d > 0)))
print(" ".join(f"{n}:{m}/{f:.2f}" for n, m, f in worst))
