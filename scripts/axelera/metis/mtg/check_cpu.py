"""CPU check: build a model, calibrate it, lower it, and compare the lowered IR (the device's arithmetic) with the
traced graph in tinygrad. Saves the calibrated model for metis.py.

    python check_cpu.py resnet18 out.pkl [H]
"""
import pickle, sys, time

import numpy as np
from tinygrad import Tensor

import exec_tg, lower, models, nn

name, path = sys.argv[1], sys.argv[2]
hw = int(sys.argv[3]) if len(sys.argv) > 3 else 224
t = time.time()
g = nn.trace(models.MODELS[name](), (3, hw, hw))
rng = np.random.default_rng(0)
cal = rng.integers(-64, 64, (2, 3, hw, hw)).astype(np.int8)
nn.calibrate(g, Tensor(cal))
print(f"{name}: {len(g.nodes)} nodes, calibrated in {time.time() - t:.0f} s", flush=True)
opts = {k: int(v) for k, v in (kv.split("=") for kv in filter(None, __import__("os").environ.get("LOWER", "").split(",")))}
ir = lower.lower(g, **opts)
kinds = {}
for op in ir.ops:
    k = op.kind + ("+rows" if op.kind != "input" and op.a.get("rows") is not None else "") + ("+stem" if op.a.get("stem") else "")
    kinds[k] = kinds.get(k, 0) + 1
print("lowered:", kinds, "padneg", ir.padneg, "offset tensors", sum(t.off for t in ir.t.values()))
for n in ir.notes:
    print("  note:", n)
img = np.random.default_rng(1).integers(-64, 64, (int(__import__("os").environ.get("N", "8")), hw, hw, 3)).astype(np.int8)
t = time.time()
ref = g.run(Tensor(img.transpose(0, 3, 1, 2).copy()))
low = exec_tg.run(ir, Tensor(img))
refs, lows = (ref, low) if isinstance(ref, list) else ([ref], [low])
refs = [r.numpy() for r in refs]
refs = [r.transpose(0, 2, 3, 1) if r.ndim == 4 else r for r in refs]
lows = [l.numpy() for l in lows]
for k, (r, l) in enumerate(zip(refs, lows)):
    print(f"output {k} {l.shape}: traced vs lowered ({time.time() - t:.0f} s): max |diff| "
          f"{np.abs(r.astype(np.float64) - l).max():.3f}, range {r.min():.1f}..{r.max():.1f}, "
          f"corr {np.corrcoef(r.ravel().astype(np.float64), l.ravel().astype(np.float64))[0, 1]:.5f}")
low = lows[0] if len(lows) == 1 else lows
with open(path, "wb") as f:
    pickle.dump(dict(ir=ir, img=img, ref=low), f)
print("saved", path)
