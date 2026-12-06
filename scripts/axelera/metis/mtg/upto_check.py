"""device vs tinygrad (lowered IR) for intermediate tensors: the program cut after each named tensor.
    WORKDIR=... python upto_check.py MODEL.pkl NAME [NAME ...]"""
import os, pickle, sys

import numpy as np
from tinygrad import Tensor

import exec_tg, lower, metis

d = pickle.load(open(sys.argv[1], "rb"))
img = d["img"][:int(os.environ.get("BB", "8"))]
acts = exec_tg.run(d["ir"], Tensor(img), keep=True)
for name in sys.argv[2:]:
    ir = pickle.loads(pickle.dumps(d["ir"]))
    i = next(j for j, op in enumerate(ir.ops) if op.name == name)
    ir.ops, ir.outputs = ir.ops[:i + 1], [name]
    t = ir.t[name]
    model, _ = metis.build(ir, len(img), len(img) // 2, f"upto_{name}")
    ctx = metis.Context()
    run = metis.Runner(ctx, ctx.load_model(str(model)), ir, len(img))
    got = run(lower.pack_input(ir, img))
    ref = acts[name].numpy().transpose(0, 2, 3, 1)[..., t.cmap]  # stored values, NHWC
    bad = got.astype(np.int64) != ref
    where = np.argwhere(bad)
    print(f"{name} {got.shape}: exact {not bad.any()}, mismatch {bad.mean():.4f}, max {np.abs(got.astype(np.int64) - ref).max()}"
          + (f", first at {where[:3].tolist()} (rows {sorted(set(where[:, 1].tolist()))[:8]}, cols {sorted(set(where[:, 2].tolist()))[:8]})" if bad.any() else ""),
          flush=True)
