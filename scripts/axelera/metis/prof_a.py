"""Per-block device time of stage A: compile cumulative prefixes and diff."""
import os, sys, re, numpy as np
import r50q, r50_metis as rm
from axelera.runtime import Context

params = r50q.load_params(sys.argv[1])
ops_a, _ = r50q.split(r50q.spec(params["_fuse"]))
img = np.random.default_rng(2).integers(-64, 64, (1, 224, 224, 3)).astype(np.int8)
acts = r50q.forward(params, img, keep=True)
shapes = {k: (v.shape[1], v.shape[2], v.shape[3] // 64) for k, v in acts.items() if v.ndim == 4 and k != "x"}
shapes["x"] = (r50q.SW_ROWS, r50q.SW_COLS, 1)
ends = os.environ.get("ENDS", "stem,mp,l1_0o,l1_1o,l1_2o,l2_0o,l2_1o,l2_2o,l2_3o").split(",")
xp = rm.stem_input_sw(img, params["_fuse"])
ctx = Context(); dev = None
prev = 0
for e in ends:
    i = next(j for j, op in enumerate(ops_a) if op[1] == e) + 1
    model = rm.build_program(f"pre_{e}", ops_a[:i], params, shapes, 1)
    m = ctx.load_model(str(model))
    conn = conn if prev else ctx.device_connect(None, num_sub_devices=1)
    inst = conn.load_model_instance(m, num_sub_devices=1, aipu_cores=1)
    oh, ow, ob = shapes[e]
    out = np.zeros((1, oh, ow, ob, 64), np.int8)
    dev = ctx.list_devices()[0]
    for c in range(4):
        ctx.device_set_log_level(dev, f"aicore{c}", "wrn"); ctx.device_clear_log(dev, f"aicore{c}")
    for _ in range(6):
        inst.run([xp], [out])
    got = out.reshape(acts[e].shape)
    ok = np.array_equal(got, acts[e])
    if not ok:
        d = got.astype(int) - acts[e].astype(int)
        print(f"  mismatch frac {np.mean(d != 0):.4f} max {np.abs(d).max()} hist {np.unique(d, return_counts=True)}")
        bad = np.argwhere(d != 0)[:5]; print("  first", bad.tolist())
        np.save(f"dbg_{e}.npy", got)
    cyc = sorted(int(v) for c in range(4) for v in re.findall(r"ai_core_kernel_\d+ (\d+) cycles", ctx.device_peek_log(dev, f"aicore{c}")))
    us = cyc[len(cyc) // 2] / 800
    print(f"{e:6s} cum {us:7.0f} us  delta {us - prev:6.0f} us  exact {ok}", flush=True)
    prev = us
    del inst
