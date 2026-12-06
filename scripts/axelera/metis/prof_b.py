"""Per-block device time of stage B (batch BB): compile cumulative prefixes and diff."""
import os, sys, re, numpy as np
import r50q, r50_metis as rm
from axelera.runtime import Context

params = r50q.load_params(sys.argv[1])
_, ops_b = r50q.split(r50q.spec(params["_fuse"]))
BB = int(os.environ.get("BB", "4"))
img = np.random.default_rng(2).integers(-64, 64, (BB, 224, 224, 3)).astype(np.int8)
acts = r50q.forward(params, img, keep=True)
shapes = {k: (v.shape[1], v.shape[2], v.shape[3] // 64) for k, v in acts.items() if v.ndim == 4 and k != "x"}
ends = os.environ.get("ENDS", "l3_0o,l3_2o,l3_5o,l4_0o,l4_2o,pool").split(",")
xin = acts[r50q.STAGE_A_END]
xin = xin.reshape(xin.shape[:3] + (-1, 64))
ctx = Context(); conn = None; prev = 0
for e in ends:
    i = next(j for j, op in enumerate(ops_b) if op[1] == e) + 1
    model = rm.build_program(f"preb_{e}", ops_b[:i], params, shapes, BB)
    m = ctx.load_model(str(model))
    conn = conn or ctx.device_connect(None, num_sub_devices=1)
    inst = conn.load_model_instance(m, num_sub_devices=1, aipu_cores=1)
    if e == "pool":
        out = np.zeros((BB, 1, 1, 16, 64), np.float32); ref = acts["pool"]
    else:
        oh, ow, ob = shapes[e]; out = np.zeros((BB, oh, ow, ob, 64), np.int8); ref = acts[e]
    dev = ctx.list_devices()[0]
    for c in range(4):
        ctx.device_set_log_level(dev, f"aicore{c}", "wrn"); ctx.device_clear_log(dev, f"aicore{c}")
    for _ in range(6):
        inst.run([xin], [out])
    got = out.reshape(BB, -1)[:, :1000] if e == "pool" else out.reshape(ref.shape)
    ok = np.array_equal(got, ref)
    cyc = sorted(int(v) for c in range(4) for v in re.findall(r"ai_core_kernel_\d+ (\d+) cycles", ctx.device_peek_log(dev, f"aicore{c}")))
    us = cyc[len(cyc) // 2] / 800
    print(f"{e:6s} cum {us:7.0f} us  delta {us - prev:6.0f} us/call ({(us - prev) / BB:5.0f} us/image)  exact {ok}", flush=True)
    prev = us
    del inst
