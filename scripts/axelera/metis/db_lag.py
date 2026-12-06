"""Does double_buffer return call i's output on call i+k? db_lag.py AXM"""
import sys
import numpy as np
from axelera.runtime import Context
ctx = Context(); m = ctx.load_model(sys.argv[1])
rng = np.random.default_rng(0)
xs = [rng.integers(-60, 60, (4, 231, 16, 1, 64)).astype(np.int8) for _ in range(5)]
c0 = ctx.device_connect(None, num_sub_devices=1)
i0 = c0.load_model_instance(m, num_sub_devices=1, aipu_cores=1)
refs = []
for x in xs:
    o = np.zeros((4, 1, 1, 16, 64), np.float32); i0.run([x], [o]); refs.append(o.copy())
c1 = ctx.device_connect(None, num_sub_devices=1)
i1 = c1.load_model_instance(m, num_sub_devices=1, aipu_cores=1, double_buffer=1)
for k, x in enumerate(xs):
    o = np.zeros((4, 1, 1, 16, 64), np.float32); i1.run([x], [o])
    match = [j for j, r in enumerate(refs) if np.array_equal(o, r)]
    print(f"call {k}: output matches ref of call {match}, all-zero {not o.any()}", flush=True)
