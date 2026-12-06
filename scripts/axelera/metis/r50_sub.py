"""Usage: r50_sub.py MODEL SUBDEV_PER_CONN AIPU_CORES INSTANCES N"""
import sys, time, threading
import numpy as np
from axelera.runtime import Context
path, nsub, ncores, ninst, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ctx = Context(); m = ctx.load_model(path)
x = [np.zeros(m.inputs()[0].shape, m.inputs()[0].dtype)]
insts, outs = [], []
for _ in range(ninst):
    conn = ctx.device_connect(None, num_sub_devices=nsub)
    insts.append(conn.load_model_instance(m, num_sub_devices=nsub, aipu_cores=ncores, double_buffer=True))
    outs.append([np.zeros(t.shape, t.dtype) for t in m.outputs()])
for i, it in enumerate(insts):
    for _ in range(10): it.run(x, outs[i])
def worker(i):
    for _ in range(n): insts[i].run(x, outs[i])
th = [threading.Thread(target=worker, args=(i,)) for i in range(ninst)]
t0 = time.perf_counter(); [t.start() for t in th]; [t.join() for t in th]
dt = time.perf_counter() - t0
print(f"{path.split('/')[-2]} subdev={nsub} aipu_cores={ncores} instances={ninst}: {n*ninst/dt:.1f} images/s", flush=True)
