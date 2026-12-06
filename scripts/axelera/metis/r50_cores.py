import sys, time, threading
import numpy as np
from axelera.runtime import Context
path, n_cores, n_inst, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ctx = Context(); m = ctx.load_model(path)
x = [np.zeros(m.inputs()[0].shape, m.inputs()[0].dtype)]
insts, outs = [], []
for _ in range(n_inst):
    conn = ctx.device_connect(None, num_sub_devices=1)
    insts.append(conn.load_model_instance(m, num_sub_devices=1, aipu_cores=n_cores, double_buffer=True))
    outs.append([np.zeros(t.shape, t.dtype) for t in m.outputs()])
for i, inst in enumerate(insts):
    for _ in range(10): inst.run(x, outs[i])
def worker(i):
    for _ in range(n): insts[i].run(x, outs[i])
th = [threading.Thread(target=worker, args=(i,)) for i in range(n_inst)]
t0 = time.perf_counter()
for t in th: t.start()
for t in th: t.join()
dt = time.perf_counter() - t0
print(f"aipu_cores={n_cores} instances={n_inst}: {n*n_inst/dt:.1f} images/s, {dt/(n*n_inst)*1e6:.1f} us per image", flush=True)
