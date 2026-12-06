import sys, time, re, statistics, threading
import numpy as np
from axelera.runtime import Context
path, NBG = sys.argv[1], int(sys.argv[2])
ctx = Context(); m = ctx.load_model(path)
x = [np.zeros(m.inputs()[0].shape, m.inputs()[0].dtype)]
insts = []
for _ in range(1 + NBG):
    conn = ctx.device_connect(None, num_sub_devices=1)
    insts.append((conn.load_model_instance(m, num_sub_devices=1, aipu_cores=1, double_buffer=True), [np.zeros(t.shape, t.dtype) for t in m.outputs()]))
for it, o in insts:
    for _ in range(5): it.run(x, o)
stop = threading.Event()
def bg(it, o):
    while not stop.is_set(): it.run(x, o)
th = [threading.Thread(target=bg, args=io) for io in insts[1:]]
[t.start() for t in th]
time.sleep(1)
dev = ctx.list_devices()[0]
for c in range(4):
    ctx.device_set_log_level(dev, f"aicore{c}", "wrn"); ctx.device_clear_log(dev, f"aicore{c}")
it, o = insts[0]
for _ in range(20): it.run(x, o)
time.sleep(0.5)
stop.set(); [t.join() for t in th]
for c in range(4):
    v = [int(a) for a in re.findall(r"kernel_function (\d+) cycles", ctx.device_peek_log(dev, f"aicore{c}"))]
    if v: print(f"bg={NBG} aicore{c}: n={len(v)} median kernel {statistics.median(v)/800:.0f} us")
