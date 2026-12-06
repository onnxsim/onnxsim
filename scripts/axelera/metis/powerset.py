# usage: python powerset.py <watts|0>  -- session-only (persist=0) power limit change
import sys, time, axelera.runtime as r
ctx = r.Context(); d = ctx.list_devices()[0]
ok = ctx.configure_device(d, power_limit=float(sys.argv[1]), persist=0)
while not ok:
    time.sleep(0.05); ok = ctx.device_ready(d)
c = ctx.read_device_configuration(d)
print("power_limit now", c.get("power_limit"), "| saved", ctx.read_saved_config(d))
