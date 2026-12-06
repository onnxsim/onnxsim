"""Measure how long one NPU launch takes depending on what the host did just before it, with and without NPU_TURBO and with
the calling thread pinned to single CPUs. For each condition: median and 90th percentile wall time of a launch, the time the
driver counts the NPU busy per launch, and the NPU clock read after each launch. The clock and busy time come from the
intel_vpu driver's sysfs files (readable without root). One int8 1x1 conv (256 to 64 channels, 56x56).

Usage: NPU_COMPILER_SRC=... flock ~/cache/npu.lock python launch_slowdown.py
"""
import os
import tempfile
import time

import int8_common as Q
import numpy as np
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

SYSFS = "/sys/class/accel/accel0/device/"


def read(name):
    try:
        return int(open(SYSFS + name).read())
    except (OSError, ValueError):
        return -1


def spin(ms):
    until = time.perf_counter() + ms / 1e3
    while time.perf_counter() < until:
        pass


def main():
    work = tempfile.mkdtemp(prefix="slow_")
    path = Q.compile_qconv(work, "c", 256, 64, 56, 56, 1, Q.quant_params(np.random.default_rng(1), 256, 64, 1))
    blob = open(path, "rb").read()
    core = zenpu.Core()
    x = np.random.default_rng(1).integers(0, 256, (1, 256, 56, 56)).astype(np.uint8)
    memory = np.zeros(8_000_000, np.float32)

    def measure(request, before, n):
        request.infer({0: x})
        times, clocks, busy = [], [], read("npu_busy_time_us")
        for _ in range(n):
            before()
            start = time.perf_counter()
            request.infer({0: x}, share_inputs=True, share_outputs=True)
            times.append(time.perf_counter() - start)
            clocks.append(read("npu_current_frequency_mhz"))
        busy = (read("npu_busy_time_us") - busy) / n
        return 1e3 * np.median(times), 1e3 * np.percentile(times, 90), busy / 1e3, int(np.median(clocks))

    conditions = [("back to back", lambda: None), ("2 ms busy", lambda: spin(2)), ("10 ms busy", lambda: spin(10)),
                  ("2 ms asleep", lambda: time.sleep(0.002)), ("10 ms asleep", lambda: time.sleep(0.01)),
                  ("32 MB read and written", lambda: memory.__iadd__(1.0))]
    requests = {"default": core.import_model(blob, "NPU").create_infer_request(),
                "NPU_TURBO": core.import_model(blob, "NPU", {"NPU_TURBO": "YES"}).create_infer_request()}
    for round_ in (1, 2):  # alternate the two, so that drift does not fall on one of them
        for label, request in requests.items():
            for name, before in conditions:
                print("round %d %-9s %-24s median %.3f ms, p90 %.3f ms, NPU busy %.3f ms, clock %d MHz" % (
                    (round_, label, name) + measure(request, before, 150)), flush=True)
    cpus = os.sched_getaffinity(0)
    for cpu in sorted(cpus):
        os.sched_setaffinity(0, {cpu})
        top = read_max(cpu)
        for label, request in requests.items():
            values = [measure(request, conditions[i][1], 80)[0] for i in (0, 2, 4)]
            print("calling thread on cpu %d (max %d MHz) %-9s back to back %.3f, 10 ms busy %.3f, 10 ms asleep %.3f ms" % (
                (cpu, top, label) + tuple(values)), flush=True)
    os.sched_setaffinity(0, cpus)


def read_max(cpu):
    try:
        return int(open("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq" % cpu).read()) // 1000
    except (OSError, ValueError):
        return -1


if __name__ == "__main__":
    main()
