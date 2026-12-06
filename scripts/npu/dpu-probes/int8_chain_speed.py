"""Time a fused int8 two-conv blob (ours from int8_chain_retarget.py, and the compiler's) against two int8 single-conv
launches of the compiler's blobs and against the fused fp16 chain of the same shape (chain_retarget.py). Blobs are made
first; only the timing runs under `flock ~/cache/npu.lock` (the script re-runs itself with --time).

Usage: NPU_COMPILER_SRC=... python int8_chain_speed.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

CASES = [((16, 16, 16), 64, 64), ((16, 32, 48), 64, 32), ((32, 32, 32), 64, 64), ((64, 64, 64), 32, 32), ((32, 64, 16), 64, 32)]
NAMES = ("int8 fused", "int8 fused compiler", "int8 two launches", "fp16 fused")
ROUNDS, CALLS = 8, 100


def build(work):
    import chain_decode as C
    import chain_retarget as F
    import chain_verify as FV
    import int8_chain_retarget as R
    import int8_chain_verify as V
    import int8_common as Q
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    jobs = []
    for n, (c, h, w) in enumerate(CASES):
        qs = V.quants(c, (3, 3), n)
        job = dict(c=c, h=h, w=w)
        t = V.compile_qchain(work, "t%d" % n, c, (3, 3), 16, 16, qs)
        job["ours"] = os.path.join(work, "ours%d.blob" % n)
        open(job["ours"], "wb").write(R.retarget(t, h, w, layouts))
        job["compiler"] = V.compile_qchain(work, "ref%d" % n, c, (3, 3), h, w, qs)
        job["first"], job["second"] = (Q.compile_qconv(work, "s%d_%d" % (n, i), c[i], c[i + 1], h, w, 3, qs[i]) for i in (0, 1))
        weights = FV.new_weights(c, (3, 3), n)
        t16 = FV.compile_chain(work, "f%d" % n, c, (3, 3), 16, 16, (1, 1), weights, (None, None), (False, False))
        job["fp16"] = os.path.join(work, "fp16_%d.blob" % n)
        open(job["fp16"], "wb").write(F.retarget(t16, h, w, layouts))
        jobs.append(job)
    return jobs


def timed(path):
    core = zenpu.Core()
    for job in json.load(open(path)):
        reqs = {k: core.import_model(open(job[k], "rb").read(), "NPU").create_infer_request()
                for k in ("ours", "compiler", "first", "second", "fp16")}
        shape = (1, job["c"][0], job["h"], job["w"])
        x = np.random.default_rng(1).integers(0, 256, shape).astype(np.uint8)
        xf = np.random.default_rng(1).standard_normal(shape).astype(np.float16)

        def call(name, feed):
            return reqs[name].infer({0: feed}, share_inputs=True, share_outputs=True)[0]

        walks = dict(zip(NAMES, (lambda: call("ours", x), lambda: call("compiler", x),
                                 lambda: call("second", call("first", x)), lambda: call("fp16", xf))))
        outs = {k: np.array(f()) for k, f in walks.items()}
        ts = {k: [] for k in walks}
        for r in range(ROUNDS + 1):  # round 0 is warm-up; the order rotates between rounds
            for k in NAMES[r % 4:] + NAMES[:r % 4]:
                for _ in range(CALLS):
                    t = time.perf_counter()
                    walks[k]()
                    if r:
                        ts[k].append(time.perf_counter() - t)
        print("%s %dx%d: " % (tuple(job["c"]), job["h"], job["w"]) + " | ".join(
            "%s %.3f ms (p25 %.3f, p75 %.3f)" % ((k,) + tuple(1e3 * np.percentile(v, q) for q in (50, 25, 75)))
            for k, v in ts.items()) + " | same output: compiler %s, two launches %s" % tuple(
            np.array_equal(outs["int8 fused"], outs[k]) for k in NAMES[1:3]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="qchain_speed_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "300", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
