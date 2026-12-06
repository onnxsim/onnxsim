"""Time a fused two-conv blob (retargeted, and the compiler's) against two single-conv launches of the compiler's blobs.
Blobs are compiled first; only the timing runs under `flock ~/cache/npu.lock` (the script re-runs itself with --time).

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=... python chain_speed.py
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
ROUNDS, CALLS = 8, 100


def build(work):
    import chain_decode as C
    import chain_retarget as R
    import chain_verify as V
    from check_field_names import compile_conv
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    jobs = []
    for n, (c, h, w) in enumerate(CASES):
        weights = V.new_weights(c, (3, 3), 0)
        template = V.compile_chain(work, "t%d" % n, c, (3, 3), 16, 16, (1, 1), weights, (None, None), (False, False))
        fused = os.path.join(work, "ours%d.blob" % n)
        open(fused, "wb").write(R.retarget(template, h, w, layouts))
        ref = V.compile_chain(work, "ref%d" % n, c, (3, 3), h, w, (1, 1), weights, (None, None), (False, False))
        singles = [compile_conv(work, "s%d_%d" % (n, i), c[i], c[i + 1], h, w, 3, 3, (1, 1, 1, 1), (1, 1), weights[i])[0]
                   for i in (0, 1)]
        jobs.append(dict(c=c, h=h, w=w, ours=fused, compiler=ref, first=singles[0], second=singles[1]))
    return jobs


def timed(path):
    core = zenpu.Core()
    for job in json.load(open(path)):
        reqs = {k: core.import_model(open(job[k], "rb").read(), "NPU").create_infer_request()
                for k in ("ours", "compiler", "first", "second")}
        x = np.random.default_rng(1).standard_normal((1, job["c"][0], job["h"], job["w"])).astype(np.float16)

        def call(name, feed):
            return reqs[name].infer({0: feed}, share_inputs=True, share_outputs=True)[0]

        walks = {"ours fused": lambda: call("ours", x), "compiler fused": lambda: call("compiler", x),
                 "two launches": lambda: call("second", call("first", x))}
        outs = {k: np.array(f(), np.float64) for k, f in walks.items()}
        ts = {k: [] for k in walks}
        for r in range(ROUNDS + 1):  # round 0 is warm-up; the order rotates between rounds
            names = list(walks)
            for k in names[r % 3:] + names[:r % 3]:
                for _ in range(CALLS):
                    t = time.perf_counter()
                    walks[k]()
                    if r:
                        ts[k].append(time.perf_counter() - t)
        ref = outs["two launches"]
        print("%s %dx%d: " % (tuple(job["c"]), job["h"], job["w"]) + " | ".join(
            "%s %.3f ms (p25 %.3f, p75 %.3f)" % ((k,) + tuple(1e3 * np.percentile(v, q) for q in (50, 25, 75)))
            for k, v in ts.items()) + " | max |fused - two launches| / max: ours %.1e, compiler %.1e" % tuple(
            np.abs(outs[k] - ref).max() / np.abs(ref).max() for k in ("ours fused", "compiler fused")), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="chain_speed_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "300", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
