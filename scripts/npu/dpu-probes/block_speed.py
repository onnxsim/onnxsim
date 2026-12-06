"""Time ResNet50's fusable identity blocks (random int8 quantization, not the model's): our retargeted block blob against the
compiler's block blob, our three-conv chain, and three single-conv launches. The last two do not include the add, which the
host would have to do. Blobs are made first; only the timing runs under `flock ~/cache/npu.lock` (re-run with --time).

Usage: NPU_COMPILER_SRC=... python block_speed.py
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

CASES = [((256, 64, 64, 256), 56), ((512, 128, 128, 512), 28)]
NAMES = ("ours block", "compiler block", "ours chain, no add", "three launches, no add")
ROUNDS, CALLS = 8, 60


def build(work):
    import block_retarget as R
    import block_verify as V
    import chain_decode as C
    import int8_common as Q
    import nchain_retarget as N
    import nchain_verify as NV
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    jobs = []
    for n, (c, h) in enumerate(CASES):
        qs, out_scale = V.quantization(c, 41 + n)
        job = dict(c=c, h=h)
        template = V.compile_block(work, "t%d" % n, c, 16, 16, qs, out_scale)
        job["ours"] = os.path.join(work, "ours%d.blob" % n)
        open(job["ours"], "wb").write(R.retarget(template, h, h, layouts, qs, out_scale))
        job["compiler"] = V.compile_block(work, "r%d" % n, c, h, h, qs, out_scale)
        # the chain's template needs nonzero zero points: with 0 the compiler builds another first task
        chain = NV.compile_n(work, "n%d" % n, c, (1, 3, 1), 16, 16, NV.quants(c, (1, 3, 1), 77 + n), (1, 1, 1), (False,) * 3)
        job["chain"] = os.path.join(work, "chain%d.blob" % n)
        open(job["chain"], "wb").write(N.retarget(chain, h, h, layouts, (1, 1, 1), qs))
        job["singles"] = [Q.compile_qconv(work, "s%d_%d" % (n, i), c[i], c[i + 1], h, h, (1, 3, 1)[i], qs[i]) for i in range(3)]
        jobs.append(job)
    return jobs


def timed(path):
    core = zenpu.Core()
    for job in json.load(open(path)):
        def load(p):
            return core.import_model(open(p, "rb").read(), "NPU").create_infer_request()

        ours, reference, chain = load(job["ours"]), load(job["compiler"]), load(job["chain"])
        singles = [load(p) for p in job["singles"]]
        x = np.random.default_rng(1).integers(0, 256, (1, job["c"][0], job["h"], job["h"])).astype(np.uint8)

        def run(request, feed):
            return request.infer({0: feed}, share_inputs=True, share_outputs=True)[0]

        def three():
            y = x
            for request in singles:
                y = run(request, y)
            return y

        walks = dict(zip(NAMES, (lambda: run(ours, x), lambda: run(reference, x), lambda: run(chain, x), three)))
        outs = {k: np.array(f()) for k, f in walks.items()}
        ts = {k: [] for k in walks}
        for r in range(ROUNDS + 1):  # round 0 is warm-up; the order rotates between rounds
            for k in NAMES[r % 4:] + NAMES[:r % 4]:
                for _ in range(CALLS):
                    t = time.perf_counter()
                    walks[k]()
                    if r:
                        ts[k].append(time.perf_counter() - t)
        print("%s %dx%d: " % ("-".join(map(str, job["c"])), job["h"], job["h"]) + " | ".join(
            "%s %.3f ms" % (k, 1e3 * np.median(v)) for k, v in ts.items()) + " | block equals compiler's: %s" % np.array_equal(
            outs[NAMES[0]], outs[NAMES[1]]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="block_speed_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "300", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
