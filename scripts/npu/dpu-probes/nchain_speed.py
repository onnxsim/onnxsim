"""Time the three convs of ResNet50 bottleneck blocks (random int8 quantization, not the model's) as one retargeted blob
(nchain_retarget.py) against the compiler's fused blob and against three single-conv launches of the compiler's blobs.
Blobs are made first; only the timing runs under `flock ~/cache/npu.lock` (the script re-runs itself with --time).

Usage: NPU_COMPILER_SRC=... python nchain_speed.py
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

# (channels, height = width, strides, relus), the kernels are 1, 3, 1
CASES = [((64, 64, 64, 256), 56, (1, 1, 1), (True, True, False)), ((256, 64, 64, 256), 56, (1, 1, 1), (True, True, False)),
         ((256, 128, 128, 512), 56, (1, 2, 1), (True, True, False)), ((512, 128, 128, 512), 28, (1, 1, 1), (True, True, False))]
NAMES = ("ours fused", "compiler fused", "three launches")
ROUNDS, CALLS = 9, 60


def build(work):
    import chain_decode as C
    import int8_common as Q
    import nchain_retarget as R
    import nchain_verify as V
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    jobs = []
    for n, (c, h, strides, relus) in enumerate(CASES):
        k = (1, 3, 1)
        qs = V.quants(c, k, 31 * n + 5)
        label = "%s %dx%d s%s" % ("-".join(map(str, c)), h, h, "".join(map(str, strides)))
        try:
            template = V.compile_n(work, "t%d" % n, c, k, 16, 16, qs, (1, 1, 1), relus)
            blob = R.retarget(template, h, h, layouts, strides, None, relus)
        except (ValueError, subprocess.CalledProcessError) as e:
            print("%s refused: %s" % (label, str(e)[:200]), flush=True)
            continue
        job = dict(label=label, c=c, h=h, ours=os.path.join(work, "ours%d.blob" % n),
                   compiler=V.compile_n(work, "r%d" % n, c, k, h, h, qs, strides, relus), singles=[])
        open(job["ours"], "wb").write(blob)
        size = h
        for i in range(3):
            job["singles"].append(Q.compile_qconv(work, "s%d_%d" % (n, i), c[i], c[i + 1], size, size, k[i], qs[i], strides[i],
                                                  relus[i]))
            size //= strides[i]
        x = np.random.default_rng(1).integers(0, 256, (1, c[0], h, h)).astype(np.uint8)
        got = Q.infer(work, blob, x)
        if got is None:
            sys.exit("DEVICE ERROR")
        steps, frac = Q.errors(got, V.numpy_chain(x[0], qs, strides, relus))
        job["check"] = "max %d step(s), %.5f equal to numpy" % (steps, frac)
        jobs.append(job)
    return jobs


def timed(path):
    core = zenpu.Core()
    for job in json.load(open(path)):
        def load(p):
            return core.import_model(open(p, "rb").read(), "NPU").create_infer_request()

        fused, reference, singles = load(job["ours"]), load(job["compiler"]), [load(p) for p in job["singles"]]
        x = np.random.default_rng(1).integers(0, 256, (1, job["c"][0], job["h"], job["h"])).astype(np.uint8)

        def run(request, feed):
            return request.infer({0: feed}, share_inputs=True, share_outputs=True)[0]

        def three():
            y = x
            for request in singles:
                y = run(request, y)
            return y

        walks = dict(zip(NAMES, (lambda: run(fused, x), lambda: run(reference, x), three)))
        outs = {k: np.array(f()) for k, f in walks.items()}
        ts = {k: [] for k in walks}
        for r in range(ROUNDS + 1):  # round 0 is warm-up; the order rotates between rounds
            for k in NAMES[r % 3:] + NAMES[:r % 3]:
                for _ in range(CALLS):
                    t = time.perf_counter()
                    walks[k]()
                    if r:
                        ts[k].append(time.perf_counter() - t)
        print("%s: " % job["label"] + " | ".join(
            "%s %.3f ms (p25 %.3f, p75 %.3f)" % ((k,) + tuple(1e3 * np.percentile(v, q) for q in (50, 25, 75)))
            for k, v in ts.items()) + " | same output: compiler %s, three launches %s | %s" % (
            np.array_equal(outs[NAMES[0]], outs[NAMES[1]]), np.array_equal(outs[NAMES[0]], outs[NAMES[2]]), job["check"]),
            flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="nchain_speed_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        sys.stdout.flush()
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "300", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
