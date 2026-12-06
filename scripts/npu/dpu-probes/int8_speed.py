"""Time an int8 conv retargeted by int8_retarget.py against the compiler's int8 blob for the same conv and against the
fp16 conv of the same shape retargeted by retarget_conv.py. Blobs are made first; only the timing runs under
`flock ~/cache/npu.lock` (the script re-runs itself with --time). Times are of one in-process OpenVINO launch.

Usage: NPU_COMPILER_SRC=... python int8_speed.py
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

CASES = [(16, 32, 3, 64, 64), (64, 64, 3, 64, 32), (64, 128, 3, 32, 32), (128, 128, 1, 32, 32), (32, 64, 3, 64, 64), (64, 64, 1, 64, 64), (128, 64, 3, 32, 16)]
ROUNDS, CALLS = 9, 100


def build(work):
    import decode_dpu as D
    import int8_common as Q
    import int8_retarget as R
    import retarget_conv as T
    from check_field_names import compile_conv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    jobs = []
    for n, (cin, cout, k, h, w) in enumerate(CASES):
        q = Q.quant_params(np.random.default_rng(n), cin, cout, k)
        job = dict(cin=cin, cout=cout, k=k, h=h, w=w)
        try:
            t8 = Q.compile_qconv(work, "t8_%d" % n, cin, cout, 16, 16, k, q)
            job["int8"] = os.path.join(work, "int8_%d.blob" % n)
            open(job["int8"], "wb").write(R.retarget(t8, h, w, layouts))
            job["int8 compiler"] = Q.compile_qconv(work, "r8_%d" % n, cin, cout, h, w, k, q)
            t16 = compile_conv(work, "t16_%d" % n, cin, cout, 16, 16, k, k, (k // 2,) * 4, (1, 1))[0]
            job["fp16"] = os.path.join(work, "fp16_%d.blob" % n)
            open(job["fp16"], "wb").write(T.retarget(t16, h, w, layouts))
        except ValueError as e:
            print("cin %d cout %d k %d %dx%d refused: %s" % (cin, cout, k, h, w, e), flush=True)
            continue
        jobs.append(job)
    return jobs


def timed(path):
    core = zenpu.Core()
    names = ("int8", "int8 compiler", "fp16")
    for job in json.load(open(path)):
        reqs = {k: core.import_model(open(job[k], "rb").read(), "NPU").create_infer_request() for k in names}
        shape = (1, job["cin"], job["h"], job["w"])
        feeds = {k: np.random.default_rng(1).integers(0, 256, shape).astype(np.uint8) for k in names[:2]}
        feeds["fp16"] = np.random.default_rng(1).standard_normal(shape).astype(np.float16)
        outs = {k: np.array(reqs[k].infer({0: feeds[k]})[0]) for k in names}
        ts = {k: [] for k in names}
        for r in range(ROUNDS + 1):  # round 0 is warm-up; the order rotates between rounds
            for k in names[r % 3:] + names[:r % 3]:
                for _ in range(CALLS):
                    t = time.perf_counter()
                    reqs[k].infer({0: feeds[k]}, share_inputs=True, share_outputs=True)
                    if r:
                        ts[k].append(time.perf_counter() - t)
        print("cin %d cout %d k %d %dx%d: " % tuple(job[k] for k in ("cin", "cout", "k", "h", "w")) + " | ".join(
            "%s %.3f ms (p25 %.3f, p75 %.3f)" % ((k,) + tuple(1e3 * np.percentile(v, q) for q in (50, 25, 75)))
            for k, v in ts.items()) + " | int8 equals compiler's: %s" % np.array_equal(outs["int8"], outs["int8 compiler"]),
            flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="int8_speed_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "300", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
