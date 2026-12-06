"""Time runs of identity blocks: our scheduler's single blob (its default way of joining blocks, and the "separate" one),
our one-block blobs launched in turn, the compiler's single blob of all the blocks and its one-block blobs in turn. All with
random int8 quantization. Blobs are made first; only the timing runs under `flock ~/cache/npu.lock` (re-run with --time).
Check that the host is otherwise idle before believing a number.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python blob_sched_speed.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

# (channels, height = width, blocks); ResNet50 has two blocks of 256 channels at 56x56 in a row and three of 512 at 28x28
CASES = [((64, 16, 16, 64), 28, 2), ((64, 16, 16, 64), 28, 4), ((64, 16, 16, 64), 28, 6), ((256, 64, 64, 256), 56, 2),
         ((512, 128, 128, 512), 28, 2), ((512, 128, 128, 512), 28, 3), ((256, 64, 64, 256), 28, 6)]
NAMES = ("ours one blob", "ours one blob, separate blocks", "ours one per block", "compiler one blob", "compiler one per block")
ROUNDS, CALLS = 8, 50


def build(work):
    import blob_sched as sched
    import blob_sched_verify as SV
    import block_verify as B
    import chain_decode as C
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    jobs = []
    for n, (c, h, count) in enumerate(CASES):
        quants = SV.chained(c, count, 400 + n)
        tq, ts = B.quantization(c, 5)
        template = B.compile_block(work, "t%d" % n, c, 16, 16, tq, ts)

        def ours(name, blocks, layout=None):
            path = os.path.join(work, name)
            open(path, "wb").write(sched.blocks(template, h, h, layouts, blocks, layout=layout))
            return path

        t = time.perf_counter()
        one = ours("ours%d.blob" % n, quants)
        build_ms = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        whole = B.compile_blocks(work, "whole%d" % n, c, h, h, quants)
        compile_ms = 1e3 * (time.perf_counter() - t)
        jobs.append(dict(c=c, h=h, count=count, build_ms=build_ms, compile_ms=compile_ms, walks=[
            [one], [ours("sep%d.blob" % n, quants, "separate")],
            [ours("ours%d_%d.blob" % (n, j), [quants[j]]) for j in range(count)], [whole],
            [B.compile_block(work, "r%d_%d" % (n, j), c, h, h, *quants[j]) for j in range(count)]]))
    return jobs


def timed(path, turbo):
    import openvino as ov
    core = ov.Core()
    for job in json.load(open(path)):
        def load(p):
            return core.import_model(open(p, "rb").read(), "NPU", {"NPU_TURBO": "YES"} if turbo else {}).create_infer_request()

        x = np.random.default_rng(1).integers(0, 256, (1, job["c"][0], job["h"], job["h"])).astype(np.uint8)
        walks = [[load(p) for p in blobs] for blobs in job["walks"]]

        def run(requests):
            y = x
            for request in requests:
                y = request.infer({0: y}, share_inputs=True, share_outputs=True)[0]
            return y

        outs = [np.array(run(w)) for w in walks]
        ts = [[] for _ in walks]
        for r in range(ROUNDS + 1):  # round 0 is warm-up; the order rotates between rounds
            for k in [(r + i) % len(walks) for i in range(len(walks))]:
                for _ in range(CALLS):
                    t = time.perf_counter()
                    run(walks[k])
                    if r:
                        ts[k].append(time.perf_counter() - t)
        print("%d x %s %dx%d%s: " % (job["count"], "-".join(map(str, job["c"])), job["h"], job["h"], " turbo" if turbo else "") + " | ".join(
            "%s %.3f ms" % (name, 1e3 * np.median(v)) for name, v in zip(NAMES, ts)) + " | outputs all equal: %s | making our "
            "blob %.0f ms, compile_tool %.0f ms" % (all(np.array_equal(outs[0], o) for o in outs[1:]), job["build_ms"],
                                                     job["compile_ms"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2], False)
        timed(sys.argv[2], True)
    else:
        work = tempfile.mkdtemp(prefix="sched_speed_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "500", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
