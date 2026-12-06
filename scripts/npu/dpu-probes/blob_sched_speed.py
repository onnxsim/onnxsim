"""Time runs of identity blocks: our scheduler's single blob (its default way of joining blocks, and the "separate" one),
our one-block blobs launched in turn, the compiler's single blob of all the blocks and its one-block blobs in turn. All with
random int8 quantization. Blobs are made first; only the timing runs under `flock ~/cache/npu.lock` (re-run with --time).
Check that the host is otherwise idle before believing a number. --runs times runs holding blocks with a convolution
shortcut instead (ResNet50's first stages): our single blob, the compiler's single blob and its one-block blobs in turn.
--mlp does the same for runs of int8 transformer MLP blocks (mlp_block.py); --linear times streamed linear layers
(blob_sched.linear) against the compiler's blob of the same layer.

Usage: NPU_COMPILER_SRC=... python blob_sched_speed.py [--runs | --mlp | --linear [--big | --split]]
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

# (channels, height = width, blocks); ResNet50 has two blocks of 256 channels at 56x56 in a row and three of 512 at 28x28
CASES = [((64, 16, 16, 64), 28, 2), ((64, 16, 16, 64), 28, 4), ((64, 16, 16, 64), 28, 6), ((256, 64, 64, 256), 56, 2),
         ((512, 128, 128, 512), 28, 2), ((512, 128, 128, 512), 28, 3), ((256, 64, 64, 256), 28, 6)]
NAMES = ("ours one blob", "ours one blob, separate blocks", "ours one per block", "compiler one blob", "compiler one per block")
ROUNDS, CALLS = 8, 50
RUN_NAMES = ("ours one blob", "compiler one blob", "compiler one per block")


def build_linear(work):
    import blob_sched as sched
    import blob_sched_linear_verify as LV
    import chain_decode as C
    import linear_block as LB
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    templates = LV.Templates(work)
    jobs = []
    # PLaMo 3's o and qkv projections at one decode step (4 rows, as the compiler pads), and smaller ones
    shapes = ((4, 3072, 2560), (4, 2560, 4096), (1, 2560, 2560), (4, 2560, 2560), (32, 2560, 2560), (4, 2048, 2048))
    if "--big" in sys.argv:  # past 32 tasks: PLaMo 3's gate/up (2560 -> 20480) among them
        shapes = ((4, 2560, 10240), (4, 2560, 20480), (16, 2560, 20480))
    if "--split" in sys.argv:  # K cut in two: PLaMo 3's down projection
        shapes = ((1, 10240, 2560), (4, 10240, 2560), (16, 10240, 2560))
    for n, (S, K, N_) in enumerate(shapes):
        q = LV.quantized(K, N_, 900 + n)
        template = templates.get(K, N_)
        t = time.perf_counter()
        one = os.path.join(work, "lin%d.blob" % n)
        build = sched.linear_split if LB.split_chunk(K, N_) else sched.linear
        open(one, "wb").write(build(template, S, layouts, q))
        build_ms = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        whole = LV.compile_linear(work, "linwhole%d" % n, S, q)
        compile_ms = 1e3 * (time.perf_counter() - t)
        jobs.append(dict(label="%d tokens, %d -> %d (%.1f MB of weights)" % (S, K, N_, K * N_ / 2**20), shape=(1, S, K),
                         names=("ours", "compiler"), build_ms=build_ms, compile_ms=compile_ms, walks=[[one], [whole]]))
    return jobs


def build_mlp(work):
    import blob_sched as sched
    import blob_sched_mlp_verify as MV
    import chain_decode as C
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    templates = MV.Templates(work)
    jobs = []
    # BERT-tiny-like, ViT-Tiny-like (196 patches, no class token), and a longer sequence
    for n, (S, H, F, count) in enumerate(((128, 128, 512, 2), (128, 128, 512, 6), (196, 192, 768, 4), (512, 64, 256, 4))):
        specs = MV.quantized(H, F, count, 800 + n)
        t = time.perf_counter()
        one = os.path.join(work, "mlp%d.blob" % n)
        open(one, "wb").write(sched.run(templates.get(H, F), S, 1, layouts, templates.of(specs)))
        build_ms = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        whole = MV.compile_run(work, "mlpwhole%d" % n, S, specs)
        compile_ms = 1e3 * (time.perf_counter() - t)
        each = [MV.compile_run(work, "mlp%d_%d" % (n, j), S, [spec]) for j, spec in enumerate(specs)]
        jobs.append(dict(label="%d x MLP %d-%d-%d, %d tokens" % (count, H, F, H, S), shape=(1, S, H), names=RUN_NAMES,
                         build_ms=build_ms, compile_ms=compile_ms, walks=[[one], [whole], each]))
    return jobs


def build_runs(work):
    import blob_sched as sched
    import blob_sched_run_verify as RV
    import block_verify as B
    import chain_decode as C
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    templates = RV.Templates(work)
    jobs = []
    for n, (label, blocks) in enumerate((("layer2.0", RV.L2[:1]), ("layer2", RV.L2), ("layer1 + layer2", RV.L1 + RV.L2))):
        specs = RV.quantized(56, 56, blocks, 700 + n)
        run = templates.of(specs)
        skeleton = templates.skeleton()
        t = time.perf_counter()
        one = os.path.join(work, "run%d.blob" % n)
        open(one, "wb").write(sched.run(skeleton, 56, 56, layouts, run))
        build_ms = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        whole = B.compile_run(work, "runwhole%d" % n, 56, 56, specs)
        compile_ms = 1e3 * (time.perf_counter() - t)
        each, h = [], 56
        for j, spec in enumerate(specs):
            each.append(B.compile_run(work, "run%d_%d" % (n, j), h, h, [spec]))
            h //= spec["stride"]
        jobs.append(dict(label="%s, %d blocks" % (label, len(blocks)), shape=(1, blocks[0][0], 56, 56), names=RUN_NAMES,
                         build_ms=build_ms, compile_ms=compile_ms, walks=[[one], [whole], each]))
    return jobs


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
        jobs.append(dict(label="%d x %s %dx%d" % (count, "-".join(map(str, c)), h, h), shape=(1, c[0], h, h), names=NAMES,
                         build_ms=build_ms, compile_ms=compile_ms, walks=[
            [one], [ours("sep%d.blob" % n, quants, "separate")],
            [ours("ours%d_%d.blob" % (n, j), [quants[j]]) for j in range(count)], [whole],
            [B.compile_block(work, "r%d_%d" % (n, j), c, h, h, *quants[j]) for j in range(count)]]))
    return jobs


def timed(path, turbo):
    core = zenpu.Core()
    for job in json.load(open(path)):
        def load(p):
            return core.import_model(open(p, "rb").read(), "NPU", {"NPU_TURBO": "YES"} if turbo else {}).create_infer_request()

        x = np.random.default_rng(1).integers(0, 256, job["shape"]).astype(np.uint8)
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
        print("%s%s: " % (job["label"], " turbo" if turbo else "") + " | ".join(
            "%s %.3f ms" % (name, 1e3 * np.median(v)) for name, v in zip(job["names"], ts)) + " | outputs all equal: %s | making our "
            "blob %.0f ms, compile_tool %.0f ms" % (all(np.array_equal(outs[0], o) for o in outs[1:]), job["build_ms"],
                                                     job["compile_ms"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--time":
        timed(sys.argv[2], False)
        timed(sys.argv[2], True)
    else:
        work = tempfile.mkdtemp(prefix="sched_speed_")
        path = os.path.join(work, "jobs.json")
        builder = {"--runs": build_runs, "--mlp": build_mlp, "--linear": build_linear}
        chosen = next((f for flag, f in builder.items() if flag in sys.argv), build)
        json.dump(chosen(work), open(path, "w"))
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "500", sys.executable, os.path.abspath(__file__),
                        "--time", path], check=True)
