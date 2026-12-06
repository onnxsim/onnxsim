"""Count which ResNet50 convs run on blobs made by int8_retarget.py, with host padding (int8_pad.py) and output-channel
groups (int8_group.py) where needed. For each distinct shape: random int8 quantization (not the model's weights), checked on
the NPU against numpy and bit for bit against the compiler's blob, and timed. The timing runs under `flock ~/cache/npu.lock`
(the script re-runs itself with --time); our times include the host's padding, cropping and concatenation.

Usage: NPU_COMPILER_SRC=... python int8_resnet_cover.py
Reads ~/models/resnet50_opset17.onnx.
"""
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402


def resnet_convs():
    """[(cin, cout, kernel, height, width, stride, pad)] of every conv."""
    import onnx
    from onnx import shape_inference

    m = shape_inference.infer_shapes(onnx.load(os.path.expanduser("~/models/resnet50_opset17.onnx")))
    inits = {i.name: tuple(i.dims) for i in m.graph.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(m.graph.value_info) + list(m.graph.input)}
    convs = []
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        cout, cin, k, _ = inits[n.input[1]]
        a = {x.name: list(x.ints) for x in n.attribute}
        _, _, h, w = shapes[n.input[0]]
        convs.append((cin, cout, k, h, w, a["strides"][0], a["pads"][0]))
    return convs


def build(work):
    import decode_dpu as D
    import int8_common as Q
    import int8_group as G

    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    convs = resnet_convs()
    jobs, why, seen = [], {}, {}
    for c in convs:
        cin, cout, k, h, w, s, pad = c
        if c not in seen:
            r = None
            if cin % 16 or cout % 16:
                r = "channels not a multiple of 16"
            elif pad != k // 2:
                r = "padding"
            else:
                q = Q.quant_params(np.random.default_rng(len(seen)), cin, cout, k)
                try:
                    conv = G.Conv(work, "t%d" % len(seen), layouts, cin, cout, k, h, w, s, q)
                    ref = Q.compile_qconv(work, "r%d" % len(seen), cin, cout, h, w, k, q, s)
                    x = np.random.default_rng(1).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
                    outputs = [Q.infer(work, b, x if conv.at == (h, w) else G.P.pad(x, *conv.at, conv.zp)) for b in conv.blobs]
                    theirs = Q.infer(work, open(ref, "rb").read(), x)
                    if theirs is None or any(o is None for o in outputs):
                        sys.exit("DEVICE ERROR")
                    got = conv.run(lambda g, feed: outputs[g], x).ravel()
                    steps, frac = Q.errors(got, Q.numpy_qconv(x[0], q, s))
                    jobs.append(dict(c=c, conv=conv, ref=ref, ok=bool(steps <= 1 and frac > 0.999),
                                     equal=bool(np.array_equal(got, theirs))))
                    r = "runs, %s" % ("one blob" if conv.groups == 1 else "output channel groups")
                except ValueError as e:
                    r = "refused: %s" % e
            seen[c] = r
        why[seen[c]] = why.get(seen[c], 0) + 1
    print("ResNet50 convs: %d; %s" % (len(convs), why))
    print("distinct shapes run: %d; within 1 step of numpy: %d; equal to the compiler blob's output: %d" % (
        len(jobs), sum(j["ok"] for j in jobs), sum(j["equal"] for j in jobs)), flush=True)
    return jobs, convs


def timed(path):

    core = zenpu.Core()
    jobs, convs = pickle.load(open(path, "rb"))
    count = {}
    for c in convs:
        count[c] = count.get(c, 0) + 1
    total, whole = {}, [0.0, 0.0]
    for j in jobs:
        cin, cout, k, h, w, s, _ = j["c"]
        conv = j["conv"]
        requests = [core.import_model(b, "NPU").create_infer_request() for b in conv.blobs]
        reference = core.import_model(open(j["ref"], "rb").read(), "NPU").create_infer_request()
        x = np.random.default_rng(1).integers(0, 256, (1, cin, h, w)).astype(np.uint8)

        def ours():
            return conv.run(lambda g, feed: requests[g].infer({0: feed}, share_inputs=True, share_outputs=True)[0], x)

        walks = (ours, lambda: reference.infer({0: x}, share_inputs=True, share_outputs=True)[0])
        same = np.array_equal(np.array(walks[0]()), np.array(walks[1]()))
        ts = [[], []]
        for r in range(7):
            for i in (0, 1) if r % 2 else (1, 0):
                for _ in range(30):
                    t = time.perf_counter()
                    walks[i]()
                    if r:
                        ts[i].append(time.perf_counter() - t)
        med = [1e3 * float(np.median(v)) for v in ts]
        kind = "one blob" if conv.groups == 1 else "grouped"
        total.setdefault(kind, [0, 0.0, 0.0])
        total[kind] = [total[kind][0] + count[j["c"]]] + [total[kind][i + 1] + med[i] * count[j["c"]] for i in (0, 1)]
        whole = [whole[i] + med[i] * count[j["c"]] for i in (0, 1)]
        print("cin %4d cout %4d k %d %dx%d (as %dx%d) s%d x%d, %2d blobs: ours %.3f ms, compiler %.3f ms, same output: %s" % (
            cin, cout, k, h, w, *conv.at, s, count[j["c"]], conv.groups, *med, same), flush=True)
    for kind, (n, a, b) in total.items():
        print("%s: %d convs, ours %.2f ms, compiler %.2f ms" % (kind, n, a, b))
    print("all that run: ours %.2f ms, compiler %.2f ms" % tuple(whole))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--time"]:
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="rcov_")
        path = os.path.join(work, "jobs.pickle")  # written and read by this script only
        pickle.dump(build(work), open(path, "wb"))
        sys.stdout.flush()
        subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "300", sys.executable,
                        os.path.abspath(__file__), "--time", path], check=True)
