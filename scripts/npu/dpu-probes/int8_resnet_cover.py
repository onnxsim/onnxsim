"""Count which ResNet50 convs fit int8_retarget.py; for each distinct fitting shape retarget with random int8 quantization
(not the model's weights), check it on the NPU against numpy and the compiler's blob, and time both. Shapes whose height
times width is not a multiple of 16 are padded on the host (int8_pad.py) and our times include that. The timing runs under
`flock ~/cache/npu.lock` (the script re-runs itself with --time).

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python int8_resnet_cover.py
Reads ~/models/resnet50_opset17.onnx.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


def build(work):
    import decode_dpu as D
    import int8_common as Q
    import int8_pad as P
    import int8_retarget as R
    import onnx
    import retarget_conv as T
    from onnx import shape_inference

    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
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
    jobs, why, seen = [], {}, {}
    for c in convs:
        cin, cout, k, h, w, s, pad = c
        r = None
        if cin % 16 or cout % 16:
            r = "channels not a multiple of 16"
        elif pad != k // 2:
            r = "padding"
        ph, pw = (h, w) if h * w % 16 == 0 else P.padded_shape(h, w, s)  # others are padded on the host (int8_pad.py)
        if r is None and R.placement(cin, cout, k, ph, pw, s)["end"] > T.MAX_END:
            r = "past the on-chip bound"
        if r is None and c not in seen:
            q = Q.quant_params(np.random.default_rng(len(seen)), cin, cout, k)
            try:
                ph, pw = (h, w) if h * w % 16 == 0 else P.padded_shape(h, w, s)
                t = Q.compile_qconv(work, "t%d" % len(seen), cin, cout, *P.TEMPLATE_SIZE[len(R.first_task(ph, pw)[1])], k, q)
                blob = R.retarget(t, ph, pw, layouts, s, None, False)
                job = dict(
                    c=c,
                    at=[ph, pw],
                    zp=q["x_zp"],
                    ours=os.path.join(work, "o%d.blob" % len(seen)),
                    ref=Q.compile_qconv(work, "r%d" % len(seen), cin, cout, h, w, k, q, s),
                )
                open(job["ours"], "wb").write(blob)
                x = np.random.default_rng(1).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
                got, theirs = Q.infer(work, blob, P.pad(x, ph, pw, q["x_zp"])), Q.infer(work, open(job["ref"], "rb").read(), x)
                if got is None or theirs is None:
                    sys.exit("DEVICE ERROR")
                got = P.crop(got.reshape(1, cout, ph // s, pw // s), h, w, s).ravel()
                steps, frac = Q.errors(got, Q.numpy_qconv(x[0], q, s))
                job.update(ok=bool(steps <= 1 and frac > 0.999), equal=bool(np.array_equal(got, theirs)))
                jobs.append(job)
                seen[c] = None
            except ValueError as e:
                seen[c] = "retargeter refused: %s" % e
        if r is None:
            r = seen[c]
        why[r or "fits"] = why.get(r or "fits", 0) + 1
    print("ResNet50 convs: %d; %s" % (len(convs), why))
    print(
        "distinct fitting shapes: %d; within 1 step of numpy: %d; equal to the compiler blob's output: %d"
        % (len(jobs), sum(j["ok"] for j in jobs), sum(j["equal"] for j in jobs))
    )
    return jobs, [c for c in convs]


def timed(path):
    import int8_pad as P
    import openvino as ov

    core = ov.Core()
    jobs, convs = json.load(open(path))
    count = {}
    for c in convs:
        count[tuple(c)] = count.get(tuple(c), 0) + 1
    total = [0.0, 0.0]
    for j in jobs:
        cin, cout, k, h, w, s, _ = j["c"]
        reqs = [core.import_model(open(j[n], "rb").read(), "NPU").create_infer_request() for n in ("ours", "ref")]
        x = np.random.default_rng(1).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
        ph, pw = j["at"]

        def ours():  # with the host's pad and crop where the shape needs them
            if (ph, pw) == (h, w):
                return reqs[0].infer({0: x}, share_inputs=True, share_outputs=True)[0]
            y = reqs[0].infer({0: P.pad(x, ph, pw, j["zp"])}, share_inputs=True, share_outputs=True)[0]
            return np.ascontiguousarray(P.crop(y, h, w, s))

        walks = (ours, lambda: reqs[1].infer({0: x}, share_inputs=True, share_outputs=True)[0])
        same = np.array_equal(np.array(walks[0]()), np.array(walks[1]()))
        ts = [[], []]
        for r in range(7):
            for i in (0, 1) if r % 2 else (1, 0):
                for _ in range(50):
                    t = time.perf_counter()
                    walks[i]()
                    if r:
                        ts[i].append(time.perf_counter() - t)
        med = [1e3 * float(np.median(v)) for v in ts]
        total = [total[i] + med[i] * count[tuple(j["c"])] for i in (0, 1)]
        print(
            "cin %4d cout %4d k %d %dx%d (as %dx%d) s%d x%d: ours %.3f ms, compiler %.3f ms, same output in process: %s"
            % (cin, cout, k, h, w, ph, pw, s, count[tuple(j["c"])], *med, same),
            flush=True,
        )
    print("sum over the fitting convs: ours %.2f ms, compiler %.2f ms" % tuple(total))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--time"]:
        timed(sys.argv[2])
    else:
        work = tempfile.mkdtemp(prefix="rcov_")
        path = os.path.join(work, "jobs.json")
        json.dump(build(work), open(path, "w"))
        sys.stdout.flush()
        subprocess.run(
            [
                "flock",
                os.path.expanduser("~/cache/npu.lock"),
                "timeout",
                "300",
                sys.executable,
                os.path.abspath(__file__),
                "--time",
                path,
            ],
            check=True,
        )
