"""Check split_conv.py on the NPU against numpy, and time it against the compiler's own blob for the same conv.

Usage: NPU_COMPILER_SRC=... python split_verify.py [--shapes | --held-out]
       ... python split_verify.py --resnet ~/models/resnet50_opset17.onnx
Needs the NPU driver (../zenpu.py), numpy and onnx. Device sections take an flock on
~/cache/npu.lock.
"""
import argparse
import os
import tempfile
import time

import decode_dpu as D
import numpy as np
import split_conv as S
from check_field_names import compile_conv
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

# cin, cout, kernel, height, width, stride, bias, relu
SHAPES = [
    # past the on-chip cap of a single retargeted blob, or split by the compiler
    (16, 32, 3, 224, 224, 1, False, False), (16, 32, 3, 512, 64, 1, False, False), (16, 32, 3, 64, 512, 1, False, False),
    (64, 64, 3, 112, 112, 1, True, True), (64, 64, 3, 112, 112, 2, True, False), (128, 128, 3, 56, 56, 1, True, True),
    (32, 48, 5, 128, 128, 1, False, True), (256, 64, 1, 56, 56, 1, True, False), (64, 256, 1, 56, 56, 1, False, False),
    (512, 128, 1, 28, 28, 1, True, True),
    # sizes that are not multiples of 16
    (3, 64, 7, 224, 224, 2, True, True), (24, 40, 3, 100, 75, 2, True, False), (16, 32, 5, 97, 131, 1, False, True),
    (100, 60, 1, 33, 50, 1, True, False),
    # large channel counts
    (1024, 256, 1, 14, 14, 1, True, True), (2048, 512, 1, 7, 7, 1, True, False), (512, 2048, 1, 7, 7, 1, False, False),
    (512, 512, 3, 7, 7, 1, True, True),
]
# a second set, first run after the first set passed
HELD_OUT = [
    (48, 80, 3, 150, 190, 1, True, False), (80, 48, 5, 121, 83, 2, False, True), (32, 32, 7, 200, 90, 1, True, True),
    (192, 96, 3, 60, 44, 2, True, True), (7, 9, 3, 301, 299, 2, True, False), (640, 160, 1, 21, 37, 2, False, True),
    (96, 304, 3, 40, 72, 1, False, False), (1536, 64, 1, 12, 20, 1, True, True), (16, 16, 7, 16, 400, 2, False, False),
    (384, 384, 3, 14, 14, 1, True, False),
]
TOL = 2e-3


def timed(fn, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return ts


def check(core, templates, work, name, weights, bias, relu, stride, h, w, seed, repeats):
    cout, cin, k, _ = weights.shape
    x = np.random.default_rng(seed).standard_normal((cin, h, w)).astype(np.float16)
    conv = S.SplitConv(templates, weights, bias, relu, stride, h, w)
    expect = S.reference(x, weights, bias, relu, stride)
    t = time.perf_counter()
    try:
        ref_blob = open(compile_conv(work, "ref_" + name, cin, cout, h, w, k, k, (k // 2,) * 4, (stride,) * 2, weights, bias,
                                     relu)[0], "rb").read()
    except Exception as e:  # noqa: BLE001
        print("  compiler failed: %s" % e, flush=True)
        ref_blob = None
    compile_s = time.perf_counter() - t
    with S.npu_lock():
        conv.load(core)
        got = conv.run(x)
        err = S.relative_error(got, expect)
        mine, theirs, dev = [], [], []
        ref_err, same = float("nan"), "-"
        if ref_blob is not None:
            req = core.import_model(ref_blob, "NPU").create_infer_request()
            xr = x[None]
            ref_out = np.array(req.infer({0: xr})[0])
            ref_err = S.relative_error(ref_out, expect)
            if conv.ni == 1:  # with split input channels our result is a host sum in fp32
                same = "yes" if np.array_equal(got, ref_out.reshape(got.shape)) else "no"

            def ref_run():  # the same host work as one launch of ours: copy in, run, copy out
                req.get_input_tensor(0).data[...] = xr
                req.infer()
                np.array(req.get_output_tensor(0).data)
        for rnd in range(4):  # interleaved, order swapped every round
            for which in ((0, 1) if rnd % 2 == 0 else (1, 0)):
                if which == 0:
                    for _ in range(repeats):
                        mine.append(timed(lambda: conv.run(x), 1)[0])
                        dev.append(conv.device_s)
                elif ref_blob is not None:
                    theirs += timed(ref_run, repeats)
        conv.reqs = None
    m, d = np.median(mine) * 1e3, np.median(dev) * 1e3
    r = np.median(theirs) * 1e3 if theirs else float("nan")
    print("%-34s %s | ours err %.1e %s | compiler err %.1e | same bits %s | ms ours %.3f (in infer %.3f), compiler %.3f | retarget %.3f s, compile %.2f s" % (
        name, conv.describe(), err, "ok" if err < TOL else "WRONG", ref_err, same, m, d, r, conv.retarget_s, compile_s), flush=True)
    return err < TOL, m, r, conv


def resnet_convs(path):
    """[(name, weights, bias, relu, stride, h, w)] of every Conv of the model, with shapes from shape inference."""
    import onnx
    from onnx import numpy_helper, shape_inference

    model = onnx.load(path)
    inferred = shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    out = []
    for n in model.graph.node:
        if n.op_type != "Conv":
            continue
        attr = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        weights = inits[n.input[1]]
        k = weights.shape[2]
        stride = attr.get("strides", [1, 1])
        assert attr.get("group", 1) == 1 and list(attr.get("dilations", [1, 1])) == [1, 1]
        assert list(attr.get("pads", [0] * 4)) == [k // 2] * 4 and weights.shape[3] == k and stride[0] == stride[1]
        bias = inits[n.input[2]] if len(n.input) > 2 else None
        relu = [c.op_type for c in consumers.get(n.output[0], [])] == ["Relu"]
        _, _, h, w = shapes[n.input[0]]
        out.append((n.name.strip("/").replace("/", "_").replace(".", "_"), weights.astype(np.float16),
                    None if bias is None else bias.astype(np.float16), relu, int(stride[0]), h, w))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--shapes", action="store_true")
    ap.add_argument("--resnet", help="ONNX model whose convs are run one by one with their real weights")
    ap.add_argument("--repeats", type=int, default=10, help="timed runs per round (4 rounds)")
    ap.add_argument("--only", type=int, help="run only this case")
    args = ap.parse_args()

    core = zenpu.Core()
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_split_")
    templates = S.Templates(work, layouts)
    if args.resnet:
        cases = resnet_convs(args.resnet)
    else:
        cases = []
        rng = np.random.default_rng(31 if args.held_out else 7)
        for cin, cout, k, h, w, stride, bias, relu in (HELD_OUT if args.held_out else SHAPES):
            weights = (rng.standard_normal((cout, cin, k, k)) / np.sqrt(cin * k * k)).astype(np.float16)
            b = rng.standard_normal(cout).astype(np.float16) if bias else None
            name = "c%d_%d_k%d_%dx%d_s%d%s%s" % (cin, cout, k, h, w, stride, "_B" if bias else "", "_R" if relu else "")
            cases.append((name, weights, b, relu, stride, h, w))
    if args.only is not None:
        cases = [cases[args.only]]
    good = total = 0
    sum_mine = sum_ref = 0.0
    timed_both = 0
    for n, (name, weights, bias, relu, stride, h, w) in enumerate(cases):
        if args.resnet:
            cout, cin, k, _ = weights.shape
            print("conv %d: cin %d cout %d k %d %dx%d s%d%s%s" % (n, cin, cout, k, h, w, stride, " B" if bias is not None else "",
                  " relu" if relu else ""), flush=True)
        total += 1
        try:
            ok, m, r, _ = check(core, templates, work, name, weights, bias, relu, stride, h, w, n, args.repeats)
        except ValueError as e:
            print("%-34s not handled: %s" % (name, e), flush=True)
            continue
        good += ok
        if r == r:
            sum_mine += m
            sum_ref += r
            timed_both += 1
    print("correct (max error / max value below %g): %d of %d" % (TOL, good, total))
    print("sum of median ms over the %d convs timed both ways: ours %.2f, compiler %.2f" % (timed_both, sum_mine, sum_ref))
    print("templates compiled: %d, %.1f s" % (len(templates.cache), templates.compile_s))


if __name__ == "__main__":
    main()
