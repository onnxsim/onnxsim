"""Check chain_retarget.py: retarget two-conv templates (compiled at 16x16), compare with the compiler's blob for the same
graph, and run on the NPU against numpy. Each inference is run under `flock ~/cache/npu.lock`.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python chain_verify.py [--held-out] [--options] [--serialize] [--no-device]
"""
import os
import subprocess
import sys
import tempfile

import chain_decode as C
import chain_retarget as R
import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, numpy_helper, save
from verify_retarget import differing_sections, numpy_conv

CHAINS = [(16, 32, 48, 3, 3), (32, 16, 16, 3, 3), (64, 16, 32, 3, 3), (32, 64, 16, 3, 3), (16, 16, 16, 3, 3), (16, 64, 32, 1, 3)]
SIZES = [(16, 32), (32, 32), (48, 16), (32, 64), (48, 48), (64, 32)]
HELD_OUT_CHAINS = [(48, 16, 64, 3, 3), (64, 32, 16, 5, 3), (16, 48, 16, 3, 1), (32, 32, 32, 1, 1), (64, 64, 64, 3, 3)]
HELD_OUT_SIZES = [(16, 16), (16, 48), (64, 16), (48, 32), (32, 48), (64, 64)]


def compile_chain(work, name, c, k, h, w, s, weights, bias, relu):
    nodes, inits, t = [], [], "x"
    for i in (0, 1):
        names = ["W%d" % i]
        inits.append(numpy_helper.from_array(weights[i].astype(np.float16), names[0]))
        if bias[i] is not None:
            names.append("B%d" % i)
            inits.append(numpy_helper.from_array(bias[i].astype(np.float16), names[1]))
        out = "y" if i and not relu[i] else "c%d" % i
        nodes.append(helper.make_node("Conv", [t] + names, [out], pads=[k[i] // 2] * 4, strides=[s[i]] * 2))
        if relu[i]:
            nodes.append(helper.make_node("Relu", [out], ["y" if i else "r0"]))
        t = "r0" if relu[i] else out
    total = s[0] * s[1]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, c[0], h, w])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, c[2], h // total, w // total])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "FP16", "-op", "FP16"],
                   check=True, capture_output=True, cwd=work)
    return blob


def new_weights(c, k, seed):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((c[i + 1], c[i], k[i], k[i])) * (0.6 / np.sqrt(c[i]) / k[i])).astype(np.float16) for i in (0, 1)]


def options(rng, c, k, h, w):
    while True:
        s = (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
        if all(x % 16 == 0 for x in (h // s[0], w // s[0], h // s[0] // s[1], w // s[0] // s[1])) and h % (s[0] * s[1]) == 0:
            break
    weights = new_weights(c, k, int(rng.integers(1 << 30))) if rng.integers(2) else None
    bias = [(rng.standard_normal(c[i + 1]) * 0.5).astype(np.float16) if rng.integers(2) else None for i in (0, 1)]
    return s, weights, bias, [bool(rng.integers(2)) for _ in (0, 1)]


def infer(work, blob, x):
    out = tempfile.mkdtemp(dir=work)
    x.tofile(os.path.join(out, "in.bin"))
    open(os.path.join(out, "p.blob"), "wb").write(blob)
    res = os.path.join(out, "res")
    os.mkdir(res)
    r = subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), "timeout", "60", os.path.join(OV, "infer_tool"), "-m",
                        os.path.join(out, "p.blob"), "-d", "NPU", "-i", os.path.join(out, "in.bin"), "-o", res],
                       capture_output=True, text=True, cwd=out)
    if r.returncode != 0 or not os.listdir(res):
        sys.exit("device error (rc %d): %s" % (r.returncode, r.stderr[-800:]))
    return np.fromfile(os.path.join(res, os.listdir(res)[0]), np.float16).astype(np.float64)


def main():
    device = "--no-device" not in sys.argv
    held = "--held-out" in sys.argv
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="chain_")
    chains, sizes = (HELD_OUT_CHAINS, HELD_OUT_SIZES) if held else (CHAINS, SIZES)
    rng = np.random.default_rng(31 if held else 7) if "--options" in sys.argv else None
    total = same = other = refused = ran = good = waits = 0
    for c0, c1, c2, k1, k2 in chains:
        c, k = (c0, c1, c2), (k1, k2)
        base = new_weights(c, k, 0)
        template = compile_chain(work, "t_%d_%d_%d_%d_%d" % (c0, c1, c2, k1, k2), c, k, 16, 16, (1, 1), base, (None, None), (False, False))
        for h, w in sizes:
            s, nw, bias, relu = options(rng, c, k, h, w) if rng else ((1, 1), None, [None, None], [False, False])
            label = "%d-%d-%d k%d%d -> %dx%d s%d%d%s%s%s%s%s" % (c0, c1, c2, k1, k2, h, w, *s, " W" if nw else "",
                    " B1" if bias[0] is not None else "", " B2" if bias[1] is not None else "", " R1" if relu[0] else "",
                    " R2" if relu[1] else "")
            total += 1
            used = nw or base
            try:
                blob = R.retarget(template, h, w, layouts, s, nw or (None, None), bias, relu, "--serialize" in sys.argv)
            except ValueError as e:
                refused += 1
                print("%-46s refused: %s" % (label, e), flush=True)
                continue
            wait = R.place(R.Shape(c, k, h, w, s), "--serialize" in sys.argv)["wait"]
            waits += wait
            ref = compile_chain(work, "r_%d" % total, c, k, h, w, s, used, bias, relu)
            diff = differing_sections(blob, open(ref, "rb").read())
            same += not diff
            other += diff == "other structure"
            line = "%-46s wait%d %s" % (label, wait, "identical" if not diff else
                                         "other structure" if diff == "other structure" else "differs in %s" % ",".join(diff))
            if device:
                x = (np.random.default_rng(h * 1000 + w).standard_normal((1, c0, h, w))).astype(np.float16)
                got = infer(work, blob, x)
                expect = x[0].astype(np.float64)
                for i in (0, 1):
                    expect = numpy_conv(expect, used[i].astype(np.float64), s[i],
                                        None if bias[i] is None else bias[i].astype(np.float64), relu[i]).astype(np.float16).astype(np.float64)
                rel = np.abs(got.reshape(expect.shape) - expect).max() / max(np.abs(expect).max(), 1e-9)
                ran += 1
                good += rel < 5e-3
                line += " | err %.1e (ref max %.2g)" % (rel, np.abs(expect).max())
            print(line, flush=True)
    print("cases %d: identical to compiler %d, compiler other structure %d, values differ %d, refused %d; second weight DMA waits in %d" % (
        total, same, other, total - same - other - refused, refused, waits))
    if device:
        print("device runs within 5e-3 of numpy: %d of %d" % (good, ran))


if __name__ == "__main__":
    main()
