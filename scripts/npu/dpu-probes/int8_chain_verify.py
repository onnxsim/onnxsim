"""Check int8_chain_retarget.py: retarget int8 two-conv templates (compiled at 16x16), compare with the compiler's blob for
the same graph, and run both on the NPU: ours against a numpy quantized reference and bit for bit against the compiler's.
Each inference holds ~/cache/npu.lock; the script stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python int8_chain_verify.py [--held-out]
    [--options] [--no-device]
"""
import os
import subprocess
import sys
import tempfile

import chain_decode as C
import int8_chain_retarget as R
import int8_common as Q
import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, numpy_helper, save
from verify_retarget import OTHER_STRUCTURE, differing_sections

CHAINS = [(16, 32, 48, 3, 3), (32, 16, 16, 3, 3), (64, 16, 32, 3, 3), (32, 64, 16, 3, 3), (16, 16, 16, 3, 3), (16, 64, 32, 1, 3)]
SIZES = [(16, 32), (32, 32), (48, 16), (32, 64), (48, 64), (64, 32)]
HELD_OUT_CHAINS = [(48, 16, 64, 3, 3), (64, 32, 16, 5, 3), (16, 48, 16, 3, 1), (32, 32, 32, 1, 1), (64, 64, 64, 3, 3)]
HELD_OUT_SIZES = [(16, 16), (80, 16), (64, 16), (48, 32), (32, 16), (64, 64)]


def quants(c, k, seed):
    """Random quantization of both convs, the second one reading what the first one writes."""
    first = Q.quant_params(np.random.default_rng(seed), c[0], c[1], k[0])
    second = Q.quant_params(np.random.default_rng(seed + 1), c[1], c[2], k[1])
    # an input from the first conv varies by about 40 steps, a uniform one by about 74
    second["y_scale"] = float(np.float32(second["y_scale"] / second["x_scale"] * first["y_scale"] * 40 / 74))
    second["x_scale"], second["x_zp"] = first["y_scale"], first["y_zp"]
    return [first, second]


def compile_qchain(work, name, c, k, h, w, qs, strides=(1, 1), relu=(False, False)):
    inits, nodes = [], []

    def const(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    t, scale, zp = "x", const("xs", np.float32(qs[0]["x_scale"])), const("xz", np.uint8(qs[0]["x_zp"]))
    for i, q in enumerate(qs):
        nodes.append(helper.make_node("DequantizeLinear", [t, scale, zp], ["xf%d" % i]))
        nodes.append(helper.make_node("DequantizeLinear", [const("W%d" % i, q["weights"]),
                                      const("ws%d" % i, q["w_scale"].astype(np.float32)),
                                      const("wz%d" % i, np.zeros(c[i + 1], np.int8))], ["Wf%d" % i], axis=0))
        inputs = ["xf%d" % i, "Wf%d" % i]
        if q["bias"] is not None:
            nodes.append(helper.make_node("DequantizeLinear", [
                const("B%d" % i, q["bias"].astype(np.int32)), const("bs%d" % i, (q["x_scale"] * q["w_scale"]).astype(np.float32)),
                const("bz%d" % i, np.zeros(c[i + 1], np.int32))], ["Bf%d" % i], axis=0))
            inputs.append("Bf%d" % i)
        nodes.append(helper.make_node("Conv", inputs, ["c%d" % i], pads=[k[i] // 2] * 4, strides=[strides[i]] * 2))
        last = "c%d" % i
        if relu[i]:
            nodes.append(helper.make_node("Relu", [last], ["r%d" % i]))
            last = "r%d" % i
        t = "y" if i else "m"
        scale, zp = const("ys%d" % i, np.float32(q["y_scale"])), const("yz%d" % i, np.uint8(q["y_zp"]))
        nodes.append(helper.make_node("QuantizeLinear", [last, scale, zp], [t]))
    total = strides[0] * strides[1]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, c[0], h, w])],
                              [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, c[2], h // total, w // total])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "U8", "-op", "U8"],
                   check=True, capture_output=True, cwd=work)
    return blob


def numpy_qchain(x, qs, strides, relu):
    first = np.clip(np.rint(Q.numpy_qconv(x, qs[0], strides[0], relu[0])), 0, 255).astype(np.uint8)
    return Q.numpy_qconv(first, qs[1], strides[1], relu[1])


def options(rng, c, k, h, w):
    while True:
        s = (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
        total = s[0] * s[1]
        if h % total == 0 and w % total == 0 and all(x % 16 == 0 for x in (h // s[0], w // s[0], h // total, w // total)):
            break
    qs = None
    if rng.integers(4):  # new weights, scales, zero points and perhaps biases
        qs = quants(c, k, int(rng.integers(1 << 30)))
        for i, q in enumerate(qs):
            if rng.integers(2):
                q["bias"] = np.rint(rng.standard_normal(c[i + 1]) * 20 * q["y_scale"] / (q["x_scale"] * q["w_scale"])).astype(np.int32)
    return s, qs, [bool(rng.integers(2)) for _ in (0, 1)]


def main():
    device = "--no-device" not in sys.argv
    held = "--held-out" in sys.argv
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="qchain_")
    chains, sizes = (HELD_OUT_CHAINS, HELD_OUT_SIZES) if held else (CHAINS, SIZES)
    rng = np.random.default_rng(131 if held else 107) if "--options" in sys.argv else None
    total = same = other = differ = refused = ran = good = equal = 0
    worst, matched, elements = 0, 0.0, 0.0
    for c0, c1, c2, k1, k2 in chains:
        c, k = (c0, c1, c2), (k1, k2)
        tq = quants(c, k, c0 * 1000 + c1 * 10 + c2 + k1)
        template = compile_qchain(work, "t_%d_%d_%d_%d_%d" % (c0, c1, c2, k1, k2), c, k, 16, 16, tq)
        for h, w in sizes:
            if (h, w) == (16, 16):
                continue
            total += 1
            s, qs, relu = options(rng, c, k, h, w) if rng else ((1, 1), None, [False, False])
            used = qs or tq
            label = "%d-%d-%d k%d,%d -> %dx%d s%d%d%s%s%s%s" % (c0, c1, c2, k1, k2, h, w, *s, " Q" if qs else "",
                    " B" if any(q["bias"] is not None for q in used) else "", " R1" if relu[0] else "", " R2" if relu[1] else "")
            try:
                blob = R.retarget(template, h, w, layouts, s, qs, relu)
            except ValueError as e:
                refused += 1
                print("%-44s refused: %s" % (label, e), flush=True)
                continue
            ref = compile_qchain(work, "r%d" % total, c, k, h, w, used, s, relu)
            ref = open(ref, "rb").read()
            diff = differing_sections(blob, ref)
            same += not diff
            other += diff == OTHER_STRUCTURE
            differ += bool(diff) and diff != OTHER_STRUCTURE
            line = "%-44s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            if device:
                x = np.random.default_rng(h * 1000 + w).integers(0, 256, (1, c0, h, w)).astype(np.uint8)
                got, theirs = Q.infer(work, blob, x), Q.infer(work, ref, x)
                if got is None or theirs is None:
                    print(line + " | DEVICE ERROR, stopping", flush=True)
                    sys.exit(1)
                expect = numpy_qchain(x[0], used, s, relu)
                steps, frac = Q.errors(got, expect)
                ran += 1
                good += steps <= 1 and frac > 0.999
                equal += np.array_equal(got, theirs)
                worst = max(worst, steps)
                matched += frac * expect.size
                elements += expect.size
                clipped = float(((expect <= 0) | (expect >= 255)).mean())
                line += " | max %d step(s), %.5f equal (%.2f saturated), %s the compiled blob's output" % (
                    steps, frac, clipped, "equals" if np.array_equal(got, theirs) else "DIFFERS from")
            print(line, flush=True)
    print("cases %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d" % (total, same, other, differ, refused))
    if device:
        print("device runs within 1 step and over 99.9%% equal to numpy: %d of %d; largest difference %d step(s); equal "
              "elements %.6f of %d; same output as the compiled blob: %d of %d" % (
                  good, ran, worst, matched / max(elements, 1), int(elements), equal, ran))


if __name__ == "__main__":
    main()
