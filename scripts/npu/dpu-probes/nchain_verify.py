"""Check nchain_retarget.py on chains of three and four int8 convs: retarget compiler-made templates (compiled at 16x16),
compare with the compiler's blob for the same graph, and run both on the NPU: ours against a numpy quantized reference and bit
for bit against the compiler's. Each inference holds ~/cache/npu.lock; the script stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python nchain_verify.py [--held-out]
    [--options] [--no-device]
"""
import os
import subprocess
import sys
import tempfile

import chain_decode as C
import int8_common as Q
import nchain_retarget as R
import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, numpy_helper, save
from verify_retarget import OTHER_STRUCTURE, differing_sections

# (channels, kernels, relus of the template)
CHAINS = [((64, 16, 16, 64), (1, 3, 1), (True, True, False)), ((16, 32, 16, 32), (3, 3, 3), (False, True, False)),
          ((32, 16, 32, 16, 32), (3, 1, 3, 1), (True, False, True, False)), ((256, 64, 64, 256), (1, 3, 1), (True, True, False))]
SIZES = [(32, 32), (48, 16), (28, 28), (56, 56), (32, 64), (16, 24)]
HELD_OUT_CHAINS = [((128, 32, 32, 128), (1, 3, 1), (True, True, False)), ((48, 48, 16, 64), (5, 3, 1), (True, True, True)),
                   ((16, 16, 16, 16, 16), (3, 3, 3, 3), (False, False, False, False)),
                   ((512, 128, 128, 512), (1, 3, 1), (True, True, False))]
HELD_OUT_SIZES = [(16, 64), (28, 28), (64, 32), (14, 32), (40, 48), (56, 56)]


def quants(c, k, seed):
    """Random quantization of every conv, each reading what the one before writes."""
    out = []
    for i in range(len(k)):
        q = Q.quant_params(np.random.default_rng(seed + i), c[i], c[i + 1], k[i])
        if i:  # an input from a conv varies by about 40 steps, a uniform one by about 74
            q["y_scale"] = float(np.float32(q["y_scale"] / q["x_scale"] * out[-1]["y_scale"] * 40 / 74))
            q["x_scale"], q["x_zp"] = out[-1]["y_scale"], out[-1]["y_zp"]
        out.append(q)
    return out


def compile_n(work, name, c, k, h, w, qs, strides, relus):
    inits, nodes = [], []

    def const(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    t, scale, zp = "x", const("s", np.float32(qs[0]["x_scale"])), const("z", np.uint8(qs[0]["x_zp"]))
    for i, q in enumerate(qs):
        nodes.append(helper.make_node("DequantizeLinear", [t, scale, zp], ["xf%d" % i]))
        nodes.append(helper.make_node("DequantizeLinear", [
            const("W%d" % i, q["weights"]), const("ws%d" % i, q["w_scale"].astype(np.float32)),
            const("wz%d" % i, np.zeros(c[i + 1], np.int8))], ["Wf%d" % i], axis=0))
        inputs = ["xf%d" % i, "Wf%d" % i]
        if q["bias"] is not None:
            nodes.append(helper.make_node("DequantizeLinear", [
                const("B%d" % i, q["bias"].astype(np.int32)), const("bs%d" % i, (q["x_scale"] * q["w_scale"]).astype(np.float32)),
                const("bz%d" % i, np.zeros(c[i + 1], np.int32))], ["Bf%d" % i], axis=0))
            inputs.append("Bf%d" % i)
        nodes.append(helper.make_node("Conv", inputs, ["c%d" % i], pads=[k[i] // 2] * 4, strides=[strides[i]] * 2))
        last = "c%d" % i
        if relus[i]:
            nodes.append(helper.make_node("Relu", [last], ["r%d" % i]))
            last = "r%d" % i
        t = "y" if i == len(qs) - 1 else "m%d" % i
        scale, zp = const("ys%d" % i, np.float32(q["y_scale"])), const("yz%d" % i, np.uint8(q["y_zp"]))
        nodes.append(helper.make_node("QuantizeLinear", [last, scale, zp], [t]))
    total = int(np.prod(strides))
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, c[0], h, w])],
                              [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, c[-1], h // total, w // total])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "U8", "-op", "U8"],
                   check=True, capture_output=True, cwd=work)
    return blob


def numpy_chain(x, qs, strides, relus):
    for i, q in enumerate(qs):
        real = Q.numpy_qconv(x, q, strides[i], relus[i])
        x = np.clip(np.rint(real), 0, 255).astype(np.uint8)
    return real


def options(rng, c, k, h, w):
    n = len(k)
    strides = [1] * n
    if rng.integers(2) and h % 2 == 0 and w % 2 == 0 and (w // 2) % 16 == 0:
        strides[int(rng.integers(n))] = 2
    qs = None
    if rng.integers(4):
        qs = quants(c, k, int(rng.integers(1 << 30)))
        for i, q in enumerate(qs):
            if rng.integers(2):
                q["bias"] = np.rint(rng.standard_normal(c[i + 1]) * 20 * q["y_scale"] / (q["x_scale"] * q["w_scale"])).astype(np.int32)
    return strides, qs, [bool(rng.integers(2)) for _ in range(n)]


PLACEMENT_FIELDS = ("act_offset", "ac_base", "weight_start", "barrier", "next_sram_job", "invar_ptr", "invariant_.", "cfg_Reserved")
# the output stage's layout choice on the last conv: at some widths that are not multiples of 16 with many output channels the
# compiler picks the other one; single convs retargeted with ours gave bit-identical outputs (checked on the NPU)
LAYOUT_FIELDS = ("odu_cfg.nthw", "offset_addr.nthw_ntk")


def other_fields(ours, ref, layouts, work):
    """DPU fields that differ from the compiler's and are not about placement or task ordering."""
    paths = []
    for name, blob in (("ours", ours), ("ref", ref)):
        paths.append(os.path.join(work, name + "_cmp.blob"))
        open(paths[-1], "wb").write(blob)
    a, b = (C.decode(p, layouts) for p in paths)
    keys = sorted(k for k in set(a) | set(b) if k[0].startswith("task.dpu"))
    if any(k not in a or k not in b for k in keys):
        return ["a different number of DPU tasks"]
    return ["%s %d %s %x!=%x" % (k[0][9:12], k[1], f, a[k][f], b[k][f]) for k in keys for f in a[k]
            if a[k][f] != b[k][f] and not any(x in f for x in PLACEMENT_FIELDS)
            and not (f in LAYOUT_FIELDS and k[1] == max(i for s, i in keys if s == k[0]))]


def main():
    device = "--no-device" not in sys.argv
    held = "--held-out" in sys.argv
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="nchain_")
    chains, sizes = (HELD_OUT_CHAINS, HELD_OUT_SIZES) if held else (CHAINS, SIZES)
    rng = np.random.default_rng(211 if held else 197) if "--options" in sys.argv else None
    total = same = other = differ = refused = ran = good = equal = skipped = 0
    for number, (c, k, relus0) in enumerate(chains):
        n = len(k)
        tq = quants(c, k, 1000 * number + c[0])
        template = compile_n(work, "t%d" % number, c, k, 16, 16, tq, [1] * n, relus0)
        for h, w in sizes:
            total += 1
            strides, qs, relus = options(rng, c, k, h, w) if rng else ([1] * n, None, list(relus0))
            used = qs or tq
            label = "%s k%s %dx%d s%s%s%s r%s" % ("-".join(map(str, c)), "".join(map(str, k)), h, w, "".join(map(str, strides)),
                    " Q" if qs else "", " B" if any(q["bias"] is not None for q in used) else "", "".join(str(int(r)) for r in relus))
            try:
                blob = R.retarget(template, h, w, layouts, strides, qs, relus)
            except ValueError as e:
                refused += 1
                print("%-52s refused: %s" % (label, str(e)[:160]), flush=True)
                continue
            ref = open(compile_n(work, "r%d" % total, c, k, h, w, used, strides, relus), "rb").read()
            diff = differing_sections(blob, ref)
            same += not diff
            other += diff == OTHER_STRUCTURE
            wrong = bool(diff) and diff != OTHER_STRUCTURE
            differ += wrong
            line = "%-52s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            unexplained = other_fields(blob, ref, layouts, work)
            if unexplained:
                line += " | other DPU fields differ: %s" % unexplained[:4]
            if device and unexplained:
                skipped += 1
                line += " | not run"
            elif device:
                x = np.random.default_rng(h * 1000 + w).integers(0, 256, (1, c[0], h, w)).astype(np.uint8)
                got, theirs = Q.infer(work, blob, x), Q.infer(work, ref, x)
                if got is None or theirs is None:
                    print(line + " | DEVICE ERROR, stopping", flush=True)
                    sys.exit(1)
                expect = numpy_chain(x[0], used, strides, relus)
                steps, frac = Q.errors(got, expect)
                ran += 1
                good += steps <= 1 and frac > 0.999
                equal += np.array_equal(got, theirs)
                line += " | max %d step(s), %.5f equal to numpy, %s the compiled blob's output" % (
                    steps, frac, "equals" if np.array_equal(got, theirs) else "DIFFERS from")
            print(line, flush=True)
    print("cases %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d" % (total, same, other, differ, refused))
    if device:
        print("not run because other DPU fields differ: %d" % skipped)
        print("device runs within 1 step and over 99.9%% equal to numpy: %d of %d; same output as the compiled blob: %d of %d" % (
            good, ran, equal, ran))


if __name__ == "__main__":
    main()
