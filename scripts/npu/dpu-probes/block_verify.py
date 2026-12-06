"""Check block_retarget.py: retarget compiler-made int8 identity blocks (compiled at 16x16) to other sizes and quantization,
compare with the compiler's blob for the same graph, and run on the NPU against a numpy reference and bit for bit against
the compiler's. Where the compiler's blob also has five tasks, every DPU field that is not about placement or ordering must
equal the compiler's or the blob is not run. Each inference holds ~/cache/npu.lock; stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python block_verify.py [--held-out]
    [--options] [--no-device]
"""
import os
import subprocess
import sys
import tempfile

import block_retarget as R
import chain_decode as C
import int8_common as Q
import nchain_verify as V
import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, numpy_helper, save
from verify_retarget import OTHER_STRUCTURE, differing_sections

KERNELS = (1, 3, 1)
BLOCKS = [(64, 16, 16, 64), (32, 16, 32, 32), (128, 32, 32, 128), (256, 64, 64, 256)]
SIZES = [(16, 32), (32, 32), (28, 28), (16, 24), (48, 16), (16, 48), (56, 56)]
HELD_OUT_BLOCKS = [(48, 32, 16, 48), (96, 48, 48, 96), (512, 128, 128, 512)]
HELD_OUT_SIZES = [(24, 16), (8, 32), (20, 20), (28, 28), (40, 24), (32, 48)]


def quantization(c, seed, bias=False):
    """Random quantization in the shape ResNet50's identity blocks have: (three conv dicts, block output scale)."""
    qs = V.quants(c, KERNELS, seed)
    qs[0]["x_zp"] = 0
    for i in (0, 1):  # Relu folded into zero point 0
        qs[i]["y_zp"], qs[i]["y_scale"] = 0, float(np.float32(qs[i]["y_scale"] / 2))
        qs[i + 1]["x_zp"], qs[i + 1]["x_scale"] = 0, qs[i]["y_scale"]
    rng = np.random.default_rng(seed + 7)
    qs[2]["y_scale"] = float(np.float32(qs[2]["y_scale"] * rng.uniform(0.6, 1.6)))
    qs[2]["y_zp"] = int(rng.integers(60, 190))
    out_scale = float(np.float32(max(qs[2]["y_scale"], qs[0]["x_scale"]) * rng.uniform(0.8, 1.8)))
    if bias:
        for i, q in enumerate(qs):
            q["bias"] = np.rint(rng.standard_normal(c[i + 1]) * 20 * q["y_scale"] / (q["x_scale"] * q["w_scale"])).astype(np.int32)
    return qs, out_scale


def compile_block(work, name, c, h, w, qs, out_scale):
    return compile_blocks(work, name, c, h, w, [(qs, out_scale)])


def compile_blocks(work, name, c, h, w, quants):
    """Compile the graph of identity blocks given as [(three conv quantization dicts, output scale)], one after another."""
    return compile_run(work, name, h, w, [dict(c=c, qs=qs, out_scale=s) for qs, s in quants])


def compile_run(work, name, h, w, specs):
    """Compile the graph of the residual blocks `specs` one after another: dicts of `c` (input, two inner and output
    channels), `qs`, `out_scale` and, for a block with a convolution shortcut, `short` and `stride` (of the middle conv and
    the shortcut)."""
    inits, nodes = [], []

    def const(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    def conv(n, t, q, cout, k, stride):
        nodes.append(helper.make_node("DequantizeLinear", [
            const("W" + n, q["weights"]), const("ws" + n, q["w_scale"].astype(np.float32)),
            const("wz" + n, np.zeros(cout, np.int8))], ["Wf" + n], axis=0))
        inputs = [t, "Wf" + n]
        if q["bias"] is not None:
            nodes.append(helper.make_node("DequantizeLinear", [
                const("B" + n, q["bias"].astype(np.int32)),
                const("bs" + n, (q["x_scale"] * q["w_scale"]).astype(np.float32)),
                const("bz" + n, np.zeros(cout, np.int32))], ["Bf" + n], axis=0))
            inputs.append("Bf" + n)
        nodes.append(helper.make_node("Conv", inputs, ["c" + n], pads=[k // 2] * 4, strides=[stride] * 2))
        ys, yz = const("ys" + n, np.float32(q["y_scale"])), const("yz" + n, np.uint8(q["y_zp"]))
        nodes.append(helper.make_node("QuantizeLinear", ["c" + n, ys, yz], ["q" + n]))
        nodes.append(helper.make_node("DequantizeLinear", ["q" + n, ys, yz], ["d" + n]))
        return "d" + n

    source, scale = "x", const("s", np.float32(specs[0]["qs"][0]["x_scale"]))
    zero = const("z", np.uint8(0))
    total = 1
    for j, spec in enumerate(specs):
        tag, c, short = "_%d" % j, spec["c"], spec.get("short")
        stride = spec.get("stride", 1)
        total *= stride
        nodes.append(helper.make_node("DequantizeLinear", [source, scale, zero], ["x0" + tag]))
        t = "x0" + tag
        for i, q in enumerate(spec["qs"]):
            t = conv("%d%s" % (i, tag), t, q, c[i + 1], KERNELS[i], stride if i == 1 else 1)
        other = "x0" + tag if short is None else conv("s" + tag, "x0" + tag, short, c[3], 1, stride)
        nodes.append(helper.make_node("Add", [t, other], ["a" + tag]))
        source, scale = "y" if j == len(specs) - 1 else "y" + tag, const("os" + tag, np.float32(spec["out_scale"]))
        nodes.append(helper.make_node("QuantizeLinear", ["a" + tag, scale, zero], [source]))
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, specs[0]["c"][0], h, w])],
                              [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, specs[-1]["c"][3], h // total,
                                                                                        w // total])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "U8", "-op", "U8"],
                   check=True, capture_output=True, cwd=work)
    return blob


def numpy_block(x, qs, out_scale):
    """The block's real output in output steps; each conv output rounded to uint8 as the graph says."""
    y = x
    for q in qs:
        y = np.clip(np.rint(Q.numpy_qconv(y, q)), 0, 255).astype(np.uint8)
    total = (y.astype(np.float64) - qs[2]["y_zp"]) * qs[2]["y_scale"] + x.astype(np.float64) * qs[0]["x_scale"]
    return total / out_scale


def stale_operands(blob, layouts, work):
    """Tasks that read an operand through the weight pointer (the first and the add) whose addresses for it disagree with
    each other. A retargeted blob once kept the template's tensor_start in the first task; field comparison could not see
    it, since addresses differ from the compiler's anyway."""
    path = os.path.join(work, "stale.blob")
    open(path, "wb").write(blob)
    dec = C.decode(path, layouts)
    first, last = (v for (s, i), v in sorted(dec.items()) if s.startswith("task.dpu.invariant") and i in (0, 4))
    variants = [v for (s, i), v in sorted(dec.items()) if s.startswith("task.dpu.variant") and i in (0, 4)]
    bad = []
    for name, inv, expect in (("first", first, variants[0]["weight_start.weight_start"] << 4), ("add", last, None)):
        start = inv["tensor_start.tensor_start"] << 4
        offsets = {inv["act_offset%d.act_offset%d" % (i, i)] for i in (1, 2, 3)}
        if offsets != {start} or (expect is not None and start != expect):
            bad.append("%s task: tensor_start 0x%x, act_offset1..3 %s" % (name, start, [hex(o) for o in offsets]))
    return bad


def main():
    device = "--no-device" not in sys.argv
    held = "--held-out" in sys.argv
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="block_")
    blocks, sizes = (HELD_OUT_BLOCKS, HELD_OUT_SIZES) if held else (BLOCKS, SIZES)
    rng = np.random.default_rng(307 if held else 293) if "--options" in sys.argv else None
    total = same = other = differ = refused = ran = good = equal = skipped = 0
    worst, matched, elements = 0, 0.0, 0.0
    for number, c in enumerate(blocks):
        tq, ts = quantization(c, 100 * number + 11)
        template = compile_block(work, "t%d" % number, c, 16, 16, tq, ts)
        for h, w in sizes:
            total += 1
            qs, out_scale = (None, None)
            if rng and rng.integers(4):
                qs, out_scale = quantization(c, int(rng.integers(1 << 30)), bool(rng.integers(2)))
            used, used_scale = (qs, out_scale) if qs else (tq, ts)
            label = "%s %dx%d%s%s" % ("-".join(map(str, c)), h, w, " Q" if qs else "",
                                      " B" if used[0]["bias"] is not None else "")
            try:
                blob = R.retarget(template, h, w, layouts, qs, out_scale)
            except ValueError as e:
                refused += 1
                print("%-36s refused: %s" % (label, str(e)[:170]), flush=True)
                continue
            ref = open(compile_block(work, "r%d" % total, c, h, w, used, used_scale), "rb").read()
            diff = differing_sections(blob, ref)
            same += not diff
            other += diff == OTHER_STRUCTURE
            differ += bool(diff) and diff != OTHER_STRUCTURE
            line = "%-36s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == OTHER_STRUCTURE else "values differ")
            unexplained = V.other_fields(blob, ref, layouts, work)
            comparable = unexplained != ["a different number of DPU tasks"]
            if comparable:
                # tensor_start is an address in the two tasks that read an operand through the weight pointer; the output layout
                # choice of a conv task is the one shown harmless on single convs (nchain_verify.LAYOUT_FIELDS)
                unexplained = [u for u in unexplained if "tensor_start" not in u
                               and not (u.split()[1] in "123" and u.split()[2] in V.LAYOUT_FIELDS)]
            if comparable and unexplained:
                skipped += 1
                print(line + " | DPU fields differ: %s | not run" % unexplained[:5], flush=True)
                continue
            line += "" if comparable else " (other task count: fields not comparable)"
            stale = stale_operands(blob, layouts, work)
            if stale:
                skipped += 1
                print(line + " | stale operand address: %s | not run" % stale, flush=True)
                continue
            if device:
                x = np.random.default_rng(h * 1000 + w).integers(0, 256, (1, c[0], h, w)).astype(np.uint8)
                got, theirs = Q.infer(work, blob, x), Q.infer(work, ref, x)
                if got is None or theirs is None:
                    print(line + " | DEVICE ERROR, stopping", flush=True)
                    sys.exit(1)
                expect = numpy_block(x[0], used, used_scale)
                steps, frac = Q.errors(got, expect)
                theirs_steps, theirs_frac = Q.errors(theirs, expect)
                ran += 1
                good += steps <= 1 and frac > 0.99
                equal += np.array_equal(got, theirs)
                worst = max(worst, steps)
                matched += frac * expect.size
                elements += expect.size
                line += " | numpy: max %d step(s), %.5f equal (compiler %d, %.5f), %s the compiled blob's output" % (
                    steps, frac, theirs_steps, theirs_frac, "equals" if np.array_equal(got, theirs) else "DIFFERS from")
            print(line, flush=True)
    print("cases %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d; not run for differing DPU fields or stale addresses %d" % (total, same, other, differ, refused, skipped))
    if device:
        print("device runs within 1 step and over 99%% equal to numpy: %d of %d; largest difference %d step(s); equal elements "
              "%.5f; same output as the compiled blob: %d of %d" % (good, ran, worst, matched / max(elements, 1), equal, ran))


if __name__ == "__main__":
    main()
