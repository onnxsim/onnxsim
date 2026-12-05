"""Check add_retarget.py: compare its blobs with the compiler's own for the same shapes, then run them on the NPU against
numpy. Each run uses one template (with Relu if --relu-template).

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python add_verify.py [--held-out | --bounds]
    [--relu-template] [--no-device]
Needs compile_tool and infer_tool (OPENVINO_BIN), numpy and onnx. Each device run holds ~/cache/npu.lock.
"""
import os
import subprocess
import sys
import tempfile

import add_retarget as A
import decode_dpu as D
import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, save
from verify_retarget import OTHER_STRUCTURE, differing_sections

TEMPLATE = (64, 16, 16)  # channels, height, width
# ResNet50's residual adds are (256, 56, 56), (512, 28, 28), (1024, 14, 14) and (2048, 7, 7)
SHAPES = [(256, 56, 56), (512, 28, 28), (1024, 14, 14), (2048, 7, 7), (64, 56, 56), (64, 32, 48), (32, 16, 16), (128, 16, 16),
          (64, 17, 19), (24, 16, 32), (64, 32, 8), (100, 16, 16), (16, 17, 23), (32, 5, 5), (16, 1, 1), (512, 1, 1),
          (128, 28, 28), (96, 4, 4)]
HELD_OUT_TEMPLATE = (32, 24, 10)  # takes the other view (width not a multiple of 16)
HELD_OUT = [(48, 40, 16), (80, 13, 11), (8, 64, 64), (7, 9, 48), (160, 21, 33), (320, 14, 14), (64, 64, 64), (64, 64, 68),
            (256, 28, 28), (2048, 14, 14), (128, 56, 56), (112, 112, 16), (64, 56, 112), (16, 224, 224), (3, 5, 48),
            (1024, 7, 7), (192, 35, 35), (40, 16, 17)]


# around the on-chip limits: where the output stops getting its own buffer, and where the compiler splits the task
BOUNDS = [(64, 64, 80), (64, 64, 84), (64, 64, 96), (64, 100, 64), (64, 64, 110), (64, 64, 121), (64, 64, 122)]


def compile_add(work, name, c, h, w, relu):
    nodes = [helper.make_node("Add", ["a", "b"], ["s" if relu else "y"])]
    if relu:
        nodes.append(helper.make_node("Relu", ["s"], ["y"]))
    vi = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT16, [1, c, h, w])  # noqa: E731
    model = helper.make_model(helper.make_graph(nodes, "g", [vi("a"), vi("b")], [vi("y")]),
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "FP16", "-op", "FP16"],
                   check=True, capture_output=True, cwd=work)
    return blob


def dpu_diff(work, mine, ref, layouts):
    """The DPU descriptor fields, barrier and task-linking ones left out, in which two blobs differ."""
    out = []
    for blob in (mine, ref):
        path = os.path.join(work, "d.blob")
        open(path, "wb").write(blob)
        out.append(D.decode(path, layouts))
    a, b = out
    if set(a) != set(b):
        return "number of DPU tasks"
    return ", ".join(sorted({f for k in a for f in a[k] if a[k][f] != b[k][f] and "barrier" not in f}))


def infer(work, blob, a, b):
    out = tempfile.mkdtemp(dir=work)
    a.tofile(os.path.join(out, "a.bin"))
    b.tofile(os.path.join(out, "b.bin"))
    open(os.path.join(out, "p.blob"), "wb").write(blob)
    res = os.path.join(out, "res")
    os.mkdir(res)
    inputs = "%s,%s" % (os.path.join(out, "a.bin"), os.path.join(out, "b.bin"))  # in model input order
    r = subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), os.path.join(OV, "infer_tool"), "-m",
                        os.path.join(out, "p.blob"), "-d", "NPU", "-i", inputs, "-o", res],
                       capture_output=True, text=True, timeout=600, cwd=out)
    if r.returncode != 0 or not os.listdir(res):
        print(r.stdout[-500:], r.stderr[-500:])
        return None
    return np.fromfile(os.path.join(res, os.listdir(res)[0]), np.float16)


def main():
    device = "--no-device" not in sys.argv
    held_out = "--held-out" in sys.argv
    relu_template = "--relu-template" in sys.argv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_add_")
    base, shapes = (HELD_OUT_TEMPLATE, HELD_OUT) if held_out else (TEMPLATE, SHAPES)
    if "--bounds" in sys.argv:
        shapes = BOUNDS
    template = compile_add(work, "t", *base, relu_template)
    total = same = other = refused = ran = exact = 0
    for c, h, w in shapes:
        for relu in (False, True):
            label = "%d x %d x %d%s" % (c, h, w, " relu" if relu else "")
            total += 1
            try:
                blob = A.retarget(template, c, h, w, layouts, relu)
            except ValueError as e:
                refused += 1
                print("%-24s refused: %s" % (label, e), flush=True)
                continue
            ref = open(compile_add(work, "r_%d_%d_%d_%d" % (c, h, w, relu), c, h, w, relu), "rb").read()
            diff = differing_sections(blob, ref)
            same += not diff
            other += diff == OTHER_STRUCTURE
            line = "%-24s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            if diff == OTHER_STRUCTURE:
                line += " (DPU fields that differ: %s)" % (dpu_diff(work, blob, ref, layouts) or "none")
            if device:
                rng = np.random.default_rng(c * 1000003 + h * 1009 + w + relu)
                a, b = ((rng.standard_normal((1, c, h, w)) * 3).astype(np.float16) for _ in range(2))
                got = infer(work, blob, a, b)
                ran += 1
                expect = a.astype(np.float32) + b.astype(np.float32)
                expect = (np.maximum(expect, 0) if relu else expect).astype(np.float16).ravel()
                if got is None or got.size != expect.size:
                    line += " | device error"
                else:
                    wrong = int((got != expect).sum())  # -0.0 == 0.0 counts as equal
                    exact += wrong == 0
                    line += " | device: %d of %d values differ from numpy" % (wrong, expect.size)
                    if wrong:
                        line += " (max abs err %.3g)" % np.abs(got.astype(np.float64) - expect).max()
                print(line, flush=True)
                if got is None:
                    sys.exit("device error: stopping")
            else:
                print(line, flush=True)
    print("shapes %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d" % (total, same, other, total - same - other - refused, refused))
    if device:
        print("device runs equal to numpy's fp16 result: %d of %d" % (exact, ran))


if __name__ == "__main__":
    main()
