"""Check retarget_conv.py: compare its blobs with the compiler's own for the same shapes, then run them on the NPU against
numpy. Templates are compiled at 16x16, or at 32x16 for the held-out set. A template the compiler has already split into
several transfers is refused (it did so for some of these convs at 32x48).

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python verify_retarget.py [--held-out] [--no-device]
Needs compile_tool and infer_tool (OPENVINO_BIN), numpy and onnx. Runs one inference at a time.
"""
import os
import subprocess
import sys
import tempfile

import decode_dpu as D
import numpy as np
import retarget_conv as T
from check_field_names import OV, compile_conv

CONVS = [(16, 32, 3), (32, 32, 3), (16, 64, 1), (64, 48, 5), (48, 16, 3), (16, 32, 1), (32, 96, 3)]  # cin, cout, kernel
SIZES = [(32, 16), (16, 32), (32, 48), (48, 64), (64, 32), (16, 64), (80, 48)]  # height, width
TEMPLATE_HW = (16, 16)
# a second set, not used while writing the rules: other convs, other sizes, and a template that is not 16x16
HELD_OUT_CONVS = [(80, 64, 3), (16, 16, 3), (96, 32, 1), (32, 48, 5), (48, 80, 3), (128, 64, 1)]
HELD_OUT_SIZES = [(16, 16), (48, 48), (32, 64), (96, 32), (16, 96), (64, 48)]
HELD_OUT_TEMPLATE_HW = (32, 16)
SKIP = {"perf.metrics"}  # compiler estimates, not rewritten
NOBITS = ("io.", "buffer.CMX_NN", "buffer.DDR", "program.metadata.cmx")  # no bytes in the file


def differing_sections(a, b):
    """Names of the file regions in which two blobs differ, leaving out SKIP."""
    if len(a) != len(b):
        return ["file length %d vs %d" % (len(a), len(b))]
    spans = {n: (o, s) for n, (o, s) in D.elf_sections(b).items() if n and s and not n.startswith(NOBITS)}
    masked_a, masked_b = bytearray(a), bytearray(b)
    out = []
    for name, (o, s) in spans.items():
        if name not in SKIP and a[o:o + s] != b[o:o + s]:
            out.append(name)
        masked_a[o:o + s] = masked_b[o:o + s] = bytes(s)
    if masked_a != masked_b:
        out.append("ELF headers")
    return out


def numpy_conv(x, w):
    cout, cin, k, _ = w.shape
    h, wd = x.shape[1:]
    xp = np.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)))
    out = np.zeros((cout, h, wd))
    for i in range(k):
        for j in range(k):
            out += np.einsum("oc,chw->ohw", w[:, :, i, j], xp[:, i:i + h, j:j + wd])
    return out


def infer(work, blob, x):
    out = tempfile.mkdtemp(dir=work)
    x.tofile(os.path.join(out, "in.bin"))
    open(os.path.join(out, "p.blob"), "wb").write(blob)
    res = os.path.join(out, "res")
    os.mkdir(res)
    r = subprocess.run([os.path.join(OV, "infer_tool"), "-m", os.path.join(out, "p.blob"), "-d", "NPU", "-i",
                        os.path.join(out, "in.bin"), "-o", res], capture_output=True, text=True, timeout=120, cwd=out)
    if r.returncode != 0 or not os.listdir(res):
        return None
    return np.fromfile(os.path.join(res, os.listdir(res)[0]), np.float16).astype(np.float64)


def main():
    device = "--no-device" not in sys.argv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_retarget_")
    held_out = "--held-out" in sys.argv
    convs, sizes, base = (HELD_OUT_CONVS, HELD_OUT_SIZES, HELD_OUT_TEMPLATE_HW) if held_out else (CONVS, SIZES, TEMPLATE_HW)
    total = same = ran = good = 0
    for cin, cout, k in convs:
        pads = (k // 2,) * 4
        template = compile_conv(work, "t_%d_%d_%d" % (cin, cout, k), cin, cout, *base, k, k, pads, (1, 1))[0]
        # the same weights as compile_conv puts into every size of this conv
        weights = np.random.default_rng(0).standard_normal((cout, cin, k, k)).astype(np.float16).astype(np.float64)
        for h, w in sizes:
            if (h, w) == base:
                continue
            label = "cin %d cout %d k %d -> %dx%d" % (cin, cout, k, h, w)
            total += 1
            try:
                blob = T.retarget(template, h, w, layouts)
            except ValueError as e:
                print("%-34s refused: %s" % (label, e), flush=True)
                continue
            ref = compile_conv(work, "r_%d_%d_%d_%d_%d" % (cin, cout, k, h, w), cin, cout, h, w, k, k, pads, (1, 1))[0]
            diff = differing_sections(blob, open(ref, "rb").read())
            same += not diff
            line = "%-34s %s" % (label, "identical to the compiler's" if not diff else "differs in %s" % diff)
            if device:
                x = np.random.default_rng(h * 1000 + w).standard_normal((1, cin, h, w)).astype(np.float16)
                got = infer(work, blob, x)
                ran += 1
                if got is None:
                    line += " | device error"
                else:
                    expect = numpy_conv(x[0].astype(np.float64), weights)
                    rel = np.abs(got.reshape(expect.shape) - expect).max() / np.abs(expect).max()
                    good += rel < 2e-3
                    line += " | device max err / ref max %.1e" % rel
            print(line, flush=True)
    print("blobs identical to the compiler's (perf.metrics aside): %d of %d" % (same, total))
    if device:
        print("device runs within 2e-3 of numpy: %d of %d" % (good, ran))


if __name__ == "__main__":
    main()
