"""Check retarget_conv.py: compare its blobs with the compiler's own for the same shapes, then run them on the NPU against
numpy. Templates are compiled at 16x16, or at 32x16 for the held-out set. A template the compiler has already split into
several transfers is refused (it did so for some of these convs at 32x48).

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python verify_retarget.py [--held-out | --third] [--options] [--rich-templates] [--no-device]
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
# a third set, added after the input-extent rule (it was wrong for 1x1 with stride 2): run it with --options
THIRD_CONVS = [(48, 32, 1), (32, 64, 1), (16, 48, 7), (64, 16, 3), (16, 80, 1)]
THIRD_SIZES = [(32, 32), (48, 16), (16, 48), (32, 96), (64, 16), (48, 32)]
SKIP = {"perf.metrics"}  # compiler estimates, not rewritten
NOBITS = ("io.", "buffer.CMX_NN", "buffer.DDR", "program.metadata.cmx")  # no bytes in the file


OTHER_STRUCTURE = "other structure"


def differing_sections(a, b):
    """Names of the file regions in which two blobs differ, leaving out SKIP. OTHER_STRUCTURE if the two do not have the same
    sections with the same sizes in the file."""
    def layout(blob):
        return {n: s for n, (_, s) in D.elf_sections(blob).items() if n and not n.startswith(NOBITS)}

    if len(a) != len(b) or layout(a) != layout(b):
        return OTHER_STRUCTURE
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


def numpy_conv(x, w, stride=1, bias=None, relu=False):
    cout, cin, k, _ = w.shape
    h, wd = x.shape[1:]
    ho, wo = h // stride, wd // stride
    xp = np.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)))
    out = np.zeros((cout, ho, wo))
    for i in range(k):
        for j in range(k):
            out += np.einsum("oc,chw->ohw", w[:, :, i, j], xp[:, i:i + stride * ho:stride, j:j + stride * wo:stride])
    if bias is not None:
        out += bias[:, None, None]
    return np.maximum(out, 0) if relu else out


def options(rng, cin, cout, k):
    """A random choice of stride, bias, Relu and new weights."""
    stride = int(rng.integers(1, 3))
    weights = (rng.standard_normal((cout, cin, k, k)) * 0.3).astype(np.float16) if rng.integers(2) else None
    bias = (rng.standard_normal(cout) * 2).astype(np.float16) if rng.integers(2) else None
    return stride, weights, bias, bool(rng.integers(2))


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
    third = "--third" in sys.argv
    convs, sizes, base = (HELD_OUT_CONVS, HELD_OUT_SIZES, HELD_OUT_TEMPLATE_HW) if held_out else (CONVS, SIZES, TEMPLATE_HW)
    if third:
        convs, sizes = THIRD_CONVS, THIRD_SIZES
    # --options adds a random stride, bias, Relu and new weights to every case (a different draw for the held-out set)
    rng = np.random.default_rng(2024 if third else 99 if held_out else 5) if "--options" in sys.argv else None
    total = same = other = ran = good = 0
    for cin, cout, k in convs:
        pads = (k // 2,) * 4
        # the same weights as compile_conv puts into every size of this conv
        weights = np.random.default_rng(0).standard_normal((cout, cin, k, k)).astype(np.float16).astype(np.float64)
        t_stride, t_weights, t_bias, t_relu = 1, None, None, False
        if "--rich-templates" in sys.argv:  # templates that already have a random stride, bias, Relu and other weights
            t_stride, t_weights, t_bias, t_relu = options(np.random.default_rng(cin * 1000 + cout + k), cin, cout, k)
            if t_weights is not None:
                weights = t_weights.astype(np.float64)
            print("template cin %d cout %d k %d: s%d%s%s%s" % (cin, cout, k, t_stride, " W" if t_weights is not None else "",
                  " B" if t_bias is not None else "", " relu" if t_relu else ""), flush=True)
        template = compile_conv(work, "t_%d_%d_%d" % (cin, cout, k), cin, cout, *base, k, k, pads, (t_stride, t_stride),
                                t_weights, t_bias, t_relu)[0]
        for h, w in sizes:
            if (h, w) == base:
                continue
            label = "cin %d cout %d k %d -> %dx%d" % (cin, cout, k, h, w)
            total += 1
            stride, new_w, bias, relu = options(rng, cin, cout, k) if rng else (1, None, None, False)
            if rng:
                label += " s%d%s%s%s" % (stride, " W" if new_w is not None else "", " B" if bias is not None else "",
                                         " relu" if relu else "")
            used = weights if new_w is None else new_w.astype(np.float64)
            try:
                blob = T.retarget(template, h, w, layouts, stride, new_w, bias, relu)
            except ValueError as e:
                print("%-46s refused: %s" % (label, e), flush=True)
                continue
            ref = compile_conv(work, "r_%d_%d_%d_%d_%d" % (cin, cout, k, h, w), cin, cout, h, w, k, k, pads, (stride, stride),
                               used, bias, relu)[0]
            diff = differing_sections(blob, open(ref, "rb").read())
            same += not diff
            other += diff == OTHER_STRUCTURE
            line = "%-46s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            if device:
                x = np.random.default_rng(h * 1000 + w).standard_normal((1, cin, h, w)).astype(np.float16)
                got = infer(work, blob, x)
                ran += 1
                if got is None:
                    line += " | device error"
                else:
                    expect = numpy_conv(x[0].astype(np.float64), used, stride,
                                        None if bias is None else bias.astype(np.float64), relu)
                    rel = np.abs(got.reshape(expect.shape) - expect).max() / np.abs(expect).max()
                    good += rel < 2e-3
                    line += " | device max err / ref max %.1e" % rel
            print(line, flush=True)
    refused = total - same - other
    print("blobs identical to the compiler's (perf.metrics aside): %d of %d; compiler used other sections: %d; "
          "other (refused or values differ): %d" % (same, total, other, refused))
    if device:
        print("device runs within 2e-3 of numpy: %d of %d" % (good, ran))


if __name__ == "__main__":
    main()
