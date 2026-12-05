"""Check retargeted convs that use more than 1 MB of on-chip memory (up to retarget_conv.MAX_END): fp16 (retarget_conv.py)
and int8 (int8_retarget.py) single convs, in order of increasing memory use. Each is compared with the compiler's blob for
the same conv and run on the NPU against numpy; int8 outputs are also compared bit for bit with the compiler's. Stops at the
first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python cap_verify.py [--held-out] [--no-device]
"""
import os
import subprocess
import sys
import tempfile

import decode_dpu as D
import int8_common as Q
import int8_retarget as I
import numpy as np
import retarget_conv as T
import verify_retarget as V
from check_field_names import compile_conv

# (cin, cout, kernel, height, width, stride)
INT8 = [(128, 128, 3, 56, 56, 2), (256, 256, 3, 28, 28, 2), (64, 256, 1, 56, 56, 1), (512, 1024, 1, 28, 28, 2),
        (256, 64, 1, 56, 56, 1), (256, 128, 1, 56, 56, 1), (256, 512, 1, 56, 56, 2), (64, 64, 3, 112, 112, 1),
        (256, 512, 1, 28, 28, 1), (128, 128, 3, 56, 56, 1)]
FP16 = [(64, 64, 3, 56, 56, 1), (64, 256, 1, 28, 28, 1), (32, 64, 3, 112, 64, 1), (128, 128, 3, 32, 64, 1),
        (64, 128, 3, 64, 64, 1), (32, 32, 3, 112, 112, 1), (128, 64, 1, 56, 56, 1), (16, 64, 3, 112, 96, 1)]
HELD_INT8 = [(32, 64, 3, 112, 112, 2), (96, 192, 3, 48, 48, 1), (512, 512, 1, 28, 28, 1), (128, 256, 5, 28, 56, 1),
             (64, 128, 3, 56, 112, 2), (384, 64, 1, 56, 32, 1), (48, 96, 3, 96, 128, 1), (160, 320, 1, 56, 56, 2)]
HELD_FP16 = [(48, 96, 3, 56, 64, 1), (256, 256, 1, 32, 32, 1), (16, 128, 3, 80, 80, 1), (96, 96, 3, 48, 64, 2),
             (64, 32, 5, 64, 96, 1), (32, 64, 1, 128, 112, 1)]


def end_of(kind, c):
    return (I if kind == "int8" else T).placement(*c)["end"]


def main():
    device = "--no-device" not in sys.argv
    held = "--held-out" in sys.argv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_cap_")
    cases = [("int8", c) for c in (HELD_INT8 if held else INT8)] + [("fp16", c) for c in (HELD_FP16 if held else FP16)]
    total = same = other = differ = refused = ran = good = int8_ran = equal = 0
    reached = 0
    for n, (kind, c) in enumerate(sorted(cases, key=lambda x: end_of(*x))):
        cin, cout, k, h, w, stride = c
        label = "%s cin %d cout %d k %d %dx%d s%d end 0x%x" % (kind, *c, end_of(kind, c))
        total += 1
        try:
            if end_of(kind, c) > T.MAX_END:
                raise ValueError("needs on-chip memory up to 0x%x, past the bound" % end_of(kind, c))
            if kind == "int8":
                q = Q.quant_params(np.random.default_rng(n), cin, cout, k)
                parts = len(I.first_task(h, w)[1])
                size = {1: (16, 16), 2: (16, 48), 3: (8, 112), 4: (8, 176)}[parts]
                template = Q.compile_qconv(work, "t%d" % n, cin, cout, *size, k, q)
                blob = I.retarget(template, h, w, layouts, stride)
                ref = Q.compile_qconv(work, "r%d" % n, cin, cout, h, w, k, q, stride)
            else:
                weights = (np.random.default_rng(n).standard_normal((cout, cin, k, k)) / (k * np.sqrt(cin))).astype(np.float16)
                pads = (k // 2,) * 4
                template = compile_conv(work, "t%d" % n, cin, cout, 16, 16, k, k, pads, (1, 1), weights)[0]
                blob = T.retarget(template, h, w, layouts, stride)
                ref = compile_conv(work, "r%d" % n, cin, cout, h, w, k, k, pads, (stride, stride), weights)[0]
        except (ValueError, subprocess.CalledProcessError) as e:
            refused += 1
            print("%-52s refused: %s" % (label, str(e)[:200]), flush=True)
            continue
        ref = open(ref, "rb").read()
        diff = V.differing_sections(blob, ref)
        same += not diff
        other += diff == V.OTHER_STRUCTURE
        differ += bool(diff) and diff != V.OTHER_STRUCTURE
        line = "%-52s %s" % (label, "identical to the compiler's" if not diff else
                             "the compiler's has other sections" if diff == V.OTHER_STRUCTURE else "VALUES differ in %s" % diff)
        if device:
            if kind == "int8":
                x = np.random.default_rng(n).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
                got, theirs = Q.infer(work, blob, x), Q.infer(work, ref, x)
            else:
                x = (np.random.default_rng(n).standard_normal((1, cin, h, w)) / 2).astype(np.float16)
                got, theirs = V.infer(work, blob, x), V.infer(work, ref, x)
            if got is None or theirs is None:
                print(line + " | DEVICE ERROR, stopping", flush=True)
                sys.exit(1)
            ran += 1
            if kind == "int8":
                steps, frac = Q.errors(got, Q.numpy_qconv(x[0], q, stride))
                ok = steps <= 1 and frac > 0.999
                int8_ran += 1
                equal += np.array_equal(got, theirs)
                line += " | max %d step(s), %.5f equal, %s the compiled blob's output" % (
                    steps, frac, "equals" if np.array_equal(got, theirs) else "DIFFERS from")
            else:
                expect = V.numpy_conv(x[0].astype(np.float64), weights.astype(np.float64), stride)
                err = np.abs(got.reshape(expect.shape) - expect).max() / np.abs(expect).max()
                ok = bool(err < 5e-3)  # nan compares false
                line += " | err %.1e, %s the compiled blob's output" % (
                    err, "equals" if np.array_equal(got, theirs) else "differs from")
            good += ok
            if ok:
                reached = max(reached, end_of(kind, c))
            else:
                line += " | WRONG"
        print(line, flush=True)
    print("cases %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d" % (total, same, other, differ, refused))
    if device:
        print("device runs correct against numpy: %d of %d (highest correct end 0x%x); int8 equal to the compiled blob's "
              "output: %d of %d" % (good, ran, reached, equal, int8_ran))


if __name__ == "__main__":
    main()
