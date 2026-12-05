"""Check int8_retarget.py at widths whose first task takes other forms: multiples of 16 above 64 and between, and widths
that are not multiples of 16. Each target uses a template (same channels) compiled at a size with as many first-task parts.
Compares with the compiler's blob; on the NPU, ours is checked against numpy and bit for bit against the compiler's.
A blob whose DPU sections differ from the compiler's in a same-structure case is not run (a wrong first task has hung the
NPU). Stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python int8_width_verify.py [--held-out]
    [--options] [--no-device]
"""
import os
import sys
import tempfile

import decode_dpu as D
import int8_common as Q
import int8_retarget as R
import numpy as np
import verify_retarget as V

TEMPLATE_SIZE = {1: (16, 16), 2: (16, 48), 3: (8, 112), 4: (8, 176)}
CONVS = [(16, 32, 3), (64, 32, 3), (32, 48, 1), (48, 16, 3)]
SIZES = [(56, 56), (28, 28), (16, 24), (16, 8), (30, 48), (16, 80), (32, 96), (16, 128), (16, 112), (32, 144), (16, 224),
         (16, 176), (24, 30), (15, 32)]
HELD_OUT_CONVS = [(32, 64, 3), (80, 32, 1), (16, 16, 5)]
HELD_OUT_SIZES = [(28, 56), (56, 28), (16, 40), (48, 20), (16, 33), (8, 48), (32, 80), (24, 160), (16, 192), (32, 112),
                  (16, 208), (56, 56)]


def main():
    device = "--no-device" not in sys.argv
    held, options = "--held-out" in sys.argv, "--options" in sys.argv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_width_")
    convs, sizes = (HELD_OUT_CONVS, HELD_OUT_SIZES) if held else (CONVS, SIZES)
    rng = np.random.default_rng(57 if held else 43)
    total = same = other = differ = refused = ran = good = equal = skipped = 0
    worst = 0
    for cin, cout, k in convs:
        tq = Q.quant_params(np.random.default_rng(cin * 1000 + cout + k), cin, cout, k)
        templates = {}
        for h, w in sizes:
            total += 1
            stride, relu, new_q, used = 1, False, None, tq
            if options:
                stride, relu = int(rng.integers(1, 3)), bool(rng.integers(2))
                if h % 2 or w % 2:
                    stride = 1
                if rng.integers(4):
                    new_q = Q.quant_params(rng, cin, cout, k)
                    if rng.integers(2):
                        new_q["bias"] = np.rint(rng.standard_normal(cout) * 20 * new_q["y_scale"] /
                                                (new_q["x_scale"] * new_q["w_scale"])).astype(np.int32)
                    used = new_q
            label = "cin %d cout %d k %d -> %dx%d s%d%s%s%s" % (cin, cout, k, h, w, stride, " Q" if new_q else "",
                    " B" if used["bias"] is not None else "", " relu" if relu else "")
            try:
                parts = len(R.first_task(h, w)[1])
                if parts not in templates:
                    templates[parts] = Q.compile_qconv(work, "t_%d_%d_%d_%d" % (cin, cout, k, parts), cin, cout,
                                                       *TEMPLATE_SIZE[parts], k, tq)
                blob = R.retarget(templates[parts], h, w, layouts, stride, new_q, relu)
            except ValueError as e:
                refused += 1
                print("%-46s refused: %s" % (label, e), flush=True)
                continue
            ref = open(Q.compile_qconv(work, "r%d" % total, cin, cout, h, w, k, used, stride, relu), "rb").read()
            diff = V.differing_sections(blob, ref)
            same += not diff
            other += diff == V.OTHER_STRUCTURE
            wrong = bool(diff) and diff != V.OTHER_STRUCTURE
            differ += wrong
            line = "%-46s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == V.OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            if device and wrong and any("dpu" in d for d in diff):
                skipped += 1
                line += " | not run"
            elif device:
                x = np.random.default_rng(h * 1000 + w).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
                got, theirs = Q.infer(work, blob, x), Q.infer(work, ref, x)
                if got is None or theirs is None:
                    print(line + " | DEVICE ERROR, stopping", flush=True)
                    sys.exit(1)
                expect = Q.numpy_qconv(x[0], used, stride, relu)
                steps, frac = Q.errors(got, expect)
                ran += 1
                good += steps <= 1 and frac > 0.999
                equal += np.array_equal(got, theirs)
                worst = max(worst, steps)
                line += " | max %d step(s), %.5f equal, %s the compiled blob's output" % (
                    steps, frac, "equals" if np.array_equal(got, theirs) else "DIFFERS from")
            print(line, flush=True)
    print("cases %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d" % (total, same, other, differ, refused))
    if device:
        print("device runs within 1 step and over 99.9%% equal to numpy: %d of %d; largest difference %d step(s); same output "
              "as the compiled blob: %d of %d; not run because DPU values differ: %d" % (good, ran, worst, equal, ran, skipped))


if __name__ == "__main__":
    main()
