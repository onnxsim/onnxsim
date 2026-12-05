"""Check int8_retarget.py: compare its blobs with the compiler's own for the same convs, then run them on the NPU against a
numpy quantized reference (exact integer accumulation, requantization in double).

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python int8_verify.py [--held-out | --third] [--options] [--no-device]
Runs one inference at a time, under flock ~/cache/npu.lock, and stops at the first device error.
"""
import os
import sys
import tempfile

import decode_dpu as D
import int8_common as Q
import int8_retarget as R
import numpy as np
import verify_retarget as V


def main():
    device = "--no-device" not in sys.argv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_int8_")
    held_out, third = "--held-out" in sys.argv, "--third" in sys.argv
    convs, sizes, base = ((V.HELD_OUT_CONVS, V.HELD_OUT_SIZES, V.HELD_OUT_TEMPLATE_HW) if held_out else
                          (V.CONVS, V.SIZES, V.TEMPLATE_HW))
    if third:
        convs, sizes = V.THIRD_CONVS, V.THIRD_SIZES
    options = "--options" in sys.argv
    rng = np.random.default_rng(31 if third else 71 if held_out else 11)
    total = same = other = differ = refused = ran = good = equal_ref = ref_runs = 0
    worst, matched, elements = 0, 0.0, 0.0
    for cin, cout, k in convs:
        tq = Q.quant_params(np.random.default_rng(cin * 1000 + cout + k), cin, cout, k)
        template = Q.compile_qconv(work, "t_%d_%d_%d" % (cin, cout, k), cin, cout, *base, k, tq)
        for h, w in sizes:
            if (h, w) == base:
                continue
            total += 1
            label = "cin %d cout %d k %d -> %dx%d" % (cin, cout, k, h, w)
            stride, relu, new_q, used = 1, False, None, tq
            if options:
                stride, relu = int(rng.integers(1, 3)), bool(rng.integers(2))
                if rng.integers(4):  # new weights, scales and zero points
                    new_q = Q.quant_params(rng, cin, cout, k)
                    if rng.integers(2):
                        new_q["bias"] = np.rint(rng.standard_normal(cout) * 20 * new_q["y_scale"] /
                                                (new_q["x_scale"] * new_q["w_scale"])).astype(np.int32)
                    used = new_q
                label += " s%d%s%s%s" % (stride, " Q" if new_q else "", " B" if used["bias"] is not None else "",
                                         " relu" if relu else "")
            try:
                blob = R.retarget(template, h, w, layouts, stride, new_q, relu)
            except ValueError as e:
                refused += 1
                print("%-48s refused: %s" % (label, e), flush=True)
                continue
            ref_path = Q.compile_qconv(work, "r_%d_%d_%d_%d_%d" % (cin, cout, k, h, w), cin, cout, h, w, k, used, stride, relu)
            ref = open(ref_path, "rb").read()
            diff = V.differing_sections(blob, ref)
            same += not diff
            other += diff == V.OTHER_STRUCTURE
            differ += bool(diff) and diff != V.OTHER_STRUCTURE
            line = "%-48s %s" % (label, "identical to the compiler's" if not diff else
                                 "the compiler's has other sections" if diff == V.OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            if device:
                x = np.random.default_rng(h * 1000 + w).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
                got = Q.infer(work, blob, x)
                ran += 1
                if got is None:
                    print(line + " | DEVICE ERROR, stopping", flush=True)
                    sys.exit(1)
                expect = Q.numpy_qconv(x[0], used, stride, relu)
                steps, frac = Q.errors(got, expect)
                clipped = float(((expect <= 0) | (expect >= 255)).mean())
                worst = max(worst, steps)
                matched += frac * expect.size
                elements += expect.size
                good += steps <= 1 and frac > 0.999
                line += " | device: max %d step(s), %.5f equal (%.2f saturated)" % (steps, frac, clipped)
                if diff:  # the compiler's blob computes something to compare with, bit for bit
                    theirs = Q.infer(work, ref, x)
                    ref_runs += 1
                    equal = theirs is not None and np.array_equal(theirs, got)
                    equal_ref += equal
                    line += ", %s the compiled blob's output" % ("equals" if equal else "DIFFERS from")
            print(line, flush=True)
    print("cases %d: identical to the compiler's (perf.metrics aside) %d; compiler used other sections %d; values differ %d; "
          "refused %d" % (total, same, other, differ, refused))
    if device:
        print("device runs within 1 step and over 99.9%% equal to numpy: %d of %d; largest difference %d step(s); equal "
              "elements %.6f of %d; same output as the compiled blob where the blobs differ: %d of %d" % (
                  good, ran, worst, matched / elements, int(elements), equal_ref, ref_runs))


if __name__ == "__main__":
    main()
