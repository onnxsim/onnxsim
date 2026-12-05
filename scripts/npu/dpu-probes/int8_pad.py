"""Run int8 convs whose height times width is not a multiple of 16 (14x14, 7x7, ...), which int8_retarget.py refuses and
for which the compiler builds other task structures: pad the input on the host to a shape the retargeter does handle and
crop the output. The padding holds the input zero point, which is a real zero, the same as the conv's own padding, so the
kept outputs are those of the unpadded conv.

Check: each case against a numpy quantized reference and bit for bit against the compiler's blob for the unpadded conv; the
retargeted blob is also compared with the compiler's blob for the padded shape, and is not run if DPU values differ in a
same-structure case. Stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python int8_pad.py [--held-out] [--no-device]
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
CONVS = [(16, 32, 3), (64, 32, 1), (256, 64, 1), (128, 128, 3), (1024, 256, 1)]
SIZES = [(14, 14, 1), (7, 7, 1), (14, 14, 2), (9, 10, 1), (5, 23, 1), (6, 6, 2), (14, 7, 1), (10, 42, 2)]
HELD_OUT_CONVS = [(32, 64, 3), (512, 128, 1), (48, 16, 5), (256, 256, 3), (2048, 512, 1)]
HELD_OUT_SIZES = [(14, 14, 1), (7, 7, 1), (14, 14, 2), (11, 13, 1), (3, 5, 1), (22, 30, 2), (7, 18, 1)]


def padded_shape(h, w, stride):
    """For a stride that divides h and w: the (height, width) to retarget to, the same height and the next width whose output
    width is a multiple of 16. (At narrower stride-2 outputs the compiler picks another output layout, not worked out.)"""
    return h, -(-w // (16 * stride)) * 16 * stride


def pad(x, h, w, zero_point):
    """x (n, c, h0, w0) uint8 in the top left of (n, c, h, w) filled with the zero point."""
    out = np.full((x.shape[0], x.shape[1], h, w), zero_point, np.uint8)
    out[:, :, :x.shape[2], :x.shape[3]] = x
    return out


def crop(y, h, w, stride):
    """The outputs an unpadded (h, w) input has, for a stride that divides h and w."""
    return y[:, :, :h // stride, :w // stride]


def main():
    device = "--no-device" not in sys.argv
    held = "--held-out" in sys.argv
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_pad_")
    convs, sizes = (HELD_OUT_CONVS, HELD_OUT_SIZES) if held else (CONVS, SIZES)
    rng = np.random.default_rng(91 if held else 83)
    total = same = other = differ = refused = ran = good = equal = skipped = 0
    for cin, cout, k in convs:
        templates = {}
        for h, w, stride in sizes:
            total += 1
            q = Q.quant_params(rng, cin, cout, k)
            relu = bool(rng.integers(2))
            ph, pw = padded_shape(h, w, stride)
            label = "cin %d cout %d k %d %dx%d s%d%s (as %dx%d)" % (cin, cout, k, h, w, stride, " relu" if relu else "", ph, pw)
            try:
                parts = len(R.first_task(ph, pw)[1])
                if parts not in templates:
                    templates[parts] = (Q.compile_qconv(work, "t_%d_%d_%d_%d" % (cin, cout, k, parts), cin, cout,
                                                        *TEMPLATE_SIZE[parts], k, q), q)
                blob = R.retarget(templates[parts][0], ph, pw, layouts, stride, q, relu)
            except ValueError as e:
                refused += 1
                print("%-56s refused: %s" % (label, str(e)[:150]), flush=True)
                continue
            ref = open(Q.compile_qconv(work, "p%d" % total, cin, cout, ph, pw, k, q, stride, relu), "rb").read()
            diff = V.differing_sections(blob, ref)
            same += not diff
            other += diff == V.OTHER_STRUCTURE
            wrong = bool(diff) and diff != V.OTHER_STRUCTURE
            differ += wrong
            line = "%-56s %s" % (label, "identical at the padded shape" if not diff else
                                 "the compiler's has other sections" if diff == V.OTHER_STRUCTURE else "VALUES differ in %s" % diff)
            if device and wrong and any("dpu" in d for d in diff):
                skipped += 1
                line += " | not run"
            elif device:
                x = np.random.default_rng(total).integers(0, 256, (1, cin, h, w)).astype(np.uint8)
                got = Q.infer(work, blob, pad(x, ph, pw, q["x_zp"]))
                exact = Q.compile_qconv(work, "e%d" % total, cin, cout, h, w, k, q, stride, relu)
                theirs = Q.infer(work, open(exact, "rb").read(), x)
                if theirs is None:
                    got = None
                if got is None:
                    print(line + " | DEVICE ERROR, stopping", flush=True)
                    sys.exit(1)
                kept = crop(got.reshape(1, cout, ph // stride, pw // stride), h, w, stride)
                expect = Q.numpy_qconv(x[0], q, stride, relu)
                steps, frac = Q.errors(kept, expect)
                ran += 1
                good += steps <= 1 and frac > 0.999
                line += " | max %d step(s), %.5f equal" % (steps, frac)
                match = np.array_equal(kept.ravel(), theirs)
                equal += match
                line += ", %s the compiler's unpadded output" % ("equals" if match else "DIFFERS from")
            print(line, flush=True)
    print("cases %d: identical at the padded shape %d; compiler used other sections %d; values differ %d; refused %d" % (
        total, same, other, differ, refused))
    if device:
        print("device runs within 1 step and over 99.9%% equal to numpy: %d of %d; equal to the compiler's blob for the unpadded "
              "conv: %d; not run because DPU values differ: %d" % (good, ran, equal, skipped))


if __name__ == "__main__":
    main()
