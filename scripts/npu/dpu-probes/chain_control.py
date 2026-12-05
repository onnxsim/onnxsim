"""Negative control for the one placement-dependent barrier edge: place the second weights over the input but drop the
second weight DMA's wait on B2 (mask and consumer count together, so no barrier is left waiting). The weight load then
races the reorder task that is still reading the input, and the output is expected to be wrong; with the wait it is right.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=... python chain_control.py
"""
import os
import tempfile

import chain_decode as C
import chain_retarget as R
import chain_verify as V
import numpy as np
from verify_retarget import numpy_conv

CASES = [((32, 16, 16), (3, 3), 64, 32), ((64, 16, 32), (3, 3), 48, 48), ((32, 64, 16), (3, 3), 64, 32), ((16, 32, 48), (3, 3), 64, 32)]
REPEAT = 5


def main():
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="chain_ctl_")
    for n, (c, k, h, w) in enumerate(CASES):
        weights = V.new_weights(c, k, 0)
        template = V.compile_chain(work, "t%d" % n, c, k, 16, 16, (1, 1), weights, (None, None), (False, False))
        sh = R.Shape(c, k, h, w, (1, 1))
        good = R.place(sh)
        assert good["wait"] and R.overlaps(good["wt2"], sh.size["wt2"], good["inp"], sh.size["inp"])
        x = np.random.default_rng(n).standard_normal((1, c[0], h, w)).astype(np.float16)
        expect = x[0].astype(np.float64)
        for i in (0, 1):
            expect = numpy_conv(expect, weights[i].astype(np.float64)).astype(np.float16).astype(np.float64)
        for label, wait in (("with the wait", 1), ("wait removed", 0)):
            check, R.check_placement = R.check_placement, (lambda *a: None) if not wait else R.check_placement
            blob = R.retarget(template, h, w, layouts, own=dict(good, wait=wait))
            R.check_placement = check
            outs = [V.infer(work, blob, x).reshape(expect.shape) for _ in range(REPEAT)]
            errs = [np.abs(o - expect).max() / np.abs(expect).max() for o in outs]  # nan if any output element is nan
            wrong = sum(not e < 5e-3 for e in errs)
            off = [np.mean(~(np.abs(o - expect) / np.abs(expect).max() < 5e-3)) for o in outs]
            print("%s k%s %dx%d, %-13s: wrong in %d of %d runs, wrong elements %.3f .. %.3f, non-finite %.3f .. %.3f, err %.1e .. %.1e" % (
                c, k, h, w, label, wrong, REPEAT, min(off), max(off), min(np.mean(~np.isfinite(o)) for o in outs),
                max(np.mean(~np.isfinite(o)) for o in outs), min(errs), max(errs)), flush=True)


if __name__ == "__main__":
    main()
