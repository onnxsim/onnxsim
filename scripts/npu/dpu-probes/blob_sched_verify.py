"""Run the blobs of our own scheduler (blob_sched.py) on the NPU: N identity blocks in one program, with random int8
quantization chained from block to block, against numpy and bit for bit against the compiler's one-block blobs launched
one after another. A health run (the compiler's own blob) goes first and after any failure. Each inference holds
~/cache/npu.lock; stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python blob_sched_verify.py [--blocks 1 2]
    [--held-out] [--no-device] [--cases N...] [--positions BLOB...]
"""
import argparse
import os
import sys
import tempfile

import barrier_check
import blob_sched as sched
import block_verify as B
import chain_decode as C
import int8_common as Q
import nchain_verify as V
import numpy as np

CASES = [((64, 16, 16, 64), (16, 16)), ((64, 16, 16, 64), (28, 28)), ((32, 16, 32, 32), (32, 32)),
         ((128, 32, 32, 128), (16, 48)), ((256, 64, 64, 256), (28, 28)), ((256, 64, 64, 256), (56, 56))]
HELD_OUT = [((48, 32, 16, 48), (24, 16)), ((96, 48, 48, 96), (40, 24)), ((512, 128, 128, 512), (28, 28)),
            ((256, 64, 64, 256), (20, 20)), ((64, 16, 16, 64), (32, 48)), ((128, 32, 32, 128), (8, 32))]


def chained(c, n, seed):
    """Quantization of n blocks, each reading what the one before writes: every scale of a later block is multiplied by the
    ratio that makes its input scale the earlier block's output scale. So that scales do not run away over many blocks, each
    block's output scale is first brought near its input scale, the last conv's weight scales moving with it so that the
    conv's multipliers stay."""
    out = []
    for j in range(n):
        qs, out_scale = B.quantization(c, seed + 31 * j, bool(j % 2))
        rng = np.random.default_rng(seed + 31 * j + 5)
        g = qs[0]["x_scale"] * rng.uniform(0.6, 1.6) / qs[2]["y_scale"]
        qs[2]["y_scale"] = float(np.float32(qs[2]["y_scale"] * g))
        qs[2]["w_scale"] = (qs[2]["w_scale"] * g).astype(np.float32)
        out_scale = float(np.float32(max(qs[2]["y_scale"], qs[0]["x_scale"]) * rng.uniform(0.85, 1.3)))
        if out:
            r = out[-1][1] / qs[0]["x_scale"]
            for q in qs:
                q["x_scale"] = float(np.float32(q["x_scale"] * r))
                q["y_scale"] = float(np.float32(q["y_scale"] * r))
            qs[0]["x_scale"] = out[-1][1]
            for i in (1, 2):
                qs[i]["x_scale"] = qs[i - 1]["y_scale"]
            out_scale = float(np.float32(out_scale * r))
        out.append((qs, out_scale))
    # chaining multiplies the scales up. The compiler narrows a quantization whose real range leaves fp16's (65504) and then
    # computes something else, so shrink every activation scale by one common factor, which changes no multiplier
    largest = max(max(max(q["x_scale"], q["y_scale"]) for q in qs) for qs, _ in out)
    factor = min(1.0, 100 / max([largest] + [s for _, s in out]))
    for j, (qs, out_scale) in enumerate(out):
        for q in qs:
            q["x_scale"], q["y_scale"] = float(np.float32(q["x_scale"] * factor)), float(np.float32(q["y_scale"] * factor))
        out[j] = (qs, float(np.float32(out_scale * factor)))
    return out


def check_positions(paths, layouts, quiet=False):
    """blob_sched.position() on every task of compiler blobs holding a linear sequence of tasks must change nothing."""
    regs, bad = sched.Registers(layouts), 0
    for path in paths:
        elf = sched.Elf(open(path, "rb").read())
        inv, var = elf.section(sched.INV + ".0.0"), elf.section(sched.VAR + ".0.0")
        n = len(var) // sched.VAR_BYTES
        wrong = []
        for task in range(n):
            a = inv[task * sched.INV_BYTES:(task + 1) * sched.INV_BYTES]
            b = var[task * sched.VAR_BYTES:(task + 1) * sched.VAR_BYTES]
            x, y = bytearray(a), bytearray(b)
            sched.position(regs, x, y, task, n)
            wrong += ["task %d %s byte 0x%x" % (task, kind, i) for kind, old, new in (("invariant", a, x), ("variant", b, y))
                      for i in range(len(old)) if old[i] != new[i]]
        bad += bool(wrong)
        if not quiet:
            print("%s: %d tasks, %s" % (os.path.basename(path), n, "positions as the compiler's" if not wrong else wrong[:6]))
    return bad


def task_count(path):
    return len(sched.Elf(open(path, "rb").read()).section(sched.VAR + ".0.0")) // sched.VAR_BYTES


def differing_fields(ours, theirs, layouts, work):
    """DPU fields of a chained program that differ from the compiler's and are not about placement or ordering. As for one
    block, tensor_start is an address, and the output layout choice of a conv task is the one shown harmless on single convs
    (nchain_verify.LAYOUT_FIELDS)."""
    return [u for u in V.other_fields(ours, theirs, layouts, work)
            if "tensor_start" not in u and u.split()[2] not in V.LAYOUT_FIELDS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--cases", type=int, nargs="+", help="only these case numbers")
    ap.add_argument("--layout", choices=("chained", "separate"), help="force blob_sched's way of joining blocks")
    ap.add_argument("--positions", nargs="+", metavar="BLOB", help="only check blob_sched.position() against compiler blobs")
    args = ap.parse_args()
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    if args.positions:
        sys.exit(check_positions(args.positions, layouts))
    work = tempfile.mkdtemp(prefix="sched_")
    cases = HELD_OUT if args.held_out else CASES
    templates, ran, good, equal, refused, compared = {}, 0, 0, 0, 0, 0
    for n in args.blocks:
        for number, (c, (h, w)) in enumerate(cases):
            if args.cases is not None and number not in args.cases:
                continue
            label = "%d x %s %dx%d" % (n, "-".join(map(str, c)), h, w)
            quants = chained(c, n, 1000 * number + (7 if args.held_out else 3))
            if c not in templates:
                tq, ts = B.quantization(c, 5)
                templates[c] = B.compile_block(work, "t%d" % len(templates), c, 16, 16, tq, ts)
            try:
                blob = sched.blocks(templates[c], h, w, layouts, quants, layout=args.layout)
            except ValueError as e:
                refused += 1
                print("%-34s refused: %s" % (label, e), flush=True)
                continue
            # nothing goes to the device that fails the host checks
            checked = os.path.join(work, "ours%d_%d.blob" % (n, number))
            open(checked, "wb").write(blob)
            wrong = barrier_check.check(checked, layouts) + ["positions"] * bool(check_positions([checked], layouts, quiet=True))
            if wrong:
                sys.exit("%s: fails the host checks, not run: %s" % (label, wrong[:4]))
            chain = n > 1 and task_count(checked) == 4 * n + 1  # one block has 4 n + 1 = 5 tasks either way
            label += " chained" if chain else ""
            compiled = None
            if n > 1:  # the compiler's own single blob of the same blocks, also to compare DPU fields with
                compiled = B.compile_blocks(work, "a%d_%d" % (n, number), c, h, w, quants)
                if chain and task_count(compiled) == 4 * n + 1:
                    compared += 1
                    unexplained = differing_fields(blob, open(compiled, "rb").read(), layouts, work)
                    if unexplained:
                        sys.exit("%s: DPU fields differ from the compiler's, not run: %s" % (label, unexplained[:6]))
            reuses = task_count(checked) + 1 >= sched.PHYSICAL_BARRIERS  # barriers waited for are used again
            if args.no_device and reuses:  # and the check does notice a program whose barrier reuse is unsafe
                open(checked, "wb").write(sched.blocks(templates[c], h, w, layouts, quants, relays=False, layout=args.layout))
                assert barrier_check.check(checked, layouts), "barrier_check passes a program without relays"
            if args.no_device:
                print("%-34s built, %d bytes, passes the host checks%s" % (
                    label, len(blob), "; without relays it does not" if reuses else ""), flush=True)
                continue
            theirs = [open(B.compile_block(work, "r%d_%d_%d" % (n, number, j), c, h, w, *quants[j]), "rb").read()
                      for j in range(n)]
            x = np.random.default_rng(h * 1000 + w + n).integers(0, 256, (1, c[0], h, w)).astype(np.uint8)
            separate, expect = x, x[0]
            for j in range(n):
                separate = Q.infer(work, theirs[j], separate)
                if separate is None:
                    sys.exit(label + ": DEVICE ERROR in the compiler's blob, stopping")
                separate = separate.reshape(x.shape)
                real = B.numpy_block(expect, *quants[j])
                expect = np.clip(np.rint(real), 0, 255).astype(np.uint8)
            got = Q.infer(work, blob, x)
            if got is None:
                sys.exit(label + ": DEVICE ERROR in our blob, stopping")
            got = got.reshape(x.shape)
            steps, frac = Q.errors(got, real)
            same = np.array_equal(got, separate)
            others = ["compiler in turn: numpy max %d step(s), %.5f equal" % Q.errors(separate, real)]
            if n > 1:  # and the compiler's own single blob of the same blocks
                whole = Q.infer(work, open(compiled, "rb").read(), x)
                if whole is None:
                    sys.exit(label + ": DEVICE ERROR in the compiler's blob of all blocks, stopping")
                whole = whole.reshape(x.shape)
                others.append("compiler's one blob: numpy max %d step(s), %.5f equal, differs from ours in %d" % (
                    *Q.errors(whole, real), (got != whole).sum()))
            ran += 1
            good += steps <= 1 and frac > 0.99
            equal += same
            print("%-34s numpy (rounded after every block): max %d step(s), %.5f equal | %s the %d compiler blobs in turn%s" % (
                label, steps, frac, "equals" if same else "DIFFERS from", n,
                "" if same else " in %d of %d elements" % ((got != separate).sum(), got.size)), flush=True)
            print("    " + "; ".join(others), flush=True)
    print("chained programs whose DPU fields were compared with a compiler blob of as many tasks, all equal: %d" % compared)
    print("cases %d, refused %d | run %d: within 1 step and over 99%% equal to numpy %d, bit-equal to the compiler's blobs %d" % (
        len(args.blocks) * len(args.cases or cases), refused, ran, good, equal))


if __name__ == "__main__":
    main()
