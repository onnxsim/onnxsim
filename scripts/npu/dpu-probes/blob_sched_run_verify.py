"""Run blobs of our own scheduler (blob_sched.run) holding residual blocks with and without a convolution shortcut, with
random int8 quantization, against numpy and bit for bit against the compiler's one-block blobs launched one after another
and its one blob of the whole run. Before anything goes to the device the blob must pass barrier_check.py and the position
check, and declare the graph's input and output as the compiler's blob of the run does; where that blob has as many tasks,
every DPU field that is not about placement or ordering must equal it too. A health run is the caller's business. Each
inference holds ~/cache/npu.lock; stops at the first device error.

Usage: NPU_COMPILER_SRC=... python blob_sched_run_verify.py
    [--held-out] [--no-device] [--cases N...]
"""
import argparse
import os
import sys
import tempfile

import barrier_check
import blob_sched as sched
import blob_sched_verify as SV
import block_verify as B
import chain_decode as C
import decode_dpu as D
import int8_common as Q
import numpy as np

# a block: (input, inner, inner, output channels, stride of a block with a convolution shortcut, or 0 for an identity block)
D1, D2 = (64, 32, 32, 128, 1), (64, 32, 32, 128, 2)
I64, I128 = (64, 16, 16, 64, 0), (128, 32, 32, 128, 0)
L1 = [(64, 64, 64, 256, 1), (256, 64, 64, 256, 0), (256, 64, 64, 256, 0)]  # ResNet50's first two stages
L2 = [(256, 128, 128, 512, 2)] + [(512, 128, 128, 512, 0)] * 3
CASES = [((32, 32), [D2]), ((32, 32), [D1]), ((28, 28), [(64, 64, 64, 256, 1)]), ((56, 56), [(64, 64, 64, 256, 1)]),
         ((56, 56), [(256, 128, 128, 512, 2)]), ((32, 32), [D2, I128, I128]), ((32, 32), [I64, I64, D2, I128]),
         ((32, 32), [D1, I128]), ((64, 32), [D2, (128, 64, 64, 256, 2), (256, 64, 64, 256, 0)]), ((56, 56), L1[:2]),
         ((56, 56), L2), ((56, 56), L1 + L2)]
HELD_OUT = [((24, 16), [(48, 16, 16, 96, 2)]), ((20, 20), [(96, 48, 48, 192, 1)]), ((40, 16), [(32, 48, 48, 80, 2)]),
            ((28, 28), [(128, 64, 64, 256, 1), (256, 64, 64, 256, 0), (256, 64, 64, 256, 0)]),
            ((56, 56), [(128, 32, 32, 64, 2), (64, 16, 16, 64, 0), (64, 32, 32, 160, 1), (160, 48, 48, 160, 0)]),
            ((16, 48), [(48, 32, 16, 48, 0), (48, 32, 32, 96, 1), (96, 48, 48, 96, 0), (96, 32, 32, 128, 1)]),
            ((64, 32), [(16, 16, 16, 32, 2), (32, 16, 16, 48, 2), (48, 16, 16, 64, 1)]),
            ((28, 28), [(512, 128, 128, 512, 0), (512, 128, 128, 256, 1), (256, 64, 64, 256, 0)])]


def quantized(h, w, blocks, seed):
    """Random quantization of a run, each block reading what the one before writes (scales brought together as
    blob_sched_verify.chained does)."""
    specs = []
    for j, (cin, c1, c2, cout, stride) in enumerate(blocks):
        c = (cin, c1, c2, cout)
        qs, out_scale = B.quantization(c, seed + 31 * j, bool(j % 2))
        rng = np.random.default_rng(seed + 31 * j + 5)
        g = qs[0]["x_scale"] * rng.uniform(0.6, 1.6) / qs[2]["y_scale"]
        qs[2]["y_scale"] = float(np.float32(qs[2]["y_scale"] * g))
        qs[2]["w_scale"] = (qs[2]["w_scale"] * g).astype(np.float32)
        out_scale = float(np.float32(max(qs[2]["y_scale"], qs[0]["x_scale"]) * rng.uniform(0.85, 1.3)))
        spec = dict(c=c, qs=qs, out_scale=out_scale, short=None, stride=1)
        if stride:
            short = Q.quant_params(rng, cin, cout, 1)
            short["x_scale"], short["x_zp"] = qs[0]["x_scale"], 0
            short["y_scale"] = float(np.float32(qs[2]["y_scale"] * rng.uniform(0.7, 1.4)))
            spread = short["x_scale"] * 74 * short["w_scale"].mean() * 73 * np.sqrt(cin)
            short["w_scale"] = (short["w_scale"] * (short["y_scale"] * 40 / spread)).astype(np.float32)
            if j % 2 == 0:
                bias = rng.standard_normal(cout) * 20 * short["y_scale"] / (short["x_scale"] * short["w_scale"])
                short["bias"] = np.rint(bias).astype(np.int32)
            spec.update(short=short, stride=stride)
        if specs:
            r = specs[-1]["out_scale"] / qs[0]["x_scale"]
            for q in qs + ([spec["short"]] if spec["short"] else []):
                q["x_scale"], q["y_scale"] = float(np.float32(q["x_scale"] * r)), float(np.float32(q["y_scale"] * r))
            qs[0]["x_scale"] = specs[-1]["out_scale"]
            for i in (1, 2):
                qs[i]["x_scale"] = qs[i - 1]["y_scale"]
            if spec["short"]:
                spec["short"]["x_scale"] = qs[0]["x_scale"]
            spec["out_scale"] = float(np.float32(spec["out_scale"] * r))
        specs.append(spec)
    # as in blob_sched_verify.chained: keep real ranges well inside fp16's
    every = [(s, s["qs"] + ([s["short"]] if s["short"] else [])) for s in specs]
    largest = max(max(max(q["x_scale"], q["y_scale"]) for q in convs) for _, convs in every)
    factor = min(1.0, 100 / max([largest] + [s["out_scale"] for s in specs]))
    for spec, convs in every:
        for q in convs:
            q["x_scale"], q["y_scale"] = float(np.float32(q["x_scale"] * factor)), float(np.float32(q["y_scale"] * factor))
        spec["out_scale"] = float(np.float32(spec["out_scale"] * factor))
    return specs


def numpy_block(x, spec):
    """The block's real output in output steps; each conv output rounded to uint8 as the graph says."""
    def uint8(a):
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)

    y, s = x, spec["stride"]
    for i, q in enumerate(spec["qs"]):
        y = uint8(Q.numpy_qconv(y, q, s if i == 1 else 1))
    last = spec["qs"][2]
    total = (y.astype(np.float64) - last["y_zp"]) * last["y_scale"]
    short = spec["short"]
    if short is None:
        total += x.astype(np.float64) * spec["qs"][0]["x_scale"]
    else:
        total += (uint8(Q.numpy_qconv(x, short, s)).astype(np.float64) - short["y_zp"]) * short["y_scale"]
    return total / spec["out_scale"]


class Templates:
    """One-block compiler blobs per channels: identity blocks at 16x16, blocks with a shortcut at 32x32 and stride 2."""

    def __init__(self, work):
        self.work, self.blobs = work, {}

    def get(self, c, down):
        key = (c, down)
        if key not in self.blobs:
            blocks = [c + (2 if down else 0,)]
            h = 32 if down else 16
            specs = quantized(h, h, blocks, 5)
            self.blobs[key] = B.compile_run(self.work, "t%d" % len(self.blobs), h, h, specs)
        return self.blobs[key]

    def of(self, specs):
        return [dict(s, template=self.get(s["c"], s["short"] is not None)) for s in specs]

    def skeleton(self):
        return self.get((64, 16, 16, 64), False)


def io_differences(ours, theirs):
    """Names of the sections describing the graph's input and output in which two blobs of one graph differ. The tensor
    descriptions (MetadataSection, the symbols' sizes) must be equal; an I/O buffer may be smaller than the compiler's,
    not larger: the driver's compiler (8.3) pads some outputs, e.g. 12640 bytes for a [1, 4, 2560] uint8 one that we
    declare as its 10240."""
    a, b = D.elf_sections(ours), D.elf_sections(theirs)
    out = []
    for name in ("MetadataSection", "io.NetworkInput.0", "io.NetworkOutput.0", "symtab.io.NetworkInput",
                 "symtab.io.NetworkOutput"):
        (oa, na), (ob, nb) = a[name], b[name]
        if name.startswith("io."):
            if na > nb:
                out.append(name)
            continue
        if name.startswith("symtab"):  # the symbol's size; its section number depends on which sections a blob has
            oa, ob, na, nb = oa + 40, ob + 40, 8, 8
        if na != nb or ours[oa:oa + na] != theirs[ob:ob + nb]:
            out.append(name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--cases", type=int, nargs="+", help="only these case numbers")
    args = ap.parse_args()
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="run_")
    templates = Templates(work)
    cases = HELD_OUT if args.held_out else CASES
    ran, good, equal, refused, compared = 0, 0, 0, 0, 0
    for number, ((h, w), blocks) in enumerate(cases):
        if args.cases is not None and number not in args.cases:
            continue
        label = "%d: %dx%d %s" % (number, h, w, " ".join("%d>%d%s" % (b[0], b[3], "/%d" % b[4] if b[4] else "") for b in blocks))
        specs = quantized(h, w, blocks, 1000 * number + (7 if args.held_out else 3))
        run = templates.of(specs)
        try:
            blob = sched.run(templates.skeleton(), h, w, layouts, run)
        except ValueError as e:
            refused += 1
            print("%s: refused: %s" % (label, e), flush=True)
            continue
        checked = os.path.join(work, "ours%d.blob" % number)
        open(checked, "wb").write(blob)
        wrong = barrier_check.check(checked, layouts) + ["positions"] * bool(SV.check_positions([checked], layouts, quiet=True))
        if wrong:
            sys.exit("%s: fails the host checks, not run: %s" % (label, wrong[:4]))
        tasks = SV.task_count(checked)
        label += " [%d tasks]" % tasks
        whole = B.compile_run(work, "a%d" % number, h, w, specs)
        # what the host allocates and passes in comes from these: a wrong channel count here once hung the device
        unlike = io_differences(blob, open(whole, "rb").read())
        if unlike:
            sys.exit("%s: the graph's input or output is declared unlike the compiler's, not run: %s" % (label, unlike))
        if SV.task_count(whole) == tasks:
            compared += 1
            unexplained = SV.differing_fields(blob, open(whole, "rb").read(), layouts, work)
            if unexplained:
                sys.exit("%s: DPU fields differ from the compiler's, not run: %s" % (label, unexplained[:6]))
            label += " fields as the compiler's"
        if tasks + 1 >= sched.PHYSICAL_BARRIERS:  # relays are in use: and the check does notice a program whose barrier reuse is unsafe
            open(checked, "wb").write(sched.run(templates.skeleton(), h, w, layouts, run, relays=False))
            assert barrier_check.check(checked, layouts), "barrier_check passes a program without relays"
        if args.no_device:
            print("%s: built, passes the host checks" % label, flush=True)
            continue
        x = np.random.default_rng(h * 1000 + w + number).integers(0, 256, (1, blocks[0][0], h, w)).astype(np.uint8)
        separate, expect, hh, ww = x, x[0], h, w
        for j, spec in enumerate(specs):
            one = B.compile_run(work, "r%d_%d" % (number, j), hh, ww, [spec])
            hh, ww = hh // spec["stride"], ww // spec["stride"]
            separate = Q.infer(work, open(one, "rb").read(), separate)
            if separate is None:
                sys.exit(label + ": DEVICE ERROR in the compiler's blob, stopping")
            separate = separate.reshape((1, spec["c"][3], hh, ww))
            real = numpy_block(expect, spec)
            expect = np.clip(np.rint(real), 0, 255).astype(np.uint8)
        got = Q.infer(work, blob, x)
        if got is None:
            sys.exit(label + ": DEVICE ERROR in our blob, stopping")
        got = got.reshape(separate.shape)
        theirs = Q.infer(work, open(whole, "rb").read(), x)
        if theirs is None:
            sys.exit(label + ": DEVICE ERROR in the compiler's blob of the run, stopping")
        theirs = theirs.reshape(separate.shape)
        steps, frac = Q.errors(got, real)
        same = np.array_equal(got, separate)
        ran += 1
        good += steps <= 1 and frac > 0.99
        equal += same
        print("%s: numpy max %d step(s), %.5f equal | %s the compiler's blobs in turn%s | compiler's one blob differs from "
              "ours in %d and from its blobs in turn in %d" % (
                  label, steps, frac, "equals" if same else "DIFFERS from",
                  "" if same else " in %d of %d elements" % ((got != separate).sum(), got.size), (got != theirs).sum(),
                  (theirs != separate).sum()), flush=True)
    print("blobs whose DPU fields were compared with a compiler blob of as many tasks, all equal: %d" % compared)
    print("cases %d, refused %d | run %d: within 1 step and over 99%% equal to numpy %d, bit-equal to the compiler's blobs in "
          "turn %d" % (len(args.cases or cases), refused, ran, good, equal))


if __name__ == "__main__":
    main()
