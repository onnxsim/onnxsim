"""Run blobs of our own scheduler holding int8 transformer MLP blocks (mlp_block.py; two linear layers and the residual
add, on tokens), with random quantization, against numpy and bit for bit against the compiler's one-block blobs launched
one after another and its one blob of the whole run. Before anything goes to the device the blob must pass barrier_check.py
and the position check and declare its input and output as the compiler's blob of the run does; where that blob has as
many tasks, every DPU field that is not about placement or ordering must equal it too. A health run is the caller's
business. Each inference holds ~/cache/npu.lock; stops at the first device error.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python blob_sched_mlp_verify.py
    [--held-out] [--no-device] [--cases N...]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import barrier_check
import blob_sched as sched
import blob_sched_run_verify as RV
import blob_sched_verify as SV
import chain_decode as C
import int8_common as Q
import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, numpy_helper, save

TEMPLATE_TOKENS = 64
# (tokens, hidden, MLP size, blocks)
CASES = [(64, 128, 512, 1), (128, 128, 512, 1), (32, 64, 128, 1), (256, 128, 256, 1), (196, 192, 768, 1),
         (128, 256, 1024, 1), (64, 128, 512, 4), (128, 128, 512, 6), (196, 192, 768, 3), (100, 96, 384, 5)]
HELD_OUT = [(48, 80, 320, 1), (144, 64, 256, 1), (64, 256, 512, 2), (200, 160, 640, 2), (36, 48, 192, 8),
            (512, 64, 256, 2)]


def linear_quant(rng, cin, cout, x_scale, x_zp, bias):
    q = dict(weights=rng.integers(-127, 128, (cout, cin, 1, 1)).astype(np.int8),
             w_scale=(rng.uniform(0.5, 1.5, cout) * 0.004).astype(np.float32), x_scale=x_scale, x_zp=x_zp, bias=None)
    spread = x_scale * 40 * q["w_scale"].mean() * 73 * np.sqrt(cin)  # std of the real output for inputs spread ~40 steps
    q["y_scale"], q["y_zp"] = float(np.float32(spread / 40 * rng.uniform(0.8, 1.25))), int(rng.integers(90, 166))
    if bias:
        q["bias"] = np.rint(rng.standard_normal(cout) * 20 * q["y_scale"] / (x_scale * q["w_scale"])).astype(np.int32)
    return q


def quantized(H, F, n, seed):
    """Random quantization of n MLP blocks, each reading what the one before writes."""
    specs, x_scale, x_zp = [], None, None
    for j in range(n):
        rng = np.random.default_rng(seed + 31 * j)
        if x_scale is None:
            x_scale, x_zp = float(np.float32(rng.uniform(0.01, 0.03))), int(rng.integers(100, 156))
        q0 = linear_quant(rng, H, F, x_scale, x_zp, j % 2 == 0)
        q1 = linear_quant(rng, F, H, q0["y_scale"], q0["y_zp"], True)
        # keep the block's output scale near its input scale, so that scales do not grow block after block (the compiler
        # narrows a quantization whose real range leaves fp16's and then computes something else)
        g = x_scale * rng.uniform(0.6, 1.6) / q1["y_scale"]
        q1["y_scale"], q1["w_scale"] = float(np.float32(q1["y_scale"] * g)), (q1["w_scale"] * g).astype(np.float32)
        # the residual sum spreads about as far as its larger part
        out_scale = float(np.float32(max(q1["y_scale"], x_scale) * rng.uniform(0.9, 1.4)))
        out_zp = int(rng.integers(100, 156))
        specs.append(dict(mlp=True, H=H, F=F, qs=[q0, q1], out_scale=out_scale, out_zp=out_zp))
        x_scale, x_zp = out_scale, out_zp
    return specs


def compile_run(work, name, S, specs):
    inits, nodes = [], []

    def const(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    def node(op, ins, out, **kw):
        nodes.append(helper.make_node(op, ins, [out], **kw))
        return out

    def linear(n, t, q):
        cout, cin = q["weights"].shape[:2]
        w = node("DequantizeLinear", [const("W" + n, q["weights"][:, :, 0, 0].T.copy()), const("ws" + n, q["w_scale"]),
                                      const("wz" + n, np.zeros(cout, np.int8))], "Wf" + n, axis=1)
        y = node("MatMul", [t, w], "m" + n)
        if q["bias"] is not None:
            b = node("DequantizeLinear", [const("B" + n, q["bias"]), const("bs" + n, (q["x_scale"] * q["w_scale"]).astype(
                np.float32)), const("bz" + n, np.zeros(cout, np.int32))], "Bf" + n, axis=0)
            y = node("Add", [y, b], "mb" + n)
        ys, yz = const("ys" + n, np.float32(q["y_scale"])), const("yz" + n, np.uint8(q["y_zp"]))
        return node("DequantizeLinear", [node("QuantizeLinear", [y, ys, yz], "q" + n), ys, yz], "d" + n)

    source = "x"
    scale, zp = const("xs", np.float32(specs[0]["qs"][0]["x_scale"])), const("xz", np.uint8(specs[0]["qs"][0]["x_zp"]))
    for j, spec in enumerate(specs):
        tag = "_%d" % j
        x = node("DequantizeLinear", [source, scale, zp], "x0" + tag)
        y = linear("1" + tag, linear("0" + tag, x, spec["qs"][0]), spec["qs"][1])
        a = node("Add", [y, x], "a" + tag)
        scale, zp = const("os" + tag, np.float32(spec["out_scale"])), const("oz" + tag, np.uint8(spec["out_zp"]))
        source = node("QuantizeLinear", [a, scale, zp], "y" if j == len(specs) - 1 else "y" + tag)
    H = specs[0]["H"]
    io = [helper.make_tensor_value_info(n, TensorProto.UINT8, [1, S, H]) for n in ("x", "y")]
    model = helper.make_model(helper.make_graph(nodes, "g", io[:1], io[1:], inits), opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "U8", "-op", "U8"],
                   check=True, capture_output=True, cwd=work)
    return blob


def numpy_linear(x, q):
    """The real-valued output in output steps plus zero point, before rounding and saturation. x: (S, cin) uint8."""
    acc = (x.astype(np.int64) - q["x_zp"]) @ q["weights"][:, :, 0, 0].astype(np.int64).T
    if q["bias"] is not None:
        acc += q["bias"].astype(np.int64)
    return acc * (q["x_scale"] * q["w_scale"].astype(np.float64)) / q["y_scale"] + q["y_zp"]


def numpy_block(x, spec):
    """The block's real output in output steps plus zero point."""
    def uint8(a):
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)

    q0, q1 = spec["qs"]
    y = uint8(numpy_linear(uint8(numpy_linear(x, q0)), q1))
    total = (y.astype(np.float64) - q1["y_zp"]) * q1["y_scale"] + (x.astype(np.float64) - q0["x_zp"]) * q0["x_scale"]
    return total / spec["out_scale"] + spec["out_zp"]


class Templates:
    def __init__(self, work):
        self.work, self.blobs = work, {}

    def get(self, H, F):
        if (H, F) not in self.blobs:
            specs = quantized(H, F, 1, 5)
            self.blobs[(H, F)] = compile_run(self.work, "t%d_%d" % (H, F), TEMPLATE_TOKENS, specs)
        return self.blobs[(H, F)]

    def of(self, specs):
        return [dict(s, template=self.get(s["H"], s["F"])) for s in specs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--cases", type=int, nargs="+", help="only these case numbers")
    args = ap.parse_args()
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="mlp_")
    templates = Templates(work)
    cases = HELD_OUT if args.held_out else CASES
    ran, good, equal, refused, compared = 0, 0, 0, 0, 0
    for number, (S, H, F, n) in enumerate(cases):
        if args.cases is not None and number not in args.cases:
            continue
        label = "%d: %d x (%d tokens, %d-%d-%d)" % (number, n, S, H, F, H)
        specs = quantized(H, F, n, 1000 * number + (7 if args.held_out else 3))
        try:
            blob = sched.run(templates.get(H, F), S, 1, layouts, templates.of(specs))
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
        whole = compile_run(work, "a%d" % number, S, specs)
        unlike = RV.io_differences(blob, open(whole, "rb").read())
        if unlike:
            sys.exit("%s: the graph's input or output is declared unlike the compiler's, not run: %s" % (label, unlike))
        if SV.task_count(whole) == tasks:
            compared += 1
            unexplained = SV.differing_fields(blob, open(whole, "rb").read(), layouts, work)
            if unexplained:
                sys.exit("%s: DPU fields differ from the compiler's, not run: %s" % (label, unexplained[:6]))
            label += " fields as the compiler's"
        else:
            label += " (compiler: %d tasks)" % SV.task_count(whole)
        if tasks + 1 >= sched.PHYSICAL_BARRIERS:  # relays are in use: and the check does notice a program without them
            open(checked, "wb").write(sched.run(templates.get(H, F), S, 1, layouts, templates.of(specs), relays=False))
            assert barrier_check.check(checked, layouts), "barrier_check passes a program without relays"
        if args.no_device:
            print("%s: built, passes the host checks" % label, flush=True)
            continue
        x = np.random.default_rng(S * 1000 + H + number).integers(0, 256, (1, S, H)).astype(np.uint8)
        separate, expect = x, x[0]
        for j, spec in enumerate(specs):
            one = compile_run(work, "r%d_%d" % (number, j), S, [spec])
            separate = Q.infer(work, open(one, "rb").read(), separate)
            if separate is None:
                sys.exit(label + ": DEVICE ERROR in the compiler's blob, stopping")
            separate = separate.reshape(x.shape)
            real = numpy_block(expect, spec)
            expect = np.clip(np.rint(real), 0, 255).astype(np.uint8)
        got = Q.infer(work, blob, x)
        if got is None:
            sys.exit(label + ": DEVICE ERROR in our blob, stopping")
        got = got.reshape(x.shape)
        theirs = Q.infer(work, open(whole, "rb").read(), x)
        if theirs is None:
            sys.exit(label + ": DEVICE ERROR in the compiler's blob of the run, stopping")
        theirs = theirs.reshape(x.shape)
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
