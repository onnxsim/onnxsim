"""Run blobs of streamed int8 linear layers (blob_sched.linear, linear_block.py) with random quantization against numpy and
bit for bit against the compiler's blob of the same layer. Before anything goes to the device the blob must pass
barrier_check.py and the position check and declare its input and output as the compiler's blob does; where that blob has
as many tasks, every DPU field that is not about placement or ordering must equal it, and the input, weight and output
transfers must equal the compiler's in every field but addresses, barriers and links. A health run is the caller's
business. Each inference holds ~/cache/npu.lock; stops at the first device error.

Usage: NPU_COMPILER_SRC=... python blob_sched_linear_verify.py
    [--held-out] [--no-device] [--cases N...]
"""
import argparse
import os
import sys
import tempfile

import barrier_check
import blob_sched as sched
import blob_sched_mlp_verify as MV
import blob_sched_run_verify as RV
import blob_sched_verify as SV
import chain_decode as C
import int8_common as Q
import linear_block as LB
import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

TEMPLATE_TOKENS = 4
# (tokens, input size, output size): PLaMo 3's o (3072 -> 2560) and qkv (2560 -> 4096) projections among them
CASES = [(4, 2560, 2560), (4, 3072, 2560), (4, 2560, 4096), (1, 2560, 2560), (2, 2560, 2560), (8, 2560, 2560),
         (16, 2560, 2560), (32, 2560, 2560), (4, 2048, 2048), (4, 512, 8192), (4, 2560, 1280), (4, 1024, 1024)]
HELD_OUT = [(4, 1536, 3072), (2, 2048, 4096), (12, 1280, 2560), (4, 768, 3072), (24, 1024, 2048), (1, 3072, 2560)]
# past 32 tasks (--big): both descriptor regions, reloads and barrier FIFO pushes; PLaMo 3's gate/up (2560 -> 20480) last
BIG = [(4, 2560, 8000), (4, 2560, 10240), (4, 2560, 12800), (4, 2560, 15040), (1, 2560, 20480), (16, 2560, 20480),
       (4, 2560, 20480)]
# K cut in two (--split): PLaMo 3's down projection (10240 -> 2560) last
SPLIT = [(4, 10240, 160), (4, 10240, 640), (4, 10240, 1024), (1, 10240, 2560), (16, 10240, 2560), (4, 10240, 2560)]
SKIP = ("dma_src_addr", "dma_dst_addr", "barrier", "link", "dma_cfg_fields_ord")


def compile_linear(work, name, S, q):
    """Compile uint8 x [1, S, K] -> MatMul (int8 weights per output channel) + bias -> uint8 y [1, S, N]."""
    N_, K = q["weights"].shape[:2]
    inits, nodes = [], []

    def const(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    def node(op, ins, out, **kw):
        nodes.append(helper.make_node(op, ins, [out], **kw))
        return out

    x = node("DequantizeLinear", ["x", const("xs", np.float32(q["x_scale"])), const("xz", np.uint8(q["x_zp"]))], "xf")
    w = node("DequantizeLinear", [const("W", q["weights"][:, :, 0, 0].T.copy()), const("ws", q["w_scale"]),
                                  const("wz", np.zeros(N_, np.int8))], "Wf", axis=1)
    y = node("MatMul", [x, w], "m")
    if q["bias"] is not None:
        b = node("DequantizeLinear", [const("B", q["bias"]), const("bs", (q["x_scale"] * q["w_scale"]).astype(np.float32)),
                                      const("bz", np.zeros(N_, np.int32))], "Bf", axis=0)
        y = node("Add", [y, b], "mb")
    node("QuantizeLinear", [y, const("ys", np.float32(q["y_scale"])), const("yz", np.uint8(q["y_zp"]))], "y")
    graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, S, K])],
                              [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, S, N_])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    zenpu.compile_tool(path, blob, "U8", "U8")
    return blob


def quantized(K, N_, seed):
    rng = np.random.default_rng(seed)
    x_scale, x_zp = float(np.float32(rng.uniform(0.01, 0.03))), int(rng.integers(100, 156))
    return MV.linear_quant(rng, K, N_, x_scale, x_zp, bool(seed % 2))


def transfers(path, layouts):
    """{role: fields} of the first input load, weight load and output transfer of a blob (the compiler's weights may be
    loaded on either list; its first weight load heads list 1.0)."""
    dec = C.decode(path, layouts)
    out = [dec[k] for k in sorted(k for k in dec if k[0] == "task.dma.0.1") if dec[k]["dma_width.dma_width_src"]]
    doorbell = next(k for k in sorted(dec) if k[0] == "task.dma.0.0" and dec[k]["dma_dst_addr.dma_dst"] == 0x2F000000)
    return {"input": dec[("task.dma.0.0", doorbell[1] + 1)], "weights": dec[("task.dma.1.0", 0)], "output": out[0]}


def transfer_differences(ours, theirs, layouts, same_chunks):
    """Fields of the transfers that differ; with chunks of another size than the compiler's, widths may."""
    a, b = transfers(ours, layouts), transfers(theirs, layouts)
    skip = SKIP + (() if same_chunks else ("width",))
    return ["%s %s %x!=%x" % (role, f, a[role][f], b[role].get(f, 0)) for role in a for f in a[role]
            if a[role][f] != b[role].get(f, 0) and not any(x in f for x in skip)]


class Templates:
    """One-task compiler blobs of [TEMPLATE_TOKENS, K] x [K, c] per (K, c)."""

    def __init__(self, work):
        self.work, self.blobs = work, {}

    def get(self, K, N_):
        c = LB.split_chunk(K, N_)
        if c is not None:  # K cut in two: a template of one chunk, which the compiler also cuts
            if ("split", K, c) not in self.blobs:
                self.blobs[("split", K, c)] = compile_linear(self.work, "s%d_%d" % (K, c), TEMPLATE_TOKENS, quantized(K, c, 5))
            return self.blobs[("split", K, c)]
        c = LB.chunk(K, N_)
        if (K, c) not in self.blobs:
            q = quantized(K, c, 5)
            self.blobs[(K, c)] = compile_linear(self.work, "t%d_%d" % (K, c), TEMPLATE_TOKENS, q)
        return self.blobs[(K, c)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--big", action="store_true", help="layers of more than 32 tasks")
    ap.add_argument("--split", action="store_true", help="layers whose K is cut in two")
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--cases", type=int, nargs="+", help="only these case numbers")
    args = ap.parse_args()
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="linear_")
    templates = Templates(work)
    cases = SPLIT if args.split else BIG if args.big else HELD_OUT if args.held_out else CASES
    ran, good, equal, refused, compared = 0, 0, 0, 0, 0
    for number, (S, K, N_) in enumerate(cases):
        if args.cases is not None and number not in args.cases:
            continue
        label = "%d: %d tokens, %d -> %d" % (number, S, K, N_)
        q = quantized(K, N_, 1000 * number + (13 if args.split else 11 if args.big else 7 if args.held_out else 3))
        try:
            build = sched.linear_split if LB.split_chunk(K, N_) else sched.linear
            blob = build(templates.get(K, N_), S, layouts, q)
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
        whole = compile_linear(work, "a%d" % number, S, q)
        unlike = RV.io_differences(blob, open(whole, "rb").read())
        if unlike:
            sys.exit("%s: the graph's input or output is declared unlike the compiler's, not run: %s" % (label, unlike))
        unlike = transfer_differences(checked, whole, layouts, SV.task_count(whole) == tasks)
        if unlike:
            sys.exit("%s: transfers differ from the compiler's, not run: %s" % (label, unlike[:6]))
        if SV.task_count(whole) == tasks:
            compared += 1
            unexplained = SV.differing_fields(blob, open(whole, "rb").read(), layouts, work)
            # the driver compiler (8.3) rounds the scale of an add after partial sums one ulp otherwise now and then
            unexplained = [u for u in unexplained if not (u.split()[2] == "ppe_fp_scale.ppe_fp_scale" and
                                                          abs(int(u.split()[3].split("!=")[0], 16) - int(u.split()[3].split("!=")[1], 16)) == 1)]
            if unexplained:
                sys.exit("%s: DPU fields differ from the compiler's, not run: %s" % (label, unexplained[:6]))
            label += " fields as the compiler's"
        else:
            label += " (compiler: %d tasks)" % SV.task_count(whole)
        if args.no_device:
            print("%s: built, passes the host checks" % label, flush=True)
            continue
        x = np.random.default_rng(S * 1000 + K + number).integers(0, 256, (1, S, K)).astype(np.uint8)
        real = MV.numpy_linear(x[0], q)
        got = Q.infer(work, blob, x)
        if got is None:
            sys.exit(label + ": DEVICE ERROR in our blob, stopping")
        theirs = Q.infer(work, open(whole, "rb").read(), x)
        if theirs is None:
            sys.exit(label + ": DEVICE ERROR in the compiler's blob, stopping")
        got, theirs = got.reshape(S, N_), theirs.reshape(S, N_)
        steps, frac = Q.errors(got, real)
        same = np.array_equal(got, theirs)
        ran += 1
        good += steps <= 1 and frac > 0.99
        equal += same
        print("%s: numpy max %d step(s), %.5f equal | output std %.1f steps, %.3f saturated | %s the compiler's blob%s" % (
            label, steps, frac, got.std(), np.mean((got == 0) | (got == 255)), "equals" if same else "DIFFERS from",
            "" if same else " in %d of %d elements (the compiler's: numpy max %d step(s), %.5f equal)" % (
                (got != theirs).sum(), got.size, *Q.errors(theirs, real))), flush=True)
    print("blobs whose DPU fields were compared with a compiler blob of as many tasks, all equal: %d" % compared)
    print("cases %d, refused %d | run %d: within 1 step and over 99%% equal to numpy %d, bit-equal to the compiler's blob %d" % (
        len(args.cases or cases), refused, ran, good, equal))


if __name__ == "__main__":
    main()
