"""Run quantized ResNet50 (a QDQ model: uint8 activations, int8 per-channel weights, int32 bias) end to end on real images,
with the real weights: every conv but the stem on blobs made by int8_retarget.py (with host padding and output-channel groups,
int8_group.py), the stem (3 input channels, outside the retargeter's scope) on a compiler-made blob, and add, pooling and the
classifier on the host in numpy. Templates are compiled with random dense weights of the same shape and then retargeted.

On the first image every conv's output is also compared with a compiler blob of the same conv with the real weights.
Reports top-1 against the labels for this path and for onnxruntime on the same QDQ model, and the time per image.

Usage: NPU_COMPILER_SRC=... python e2e_resnet50.py MODEL.onnx LIST.txt
    [--images N] [--blocks] [--turbo]
--turbo loads every blob, and compiles the whole-model comparison, with NPU_TURBO (see launch_slowdown.py; it may raise
power draw).
--blocks runs each identity block it can as one blob made by block_retarget.py (three convs and the add).
LIST.txt: lines "image-path ImageNet-class-index". Needs PIL, onnx, onnxruntime and the NPU driver (../zenpu.py).
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zenpu: the NPU through Level Zero
import zenpu  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    arr = np.asarray(im.crop((left, top, left + 224, top + 224)), np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def quantize(x, scale, zp):
    return np.clip(np.rint(x / scale) + zp, 0, 255).astype(np.uint8)


class Graph:
    """The QDQ model as a list of steps on uint8 tensors: (op node, [(source tensor, scale, zp)], output tensor, scale, zp)."""

    def __init__(self, path):
        import onnx
        from onnx import numpy_helper, shape_inference
        m = shape_inference.infer_shapes(onnx.load(path))
        g = m.graph
        self.init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        self.shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input)}
        constants = {n.output[0]: self.init[n.input[0]] for n in g.node if n.op_type == "Constant" and n.input}
        self.init.update(constants)
        producer = {o: n for n in g.node for o in n.output}
        quantizer = {n.input[0]: n for n in g.node if n.op_type == "QuantizeLinear"}
        first = quantizer[g.input[0].name]
        self.input = (first.output[0], float(self.init[first.input[1]]), int(self.init[first.input[2]]))
        self.steps = []
        for n in g.node:
            if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
                continue
            inputs = []
            for i in n.input:
                d = producer[i]
                assert d.op_type == "DequantizeLinear", (n.name, d.op_type)
                zp = self.init[d.input[2]] if len(d.input) > 2 else np.zeros((), np.int8)
                inputs.append((d.input[0], self.init[d.input[1]], zp))
            q = quantizer.get(n.output[0])
            if q is None:  # the shapes of ResNet50 put a QuantizeLinear after every operator
                raise ValueError("no QuantizeLinear after %s" % n.name)
            self.steps.append((n, inputs, q.output[0], float(self.init[q.input[1]]), int(self.init[q.input[2]])))
        last = next(n for n in g.node if n.op_type == "DequantizeLinear" and n.output[0] == g.output[0].name)
        self.output = (last.input[0], float(self.init[last.input[1]]), int(self.init[last.input[2]]))

    def conv(self, node, inputs, y_scale, y_zp):
        """(shape tuple, quantization dict) of a conv step."""
        (_, xs, xz), (wname, ws, wz) = inputs[0], inputs[1]
        weights = self.init[wname]
        assert weights.dtype == np.int8 and not np.any(wz)
        bias = self.init[inputs[2][0]] if len(inputs) > 2 else None
        if bias is not None:
            np.testing.assert_allclose(inputs[2][1], float(xs) * ws.astype(np.float64), rtol=1e-5)
        a = {x.name: list(x.ints) for x in node.attribute}
        cout, cin, k, _ = weights.shape
        assert a["pads"][0] == k // 2 and next((x.i for x in node.attribute if x.name == "group"), 1) == 1
        q = dict(weights=weights, w_scale=ws.astype(np.float32), x_scale=float(xs), x_zp=int(xz), y_scale=y_scale, y_zp=y_zp,
                 bias=bias)
        return (cin, cout, k, a["strides"][0]), q


def host_op(graph, node, inputs, tensors, y_scale, y_zp):
    """The operators the host runs, in float32 on the dequantized inputs."""
    def real(i):
        name, scale, zp = inputs[i]
        value = tensors[name] if name in tensors else graph.init[name]
        scale = np.asarray(scale, np.float32)
        if scale.ndim:  # per-channel initializer
            scale = scale.reshape((-1,) + (1,) * (value.ndim - 1))
        return (value.astype(np.float32) - np.asarray(zp, np.float32).reshape(scale.shape if np.ndim(zp) else ())) * scale

    a = {x.name: x for x in node.attribute}
    if node.op_type == "Add":
        y = real(0) + real(1)
    elif node.op_type == "MaxPool":
        k, s, p = a["kernel_shape"].ints[0], a["strides"].ints[0], a["pads"].ints[0]
        x = np.pad(real(0), ((0, 0), (0, 0), (p, p), (p, p)), constant_values=-np.inf)
        out = (x.shape[2] - k) // s + 1
        y = np.full(x.shape[:2] + (out, out), -np.inf, np.float32)
        for i in range(k):
            for j in range(k):
                np.maximum(y, x[:, :, i:i + s * out:s, j:j + s * out:s], out=y)
    elif node.op_type == "GlobalAveragePool":
        y = real(0).mean(axis=(2, 3), keepdims=True)
    elif node.op_type == "Flatten":
        y = real(0).reshape(len(real(0)), -1)
    elif node.op_type == "Gemm":
        assert a["transB"].i == 1
        y = real(0) @ real(1).T + real(2)
    else:
        raise ValueError("no host implementation of %s" % node.op_type)
    return quantize(y, y_scale, y_zp)


def identity_blocks(graph):
    """{index of the first conv step: (the three conv steps, the add step)} for the identity blocks block_retarget.py takes."""
    by_output = {step[2]: (n, step) for n, step in enumerate(graph.steps)}
    found = {}
    for step in graph.steps:
        node, inputs, _, _, y_zp = step
        if node.op_type != "Add" or y_zp != 0:
            continue
        for last, shortcut in ((inputs[0][0], inputs[1][0]), (inputs[1][0], inputs[0][0])):
            convs, tensor = [], last
            while len(convs) < 3 and tensor in by_output and by_output[tensor][1][0].op_type == "Conv":
                convs.insert(0, by_output[tensor])
                tensor = convs[0][1][1][0][0]
            if len(convs) < 3 or tensor != shortcut:
                continue
            shapes, qs = zip(*(graph.conv(c[1][0], c[1][1], c[1][3], c[1][4]) for c in convs))
            channels = (shapes[0][0],) + tuple(s[1] for s in shapes)
            h, w = graph.shapes[shortcut][2:]
            if ([s[2] for s in shapes] == [1, 3, 1] and all(s[3] == 1 for s in shapes) and channels[0] == channels[3]
                    and not any(c % 16 for c in channels) and not h * w % 16 and not (w % 16 == 0 and w > 48)
                    and [q["x_zp"] for q in qs] == [0, 0, 0] and qs[1]["y_zp"] == 0):
                found[convs[0][0]] = ([c[1] for c in convs], step, channels, (h, w), list(qs))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("list")
    ap.add_argument("--images", type=int, default=0)
    ap.add_argument("--blocks", action="store_true")
    ap.add_argument("--turbo", action="store_true")
    args = ap.parse_args()
    import chain_decode as C
    import int8_common as Q
    import int8_group as G
    import onnxruntime as ort

    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])  # the DPU registers, plus the DMA ones blocks need
    work = tempfile.mkdtemp(prefix="e2e_")
    core = zenpu.Core()
    graph = Graph(args.model)
    rows = [line.rsplit(None, 1) for line in open(args.list) if line.strip()]
    rows = rows[:args.images] if args.images else rows

    config = {"NPU_TURBO": "YES"} if args.turbo else {}

    def load(blob):
        return core.import_model(blob, "NPU", config).create_infer_request()

    shapes = dict(graph.shapes)  # tensor -> shape, completed while walking the first image
    convs, kinds, built = {}, {}, time.time()
    times = {"npu": 0.0, "host ops": 0.0, "pad, crop, concat": 0.0}
    per_image, all_logits, exact_checked, exact_equal, feeds = [], [], 0, 0, {}

    def timed_infer(request, feed):
        t = time.perf_counter()
        out = request.infer({0: feed}, share_inputs=True, share_outputs=True)[0]
        times["npu"] += time.perf_counter() - t
        return out

    blocks, skip = {}, set()
    if args.blocks:
        import block_retarget as B
        import block_verify as BV
        blocks = identity_blocks(graph)
        for steps, add, *_ in blocks.values():
            skip.update(step[2] for step in steps[1:] + [add])

    for number, (path, label) in enumerate(rows):
        x = preprocess(path)
        if number == 1:  # the first image also builds the blobs: time from the second
            times = dict.fromkeys(times, 0.0)
        start = time.perf_counter()
        tensors = {graph.input[0]: quantize(x, graph.input[1], graph.input[2])}
        for index, (node, inputs, out, y_scale, y_zp) in enumerate(graph.steps):
            if index in blocks:
                steps, add, channels, (h, w), qs = blocks[index]
                feed = np.ascontiguousarray(tensors[inputs[0][0]])
                feeds[node.name] = feed
                if node.name not in convs:
                    try:
                        template_q, template_scale = BV.quantization(channels, 500 + len(convs))
                        template = BV.compile_block(work, "b%d" % len(convs), channels, 16, 16, template_q, template_scale)
                        blob = B.retarget(template, h, w, layouts, qs, add[3])
                    except ValueError as e:
                        sys.exit("block at %s: %s" % (node.name, e))
                    convs[node.name] = (None, [load(blob)], (channels[3], h, w))
                    kinds[node.name] = "ours, whole block"
                    if number == 0:
                        ref_blob = open(BV.compile_block(work, "br%d" % len(convs), channels, h, w, qs, add[3]), "rb").read()
                        theirs = np.array(load(ref_blob).infer({0: feed})[0])
                before, t = times["npu"], time.perf_counter()
                y = np.array(timed_infer(convs[node.name][1][0], feed)).reshape((1,) + convs[node.name][2])
                times["pad, crop, concat"] += time.perf_counter() - t - (times["npu"] - before)
                if number == 0:
                    exact_checked += 1
                    exact_equal += np.array_equal(theirs.reshape(y.shape), y)
                tensors[add[2]] = y
                continue
            if out in skip:
                continue
            if node.op_type != "Conv":
                t = time.perf_counter()
                tensors[out] = host_op(graph, node, inputs, tensors, y_scale, y_zp)
                times["host ops"] += time.perf_counter() - t
                continue
            feed = np.ascontiguousarray(tensors[inputs[0][0]])
            feeds[node.name] = feed
            if node.name not in convs:
                (cin, cout, k, s), q = graph.conv(node, inputs, y_scale, y_zp)
                h, w = feed.shape[2:]
                ref_blob = None
                if cin % 16:  # the stem
                    ref_blob = open(Q.compile_qconv(work, "stem", cin, cout, h, w, k, q, s), "rb").read()
                    convs[node.name] = (None, [load(ref_blob)], (cout, h // s, w // s))
                    kinds[node.name] = "compiler blob"
                else:
                    conv = G.Conv(work, "c%d" % len(convs), layouts, cin, cout, k, h, w, s, q,
                                  template_q=Q.quant_params(np.random.default_rng(len(convs)), cin, cout, k))
                    convs[node.name] = (conv, [load(b) for b in conv.blobs], (cout, h // s, w // s))
                    kinds[node.name] = "ours, one blob" if conv.groups == 1 else "ours, channel groups"
                    ref_blob = open(Q.compile_qconv(work, "r%d" % len(convs), cin, cout, h, w, k, q, s), "rb").read()
            else:
                ref_blob = None
            conv, requests, shape = convs[node.name]
            before, t = times["npu"], time.perf_counter()
            if conv is None:
                y = np.array(timed_infer(requests[0], feed)).reshape((1,) + shape)
            else:
                y = np.array(conv.run(lambda g, f: timed_infer(requests[g], np.ascontiguousarray(f)), feed)).reshape((1,) + shape)
            times["pad, crop, concat"] += time.perf_counter() - t - (times["npu"] - before)
            if number == 0 and conv is not None:
                theirs = np.array(load(ref_blob).infer({0: feed})[0]).reshape(y.shape)
                exact_checked += 1
                exact_equal += np.array_equal(theirs, y)
                if not np.array_equal(theirs, y):
                    print("conv %s differs from the compiler blob in %d of %d values, max %d" % (
                        node.name, (theirs != y).sum(), y.size, np.abs(theirs.astype(int) - y).max()), flush=True)
            tensors[out] = y
            shapes[out] = list(y.shape)
        logits = (tensors[graph.output[0]].astype(np.float32) - graph.output[2]) * graph.output[1]
        if number:
            per_image.append(time.perf_counter() - start)
        all_logits.append(logits)
        if number == 0:
            counts = {}
            for kind in kinds.values():
                counts[kind] = counts.get(kind, 0) + 1
            print("built %d conv and block blobs in %.0f s: %s" % (len(convs), time.time() - built, counts))
            print("first image: %d of %d retargeted convs and blocks equal to the compiler blob's output" % (exact_equal, exact_checked), flush=True)

    npu_total = times["npu"]
    # the same launches back to back, with the last image's conv inputs and no host operator in between
    launches = sum(len(c[1]) for c in convs.values())
    replay = {"back to back": [], "2 ms busy host before each conv": [], "10 ms busy host before each conv": [],
              "10 ms sleeping host before each conv": []}
    for kind, pause in zip(replay, (0.0, 0.002, 0.01, -0.01)):
        for _ in range(9):
            total = 0.0
            for name, (conv, requests, _) in convs.items():
                if pause < 0:
                    time.sleep(-pause)
                elif pause:
                    until = time.perf_counter() + pause
                    while time.perf_counter() < until:
                        pass
                times["npu"] = 0.0
                if conv is None:
                    timed_infer(requests[0], feeds[name])
                else:
                    conv.run(lambda g, f: timed_infer(requests[g], np.ascontiguousarray(f)), feeds[name])
                total += times["npu"]
            replay[kind].append(total)
        print("replay of %d launches, %s: median sum of launch times %.1f ms" % (launches, kind, 1e3 * np.median(replay[kind])), flush=True)
    times["npu"] = npu_total

    # onnxruntime afterwards, so that its threads do not run beside the timed images
    reference = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    correct, ref_correct, agree, largest = 0, 0, 0, 0.0
    for (path, label), logits in zip(rows, all_logits):
        theirs = reference.run(None, {reference.get_inputs()[0].name: preprocess(path)})[0]
        correct += int(logits.argmax() == int(label))
        ref_correct += int(theirs.argmax() == int(label))
        agree += int(logits.argmax() == theirs.argmax())
        largest = max(largest, float(np.abs(logits - theirs).max()))
    n = len(rows)
    print("top-1 on %d images: ours %d (%.1f%%), onnxruntime on the QDQ model %d (%.1f%%), same top-1 %d/%d, largest logit "
          "difference %.3f" % (n, correct, 100 * correct / n, ref_correct, 100 * ref_correct / n, agree, n, largest))
    if per_image:
        m = len(per_image)
        print("time per image over %d images: median %.1f ms | means: NPU launches %.1f ms, host ops %.1f ms, host pad/crop/concat "
              "%.1f ms" % (m, 1e3 * np.median(per_image), *(1e3 * times[k] / m for k in times)))
    whole = core.compile_model(core.read_model(args.model), "NPU", config).create_infer_request()
    ts, hits = [], 0
    for path, label in rows:
        x = preprocess(path)
        t = time.perf_counter()
        y = whole.infer({0: x})[0]
        ts.append(time.perf_counter() - t)
        hits += int(y.argmax() == int(label))
    print("for comparison, the whole QDQ model compiled by OpenVINO for the NPU: %d correct (%.1f%%), median %.2f ms" % (
        hits, 100 * hits / n, 1e3 * np.median(ts)))


if __name__ == "__main__":
    main()
