"""ResNet50 as segments on the Intel NPU: the graph is cut at residual block boundaries, and each segment (the stem plus
blocks, a group of consecutive blocks, or the classifier tail) is extracted as a sub-model and compiled by OpenVINO into
one NPU blob. The walk makes one device call per segment. Numbers and output are compared with onnxruntime.

Works on the float model (cuts at Relu(Add) outputs) and on the QDQ int8 model from onnxsim's quantizer (no Relu after
the residual Add, so the cuts are the float Add outputs).

Usage:
  python mixed_resnet50_segments.py [--group N] [--model PATH] [--prec FP32|FP16] [--repeat R] [--turbo]

  --group N   N consecutive residual blocks per segment (default 1; 16 gives two device calls; 0 compiles the whole
              graph into one blob, which has the least overhead)
  --prec      I/O precision of the segment blobs. FP32 measured faster than FP16 on the test machine; the timed walk
              includes the host-side numpy conversion between segments, which was not timed separately
  --repeat    timed walks (default 200; with only 10 the median came out well above the long-run value)

  --turbo     set NPU_TURBO when loading the blobs (may raise power draw)

Host tensors are shared with the device runtime instead of copied.

The segment compile is OpenVINO's work; this module only chooses the cut points and runs the blobs in order.
Requires OPENVINO_COMPILE_TOOL (or compile_tool on PATH), the OpenVINO Python package, and LD_LIBRARY_PATH for the
level-zero loader if it is not in the default path.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference
from onnx.utils import Extractor

DEFAULT_MODEL = os.path.expanduser("~/models/resnet50_opset17.onnx")
_WORK = os.path.join(tempfile.gettempdir(), "onnxsim_resnet50_segments")
_CORE = None


def _core():
    global _CORE
    if _CORE is None:
        import openvino as ov
        _CORE = ov.Core()
    return _CORE


def block_cuts(model):
    """Tensor names where a residual block ends. Float graphs: outputs of a Relu whose input is an Add. QDQ graphs have
    no Relu after the Add (the Add output goes to a QuantizeLinear), so there the cut is the float Add output."""
    prod = {o: n for n in model.graph.node for o in n.output}
    cuts = [n.output[0] for n in model.graph.node
            if n.op_type == "Relu" and prod.get(n.input[0]) is not None and prod[n.input[0]].op_type == "Add"]
    if not cuts:
        cuts = [n.output[0] for n in model.graph.node if n.op_type == "Add"]
    return cuts


def compile_segment(inf, name, inp, out, model_key, prec, turbo=False):
    """Extract the nodes between inp and out and compile them to one NPU blob. Returns an infer request."""
    os.makedirs(_WORK, exist_ok=True)
    tag = hashlib.sha1(("%s|%s|%s|%s|%s" % (model_key, prec, name, inp, out)).encode()).hexdigest()[:16]
    path = os.path.join(_WORK, "seg_%s.onnx" % tag)
    blob = path[:-5] + ".blob"
    if not os.path.exists(blob):
        onnx.save(Extractor(inf).extract_model([inp], [out]), path)
        tool = os.environ.get("OPENVINO_COMPILE_TOOL") or shutil.which("compile_tool")
        if not tool:
            raise RuntimeError("compile_tool not found: set OPENVINO_COMPILE_TOOL")
        r = subprocess.run([tool, "-m", path, "-d", "NPU", "-o", blob, "-ip", prec, "-op", prec], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("compile failed for %s: %s" % (name, r.stderr[-300:]))
    cfg = {"NPU_TURBO": "YES"} if turbo else {}
    return _core().import_model(open(blob, "rb").read(), "NPU", cfg).create_infer_request()


def build_segments(model, group, model_key=DEFAULT_MODEL, prec="FP32", turbo=False):
    """Return a list of (name, input tensor, output tensor, infer request), cut every `group` blocks; group 0 means no cuts."""
    inf = shape_inference.infer_shapes(model)
    if group == 0:
        a, b = model.graph.input[0].name, model.graph.output[0].name
        return [("whole", a, b, compile_segment(inf, "whole", a, b, model_key, prec, turbo))]
    cuts = block_cuts(model)
    bounds = [model.graph.input[0].name] + cuts[group - 1::group]
    if bounds[-1] != cuts[-1]:
        bounds.append(cuts[-1])
    segs = []
    for i in range(len(bounds) - 1):
        segs.append(("seg%02d" % i, bounds[i], bounds[i + 1]))
    segs.append(("tail", bounds[-1], model.graph.output[0].name))
    return [(n, a, b, compile_segment(inf, n, a, b, model_key, prec, turbo)) for n, a, b in segs]


def run(segs, x, prec="FP32"):
    dt = np.float16 if prec == "FP16" else np.float32
    feed = x
    for _, _, _, req in segs:
        # share_inputs/share_outputs avoid a host copy per call; each output is a view of that request's own buffer
        out = req.infer({0: np.ascontiguousarray(feed, dt)}, share_inputs=True, share_outputs=True)[0]
        feed = np.asarray(out, np.float32)
    return np.array(feed)  # copy: the view is overwritten by the next walk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=200)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prec", default="FP32", choices=["FP32", "FP16"])
    ap.add_argument("--turbo", action="store_true")
    args = ap.parse_args()
    model = onnx.load(args.model)
    t = time.time()
    segs = build_segments(model, args.group, args.model, args.prec, args.turbo)
    t_build = time.time() - t
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224), dtype=np.float32)
    ref = ort.InferenceSession(DEFAULT_MODEL, providers=["CPUExecutionProvider"]).run(None, {model.graph.input[0].name: x})[0]
    got = run(segs, x, args.prec).reshape(ref.shape)
    ts = []
    for _ in range(args.repeat):
        t = time.time(); run(segs, x, args.prec); ts.append(time.time() - t)
    print("model=%s prec=%s group=%d turbo=%d | device calls %d | build %.1fs | warm median %.4fs | max diff %.4g (ref max %.3g) | top-1 %d vs %d" % (
        os.path.basename(args.model), args.prec, args.group, args.turbo, len(segs), t_build, float(np.median(ts)), np.abs(got - ref).max(),
        np.abs(ref).max(), int(got.argmax()), int(ref.argmax())), flush=True)


if __name__ == "__main__":
    main()
