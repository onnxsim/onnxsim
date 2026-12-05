"""Build and compile single int8 (QDQ) convs for the NPU, and the numpy quantized reference for them.

The graph is uint8 in, uint8 or int8 activations, DequantizeLinear(int8 per-channel weights) -> Conv (int32 bias) ->
optional Relu -> QuantizeLinear, with uint8 graph I/O.
"""
import os
import subprocess
import tempfile

import numpy as np
from check_field_names import OV
from onnx import TensorProto, helper, numpy_helper, save


def quant_params(rng, cin, cout, k):
    """Random weights and quantization parameters, with the output scale chosen so a normal input fills the uint8 range."""
    weights = rng.integers(-127, 128, (cout, cin, k, k)).astype(np.int8)
    w_scale = (rng.uniform(0.5, 1.5, cout) * 0.004).astype(np.float32)
    x_scale, x_zp = float(np.float32(rng.uniform(0.01, 0.03))), int(rng.integers(100, 156))
    spread = x_scale * 74 * w_scale.mean() * 73 * np.sqrt(cin * k * k)  # std of the real output for uniform inputs
    y_scale, y_zp = float(np.float32(spread / 40 * rng.uniform(0.8, 1.25))), int(rng.integers(100, 156))
    return dict(weights=weights, w_scale=w_scale, x_scale=x_scale, x_zp=x_zp, y_scale=y_scale, y_zp=y_zp, bias=None)


def compile_qconv(work, name, cin, cout, h, w, k, q, stride=1, relu=False):
    """Compile the conv described by `q` (see quant_params); returns the blob path."""
    ho, wo = h // stride, w // stride

    def const(n, a):
        return numpy_helper.from_array(np.asarray(a), n)

    inits = [const("xs", np.float32(q["x_scale"])), const("xz", np.uint8(q["x_zp"])), const("ys", np.float32(q["y_scale"])),
             const("yz", np.uint8(q["y_zp"])), const("W", q["weights"]), const("ws", q["w_scale"].astype(np.float32)),
             const("wz", np.zeros(cout, np.int8))]
    nodes = [helper.make_node("DequantizeLinear", ["x", "xs", "xz"], ["xf"]),
             helper.make_node("DequantizeLinear", ["W", "ws", "wz"], ["Wf"], axis=0)]
    conv_in = ["xf", "Wf"]
    if q["bias"] is not None:  # int32 bias at the usual scale x_scale * w_scale
        inits += [const("B", q["bias"].astype(np.int32)), const("bs", (q["x_scale"] * q["w_scale"]).astype(np.float32)),
                  const("bz", np.zeros(cout, np.int32))]
        nodes.append(helper.make_node("DequantizeLinear", ["B", "bs", "bz"], ["Bf"], axis=0))
        conv_in.append("Bf")
    nodes.append(helper.make_node("Conv", conv_in, ["c"], kernel_shape=[k, k], pads=[k // 2] * 4, strides=[stride] * 2))
    last = "c"
    if relu:
        nodes.append(helper.make_node("Relu", ["c"], ["r"]))
        last = "r"
    nodes.append(helper.make_node("QuantizeLinear", [last, "ys", "yz"], ["y"]))
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, cin, h, w])],
                              [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, cout, ho, wo])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "U8", "-op", "U8"],
                   check=True, capture_output=True, cwd=work)
    return blob


def numpy_qconv(x, q, stride=1, relu=False):
    """The real-valued conv output in output quantization steps plus zero point, before rounding and saturation."""
    cout, cin, k, _ = q["weights"].shape
    h, wd = x.shape[1:]
    ho, wo = h // stride, wd // stride
    xp = np.pad(x.astype(np.int64) - q["x_zp"], ((0, 0), (k // 2, k // 2), (k // 2, k // 2)))
    acc = np.zeros((cout, ho, wo), np.int64)
    for i in range(k):
        for j in range(k):
            acc += np.einsum("oc,chw->ohw", q["weights"][:, :, i, j].astype(np.int64),
                             xp[:, i:i + stride * ho:stride, j:j + stride * wo:stride])
    if q["bias"] is not None:
        acc += q["bias"].astype(np.int64)[:, None, None]
    real = acc * (q["x_scale"] * q["w_scale"].astype(np.float64))[:, None, None]
    if relu:
        real = np.maximum(real, 0)
    return real / q["y_scale"] + q["y_zp"]


def errors(got, ref):
    """(largest distance in uint8 steps from the rounded reference, fraction of elements equal to it)."""
    want = np.clip(np.rint(ref), 0, 255).astype(np.int64)
    diff = np.abs(got.astype(np.int64).reshape(want.shape) - want)
    return int(diff.max()), float((diff == 0).mean())


def infer(work, blob_bytes, x):
    """Run a blob with infer_tool; returns the uint8 output or None."""
    out = tempfile.mkdtemp(dir=work)
    x.tofile(os.path.join(out, "in.bin"))
    open(os.path.join(out, "p.blob"), "wb").write(blob_bytes)
    res = os.path.join(out, "res")
    os.mkdir(res)
    r = subprocess.run(["flock", os.path.expanduser("~/cache/npu.lock"), os.path.join(OV, "infer_tool"), "-m",
                        os.path.join(out, "p.blob"), "-d", "NPU", "-i", os.path.join(out, "in.bin"), "-o", res, "-ip", "U8",
                        "-op", "U8"], capture_output=True, text=True, timeout=300, cwd=out)
    if r.returncode != 0 or not os.listdir(res):
        print(r.stdout[-1500:], r.stderr[-1500:])
        return None
    return np.fromfile(os.path.join(res, os.listdir(res)[0]), np.uint8)
