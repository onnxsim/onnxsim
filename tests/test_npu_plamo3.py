"""scripts/npu/plamo3/plamo3_npu.py: moving PLaMo 3's opset-17 layer graphs to opset 21 (for INT4 weights) keeps what they
compute. From opset 18 ReduceMean takes its axes as an input and Split without sizes needs num_outputs; raising only the
version number made OpenVINO average every RMSNorm over all axes (onnx's reference evaluator still reads the old attribute,
so it cannot show that failure)."""

import os
import sys

import numpy as np
import onnx
from onnx import parser
from onnx.reference import ReferenceEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "npu", "plamo3"))
import plamo3_npu as P  # noqa: E402

# an RMS norm over the last axis, then an equal split of the result in two
BODY = """
<ir_version: 9, opset_import: ["" : 17]>
g (float[2, 8] x) => (float[2, 4] a, float[2, 4] b) {
    sq = Mul(x, x)
    m = ReduceMean<axes = [-1], keepdims = 1>(sq)
    r = Sqrt(m)
    y = Div(x, r)
    a, b = Split<axis = -1>(y)
}
"""


def run(model, x):
    a, b = ReferenceEvaluator(model).run(None, {"x": x})
    return np.concatenate([a, b], axis=-1)


def test_to_opset21_keeps_the_graph():
    x = np.random.default_rng(0).standard_normal((2, 8)).astype(np.float32)
    model = parser.parse_model(BODY)
    want = run(model, x)
    np.testing.assert_allclose(
        want, x / np.sqrt((x * x).mean(-1, keepdims=True)), rtol=1e-6
    )

    converted = parser.parse_model(BODY)
    P.to_opset21(converted)
    onnx.checker.check_model(converted)
    assert converted.opset_import[0].version == 21
    np.testing.assert_allclose(run(converted, x), want, rtol=1e-6)


def test_int4_dequantize_packs_like_onnx():
    """The INT4 initializer is packed with numpy (a list of 275M codes for the LM head would not fit the host); it must
    read back as onnx's own packing does, odd element counts included."""
    from onnx import TensorProto, helper, numpy_helper

    q = np.random.default_rng(0).integers(-8, 8, (7, 5)).astype(np.int8)

    class Builder:
        inits = []

        def const(self, name, array):
            return name

        def node(self, *args, **kwargs):
            return "w"

    b = Builder()
    P.int4_dequantize(b, "x", q, np.ones((1, 5), np.float32))
    ours = numpy_helper.to_array(b.inits[0])
    theirs = numpy_helper.to_array(
        helper.make_tensor("x", TensorProto.INT4, [7, 5], q.flatten().tolist())
    )
    np.testing.assert_array_equal(ours, q)
    np.testing.assert_array_equal(ours, theirs)
