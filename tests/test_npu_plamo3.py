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
