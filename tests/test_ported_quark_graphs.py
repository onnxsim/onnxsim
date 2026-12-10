"""Tests for the C++ ports in ``onnxsim/ported_quark_graphs.cpp``: the NPU CNN
rewrites (onnxsim/quark_npu.py), the AutoMixprecision mixer
(onnxsim/quark_mixing.py) and the preset graph builders
(onnxsim/quark_preset_graphs.py), through the pass registry and the Python
wrappers that now delegate to it. The expected values are the outputs of the
former pure-Python implementations."""

import json

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import quark_mixing as qmix
from onnxsim import quark_npu as npu
from onnxsim import quark_preset_graphs as qpg

PASSES = (
    "quark_simulate_dpu",
    "quark_adjust_quantize_info",
    "apply_npu_cnn_rewrites",
    "apply_extended_rewrites",
    "quark_mixer",
    "apply_fake_quant_int_constants",
    "apply_mixed_block_format",
    "requantize_biases_int8",
    "dedicate_qdq_pairs",
    "dedicate_dq_nodes",
    "quark_with_node_names",
)


def _model(body, initializer=(), opset=13, ir_version=8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _node(m, name):
    return next(n for n in m.graph.node if n.name == name)


def _init(m, name):
    return numpy_helper.to_array(next(t for t in m.graph.initializer if t.name == name))


def _npu_model():
    return _model(
        """g (float[1,4,8,8] X) => (float[1,4,8,8] Y, float[1,4,1,1] Z,
                                    float[1,4,4,4] A) {
             L = LeakyRelu<alpha: float = 0.1>(X)
             S = Sigmoid(L)
             Y = Identity(S)
             Z = GlobalAveragePool(S)
             A = AveragePool<kernel_shape: ints = [3,3], strides: ints = [2,2],
                             pads: ints = [1,1,0,0]>(S)
           }"""
    )


def _conv_model():
    return _model(
        """g (float[1,2,4,4] X) => (float[1,2,4,4] Y) {
             [conv] C = Conv<kernel_shape: ints = [1,1]>(X, W, B)
             [relu] R = Relu(C)
             [add] Y = Add(R, X)
           }""",
        [
            numpy_helper.from_array(
                np.array([0.5, -0.25, 1.0, 2.0], np.float32).reshape(2, 2, 1, 1), "W"
            ),
            numpy_helper.from_array(np.array([0.1, -0.2], np.float32), "B"),
        ],
    )


def test_passes_are_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert set(PASSES) <= names


# -- quark_npu ----------------------------------------------------------------


def test_simulate_dpu_rewrites():
    m = _npu_model()
    npu.simulate_dpu(m, lambda n: True, {}, value_info=False)  # in place
    leaky = next(n for n in m.graph.node if n.op_type == "LeakyRelu")
    assert onnx.helper.get_attribute_value(leaky.attribute[0]) == np.float32(26 / 256)
    assert "Sigmoid" not in _ops(m) and _ops(m).count("HardSigmoid") == 1
    scale = next(
        n for n in m.graph.node if n.op_type == "Constant" and n.output[0] == "A_Scale"
    )
    assert numpy_helper.to_array(scale.attribute[0].t) == np.float32(63 / 64)
    via_pass = onnxsim.run_pass(
        "quark_simulate_dpu", _npu_model(), value_info=False
    ).model
    assert via_pass == m


def test_simulate_dpu_should_simulate_and_flags():
    m = _npu_model()
    npu.simulate_dpu(
        m,
        lambda n: n.op_type != "LeakyRelu",
        {"ConvertSigmoidToHardSigmoid": False},
        value_info=False,
    )
    assert onnx.helper.get_attribute_value(m.graph.node[0].attribute[0]) == (
        np.float32(0.1)
    )
    assert "Sigmoid" in _ops(m)


def test_extended_rewrites_only_requested():
    out = npu.apply_extended_rewrites(
        _npu_model(), {"ConvertLeakyReluToDPUVersion": True}
    )
    assert "Sigmoid" in _ops(out)
    assert onnx.helper.get_attribute_value(out.graph.node[0].attribute[0]) == (
        np.float32(26 / 256)
    )


def test_softmax_dpu_nodes_returns_a_replacement():
    node = onnx.helper.make_node("Softmax", ["x"], ["y"], name="sm", axis=-1)
    nodes = npu.softmax_dpu_nodes(node, 13)
    assert nodes and nodes[-1].output[0] == "y"
    assert "Softmax" not in [n.op_type for n in nodes]


# -- quark_preset_graphs ------------------------------------------------------


def test_fake_quant_int_constants():
    out = qpg.apply_fake_quant_int_constants(_conv_model(), "bfloat16", "int8")
    assert _init(out, "W_scale") == np.float32(2 / 127)
    b = _init(out, "B_quantized")
    assert b.dtype == np.int32 and b.tolist() == [6, -13]
    assert _node(out, "B_DequantizeLinear").domain == "com.microsoft"
    xq = _node(out, "X_QuantizeLinear")
    assert (xq.op_type, xq.domain) == ("ExtendedQuantizeLinear", "com.amd.quark")
    via_pass = onnxsim.run_pass(
        "apply_fake_quant_int_constants", _conv_model(), act_dtype="bfloat16"
    ).model
    assert via_pass == out
    with pytest.raises(ValueError):
        qpg.apply_fake_quant_int_constants(_conv_model(), "bfloat16", "int4")


def test_mixed_block_format():
    out = qpg.apply_mixed_block_format(_conv_model(), "bfp16")
    fn = _node(out, "W_DequantizeLinear_Mixed_fn")
    assert (fn.op_type, fn.domain) == ("BFPQuantizeDequantize", "com.amd.quark")
    assert _node(out, "conv").input[2] == "B"
    assert "X_add_1_add_additional_ExtendedQuantizeLinear" in {
        n.name for n in out.graph.node
    }
    single = qpg.apply_mixed_block_format(_conv_model(), "bfp16", dual_nodes=False)
    assert "X_add_1_add_additional_ExtendedQuantizeLinear" not in {
        n.name for n in single.graph.node
    }


def _mixed():
    q = qpg.apply_fake_quant_int_constants(_conv_model(), "bfloat16", "int8")
    mixer = qmix.QuarkMixer(q, qmix.fake_ranges(q))
    prec = ("int8", True)
    spec = type(
        "Spec", (), {"inputs": prec, "weight": prec, "bias": None, "outputs": prec}
    )
    mixer.promote_node("conv", spec)
    mixer.promote_node("no_such_node", spec)  # ignored, like Quark
    return mixer, q


def test_quark_mixer():
    mixer, q = _mixed()
    out = mixer.result()
    assert mixer.promoted_tensors == {"X"}
    assert mixer.promoted_nodes == {"conv"}
    xq = _node(out, "X_QuantizeLinear")
    assert (xq.op_type, xq.domain) == ("QuantizeLinear", "")
    assert _init(out, "X_zero_point").dtype == np.int8
    np.testing.assert_allclose(_init(out, "X_scale"), 1 / 127, rtol=1e-6)
    spec = {"inputs": ["int8", True, False], "weight": ["int8", True, False]}
    spec.update(bias=None, outputs=["int8", True, False])
    res = onnxsim.run_pass(
        "quark_mixer",
        q,
        promotions=json.dumps([["conv", spec]]),
        ranges={k: list(v) for k, v in qmix.fake_ranges(q).items()},
    )
    assert res.model == out
    assert res.info["promoted_tensors"] == ["X"]
    assert res.info["promoted_nodes"] == ["conv"]


def test_quark_mixer_rejects_bad_mode():
    with pytest.raises(ValueError):
        qmix.QuarkMixer(_conv_model(), None, "no_such_mode")


def test_requantize_biases_int8():
    mixer, _ = _mixed()
    out = qpg.requantize_biases_int8(mixer.result(), _conv_model())
    dq = _node(out, "B_DequantizeLinear")
    assert dq.domain == "" and dq.input[0] == "B_quantized_quantized"
    assert _init(out, "B_quantized_quantized").dtype == np.int8
    with pytest.raises(KeyError):
        qpg.requantize_biases_int8(mixer.result(), _conv_model(), dtype="int4")


def test_dedicate_qdq_pairs():
    mixer, _ = _mixed()
    out = qpg.dedicate_qdq_pairs(mixer.result())
    names = [n.name for n in out.graph.node]
    assert "X_QuantizeLinear_1" in names and "X_QuantizeLinear_2" in names
    assert _node(out, "add").input[1] == "X_DequantizeLinear_Output_2"
    assert _node(out, "conv").input[0] == "X_DequantizeLinear_Output_1"


def _shared_weight_model():
    return _model(
        """g (float[1,2,4,4] X) => (float[1,2,4,4] Y, float[1,2,4,4] Z)
             <float[2,2,1,1] W = {1, 1, 1, 1}, float Ws = {0.5}, int8 Wz = {0}> {
             [q] Wqo = QuantizeLinear(W, Ws, Wz)
             [dq] Wd = DequantizeLinear(Wqo, Ws, Wz)
             [c1] Y = Conv<kernel_shape: ints = [1,1]>(X, Wd)
             [c2] Z = Conv<kernel_shape: ints = [1,1]>(X, Wd)
           }"""
    )


def test_dedicate_dq_nodes():
    out = qpg.dedicate_dq_nodes(_shared_weight_model())
    assert [n.name for n in out.graph.node] == ["q", "q_1", "dq", "dq_1", "c1", "c2"]
    assert _node(out, "c2").input[1] == "Wd_1"
    assert _node(out, "dq_1").input[0] == "Wqo_1"
    assert onnxsim.run_pass("dedicate_dq_nodes", _shared_weight_model()).model == out


def test_with_node_names():
    m = _shared_weight_model()
    assert qpg._with_node_names(m) is m  # already named: unchanged
    for n in m.graph.node:
        n.name = ""
    out = qpg._with_node_names(m)
    assert [n.name for n in out.graph.node] == [
        "QuantizeLinear_0",
        "DequantizeLinear_1",
        "Conv_2",
        "Conv_3",
    ]
