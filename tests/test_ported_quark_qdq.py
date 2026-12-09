"""Tests for the C++ ports in ``onnxsim/ported_quark_qdq.cpp``: Quark's node
order and marking walk (onnxsim/quark_marking.py), the boundary quantizer pairs
(onnxsim/quark_boundary_qdq.py) and the fake-quantization graph
(onnxsim/quark_fakequant_graph.py), through the pass registry and the Python
wrappers that now delegate to it."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, numpy_helper, parser

import onnxsim
from onnxsim import quark_marking as qm
from onnxsim.quark_boundary_qdq import insert_boundary_quant_nodes
from onnxsim.quark_fakequant_graph import apply_fake_quant_format

RNG = np.random.default_rng(0)
PASSES = (
    "quark_node_order",
    "quark_sorted",
    "quark_qdq_sorted",
    "quark_skipped_nodes",
    "insert_boundary_quant_nodes",
    "apply_fake_quant_format",
)


def _model(body, initializer=(), opset=17, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    return model


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _w(shape, name):
    return numpy_helper.from_array(RNG.standard_normal(shape).astype(np.float32), name)


def test_passes_are_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert set(PASSES) <= names


# -- quark_marking ------------------------------------------------------------


def test_node_order_seeds_on_alphabetical_input_names():
    m = _model(
        """g (float[2] b, float[2] a) => (float[2] y) {
             [n_a] u = Relu(b)
             [n_b] v = Relu(a)
             [n_c] y = Add(u, v)
           }"""
    )
    assert [n.name for n in qm.quark_node_order(m)] == ["n_b", "n_a", "n_c"]
    assert [n.name for n in qm.quark_sorted(m).graph.node] == ["n_b", "n_a", "n_c"]
    info = onnxsim.run_pass("quark_node_order", m).info
    assert info == {"order": [1, 0, 2], "is_dag": True}
    out = onnxsim.run_pass("quark_sorted", m).model
    assert out == qm.quark_sorted(m)
    copy = onnx.ModelProto()
    copy.CopyFrom(m)
    qm.quark_sort_inplace(copy)
    assert copy == out


def test_node_order_raises_on_a_cycle():
    m = _model(
        """g (float[2] x) => (float[2] y) {
             a = Add(x, b)
             b = Relu(a)
             y = Relu(b)
           }"""
    )
    with pytest.raises(ValueError, match="DAG"):
        qm.quark_node_order(m)
    assert qm.quark_sorted(m) == m
    assert onnxsim.run_pass("quark_node_order", m).info["is_dag"] is False


def test_qdq_sorted_uses_quark_parameter_names():
    m = _model(
        """g (float[2] x) => (float[2] y)
           <int8[2] w = {1, 2}, float s = {0.5}, int8 z = {0}, float xs = {0.1},
            int8 xz = {0}> {
             q = QuantizeLinear(x, xs, xz)
             d = DequantizeLinear(q, xs, xz)
             wd = DequantizeLinear(w, s, z)
             y = Mul(d, wd)
           }"""
    )
    names = qm._quark_names(m)
    assert names == {
        "xs": "x_scale",
        "xz": "x_zero_point",
        "w": "w_quantized",
        "s": "w_scale",
        "z": "w_zero_point",
    }
    # "w_quantized" sorts after "x" and before ... : the weight DQ is released
    # by its renamed initializers, the Q by x
    got = qm.quark_qdq_sorted(m)
    assert got == onnxsim.run_pass("quark_qdq_sorted", m).model
    assert _ops(got) == [
        "DequantizeLinear",
        "QuantizeLinear",
        "DequantizeLinear",
        "Mul",
    ]


def _relu_conv(body):
    lo = numpy_helper.from_array(np.array(0.0, np.float32), "lo")
    hi = numpy_helper.from_array(np.array(6.0, np.float32), "hi")
    return _model(
        f"g (float[1,4,2,2] x) => (float[1,4,2,2] y) {{ {body} }}",
        [lo, hi, _w((4, 4, 1, 1), "w")],
    )


def test_skipped_nodes_follow_the_marking_order():
    types = qm.quark_op_types(True)
    assert qm.skipped_nodes(_relu_conv("[r] t = Relu(x)\n y = Conv(t, w)"), types) == {
        "r"
    }
    assert (
        qm.skipped_nodes(
            _relu_conv("[c] u = Conv(x, w)\n [r] t = Relu(x)\n y = Add(u, t)"), types
        )
        == set()
    )
    hs = _relu_conv("[h] t = HardSigmoid<alpha=0.2>(x)\n y = Conv(t, w)")
    assert qm.skipped_nodes(hs, types) == {"h"}
    assert qm.skipped_nodes(hs, types, npu_registry=False) == set()
    tr = _relu_conv("[p] t = Transpose<perm=[0,1,3,2]>(x)\n y = Conv(t, w)")
    assert qm.skipped_nodes(tr, types) == set()
    assert qm.skipped_nodes(tr, types, force_no_input_check=False) == {"p"}
    marked = []
    qm.skipped_nodes(
        _relu_conv("t = Clip(x, lo, hi)\n y = Conv(t, w)"), None, marked_out=marked
    )
    # (the unmarked Clip marks nothing; the Conv its input, weight and output)
    assert marked == ["t", "w", "y"]


def test_skipped_nodes_with_an_explicit_order_and_the_registry():
    m = _relu_conv("[c] u = Conv(x, w)\n [r] t = Relu(x)\n y = Add(u, t)")
    reverse = list(reversed(m.graph.node))
    assert qm.skipped_nodes(m, {"Relu", "Conv"}, order=reverse) == {"r"}
    info = onnxsim.run_pass(
        "quark_skipped_nodes", m, op_types=["Relu", "Conv"], unquantized_ops=["Conv"]
    ).info
    assert info == {"skipped": ["c", "r"], "marked": []}


# -- quark_boundary_qdq ---------------------------------------------------------

_BOUNDARY = """g (float[2] x) => (float[2] y)
   <float xs = {0.1}, int8 xz = {0}, float ys = {0.2}, uint8 yz = {128}> {
     [qa] qx = QuantizeLinear(x, xs, xz)
     [da] dx = DequantizeLinear(qx, xs, xz)
     [mm] t = Relu(dx)
     [qb] qt = QuantizeLinear(t, ys, yz)
     [db] y = DequantizeLinear(qt, ys, yz)
   }"""


def _ranges(table):
    return lambda name: table.get(name)


def test_boundary_pair_in_front_of_a_differing_quantizer():
    m = _model(_BOUNDARY, opset=13)
    out = insert_boundary_quant_nodes(
        m, _ranges({"x": (-1.0, 3.0), "t": (0.0, 2.55)}), ["dx"], ["mm"]
    )
    assert len(out.graph.node) == 7
    inits = {t.name: numpy_helper.to_array(t) for t in out.graph.initializer}
    # the promoted Relu's int8 (symmetric) template, scale over [0, 2.55]
    rmax = np.float32(2.55)
    assert inits["t_additional_scale"] == np.float32(np.float64(rmax + rmax) / 254.0)
    assert inits["t_additional_zero_point"].dtype == np.int8
    qb = next(n for n in out.graph.node if n.name == "qb")
    assert qb.input[0] == "t_mm_0_qb_additional_DequantizeLinear_output"
    same = onnxsim.run_pass(
        "insert_boundary_quant_nodes",
        m,
        ranges={"x": [-1.0, 3.0], "t": [0.0, 2.55]},
        promoted_tensors=["dx"],
        promoted_nodes=["mm"],
    )
    assert same.model == out and same.info == {"inserted": 1}


def test_boundary_without_ranges_keeps_the_template_parameters():
    m = _model(_BOUNDARY, opset=13)
    out = insert_boundary_quant_nodes(m, None, ["dx"], ["mm"])
    new_q = next(
        n for n in out.graph.node if n.name.endswith("additional_QuantizeLinear")
    )
    assert list(new_q.input[1:]) == ["xs", "xz"]
    assert len(out.graph.initializer) == len(m.graph.initializer)


def test_boundary_float16_ranges_and_nan():
    m = _model(_BOUNDARY, opset=13)
    out = insert_boundary_quant_nodes(
        m, _ranges({"t": (np.float16(0.0), np.float16(2.55))}), ["dx"], ["mm"]
    )
    s = numpy_helper.to_array(
        next(t for t in out.graph.initializer if t.name == "t_additional_scale")
    )
    hi = np.float16(2.55)
    assert s == np.float32(np.float16(np.float64(hi + hi) / 254.0))
    with pytest.raises(ValueError, match="NaN"):
        insert_boundary_quant_nodes(
            m, _ranges({"t": (float("nan"), 1.0)}), ["dx"], ["mm"]
        )


def test_boundary_nothing_promoted_is_a_no_op():
    m = _model(_BOUNDARY, opset=13)
    assert insert_boundary_quant_nodes(m, _ranges({})) == m


# -- quark_fakequant_graph ------------------------------------------------------


def _conv_relu(opset=17):
    return _model(
        """g (float[1,4,8,8] x) => (float[1,4,8,8] y) {
             [c] t = Conv(x, w, b)
             [r] y = Relu(t)
           }""",
        [_w((4, 4, 1, 1), "w"), _w((4,), "b")],
        opset=opset,
    )


def _attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def test_block_format_nodes_and_axes():
    m = _conv_relu()
    out = apply_fake_quant_format(m, "bfp16")
    nodes = {
        n.input[0]: n for n in out.graph.node if n.op_type == "BFPQuantizeDequantize"
    }
    # (the graph output y keeps its name: its producer writes y_QuantizeLinear_Input)
    assert set(nodes) == {"x", "w", "b", "t", "y_QuantizeLinear_Input"}
    assert _attrs(nodes["b"])["axis"] == 0 and _attrs(nodes["w"])["axis"] == 1
    assert _attrs(nodes["w"])["bfp_method"] == b"to_bfp"
    assert any(o.domain == "com.amd.quark" for o in out.opset_import)
    conv = next(n for n in out.graph.node if n.op_type == "Conv")
    assert list(conv.input) == [
        "x_DequantizeLinear_Output",
        "w_DequantizeLinear_Output",
        "b_DequantizeLinear_Output",
    ]
    reg = onnxsim.run_pass("apply_fake_quant_format", m, dtype="bfp16")
    assert reg.model == out and reg.info == {"fold": []}


def test_attr_overrides_and_matmul_axes():
    m = _model(
        "g (float[2,8] x) => (float[2,3] y) { y = MatMul(x, w) }", [_w((8, 3), "w")]
    )
    out = apply_fake_quant_format(
        m,
        "mxint8",
        attr_overrides={"MXQuantizeDequantize": {"rounding_mode": 0, "axis": 7}},
    )
    nodes = {n.input[0]: n for n in out.graph.node}
    assert _attrs(nodes["x"])["axis"] == -1
    assert _attrs(nodes["w"])["axis"] == 0  # rank 2 constant B: rank - 2
    assert _attrs(nodes["w"])["rounding_mode"] == 0
    assert _attrs(nodes["w"])["element_dtype"] == b"int8"


def test_half_pairs_skip_a_fused_activation_input():
    out = apply_fake_quant_format(_conv_relu(), "bfloat16")
    pairs = [
        n.input[0] for n in out.graph.node if n.op_type == "ExtendedQuantizeLinear"
    ]
    assert "t" not in pairs and "x" in pairs
    zp = next(t for t in out.graph.initializer if t.name == "x_zero_point")
    assert zp.data_type == TensorProto.BFLOAT16
    kept = apply_fake_quant_format(_conv_relu(), "float16", remove_after=[])
    assert "t" in [
        n.input[0] for n in kept.graph.node if n.op_type == "ExtendedQuantizeLinear"
    ]


def test_folding_is_done_by_the_wrapper():
    m = _conv_relu()

    def fold(a, axis):
        return np.full_like(a, float(axis))

    out = apply_fake_quant_format(m, "mx6", fold_weights=True, fold_fn=fold)
    inits = {t.name: numpy_helper.to_array(t) for t in out.graph.initializer}
    assert (inits["w"] == 1).all() and (inits["b"] == 0).all()
    assert not any(n.input[0] in ("w", "b") for n in out.graph.node if n.input)
    info = onnxsim.run_pass(
        "apply_fake_quant_format", m, dtype="mx6", fold_weights=True
    ).info
    assert info == {"fold": [["w", 1], ["b", 0]]}
    with pytest.raises(ValueError, match="fold_fn"):
        apply_fake_quant_format(m, "mx6", activations=False)


def test_marking_shares_data_movement_parameters_and_drops_unused():
    m = _model(
        """g (float[1,4,8,8] x) => (float[1,4,8,8] y) {
             t = Conv(x, w)
             y = Transpose<perm=[0,1,3,2]>(t)
           }""",
        [_w((4, 4, 1, 1), "w"), _w((2,), "unused")],
    )
    out = apply_fake_quant_format(
        m,
        "float16",
        marking={"op_types": ["Conv", "Transpose"], "force_no_input_check": True},
    )
    names = {t.name for t in out.graph.initializer}
    assert "unused" not in names and "y_scale" not in names
    q_y = next(n for n in out.graph.node if n.name == "y_QuantizeLinear")
    assert list(q_y.input[1:]) == ["t_scale", "t_zero_point"]


def test_invalid_formats_raise():
    with pytest.raises(ValueError, match="block format"):
        apply_fake_quant_format(_conv_relu(), "int3")
    with pytest.raises(ValueError):
        onnxsim.run_pass("apply_fake_quant_format", _conv_relu(), dtype="int3")
    with pytest.raises(ValueError, match="folding"):
        apply_fake_quant_format(
            _conv_relu(), "bfp16", const_dtype="mx6", fold_weights=True
        )
