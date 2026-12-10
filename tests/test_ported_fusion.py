# SPDX-License-Identifier: Apache-2.0

"""The fusion_candidates, outline_residual_add_norm and fusion_error_bound passes
(onnxsim/ported_fusion.cpp), through ``onnxsim.run_pass`` and through the Python
wrappers in fusion_advisor, local_function_fusion and fusion_error."""

import json
import math

import pytest
import sympy
from onnx import parser

import onnxsim
from onnxsim import fusion_advisor, fusion_error, local_function_fusion
from onnxsim.local_function_fusion import LOCAL_DOMAIN
from onnxsim.passes import run_model_pass

NAMES = ("fusion_candidates", "outline_residual_add_norm", "fusion_error_bound")


def _model(body, inputs, outputs, opset=17, ir_version=9):
    return parser.parse_model(
        f"""
        <ir_version: {ir_version}, opset_import: ["" : {opset}]>
        g ({inputs}) => ({outputs}) {{
          {body}
        }}
        """
    )


def _residual(shape="[2, 4, 8]", axis=-1, bias=True):
    scale_shape = "[8]" if axis in (-1, 2) else "[4, 8]"
    extra = f", float{scale_shape} b" if bias else ""
    return _model(
        f"sum = Add(x, skip)\ny = LayerNormalization<axis={axis}>(sum, s{', b' if bias else ''})",
        f"float{shape} x, float{shape} skip, float{scale_shape} s{extra}",
        f"float{shape} y",
    )


def _ranged(model, lo=-1.0, hi=1.0):
    entry = model.metadata_props.add()
    entry.key = "onnxsim.range.x"
    entry.value = json.dumps({"min": lo, "max": hi})
    return model


def test_passes_are_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert set(NAMES) <= names


# --------------------------------------------------------------------------
# fusion_candidates


def test_candidates_pass_info():
    model = _model(
        "t1 = Add(a, b)\nt2 = Mul(t1, a)\ny = Sigmoid(t2)",
        "float[batch, 64] a, float[batch, 64] b",
        "float[batch, 64] y",
    )
    res = onnxsim.run_pass("fusion_candidates", model)
    assert res.model is None
    (cand,) = res.info["candidates"]
    assert cand["kind"] == "elementwise_chain"
    assert cand["op_types"] == ["Add", "Mul", "Sigmoid"]
    assert cand["tensors"] == ["t1", "t2"]
    # 2 * (t1 + t2) = 2 * 2 * batch * 64 * 4 bytes, as [[coeff, [dims]]]
    assert cand["bytes_saved"] == [[1024, ["batch"]]]


def test_candidates_wrapper_rebuilds_dataclasses():
    model = _model(
        "t1 = Add(a, b)\nt2 = Mul(t1, a)\ny = Sigmoid(t2)",
        "float[batch, 64] a, float[batch, 64] b",
        "float[batch, 64] y",
    )
    (cand,) = fusion_advisor.fusion_candidates(model)
    assert isinstance(cand, fusion_advisor.FusionCandidate)
    assert cand.op_types == ("Add", "Mul", "Sigmoid")
    batch = sympy.Symbol("batch", positive=True, integer=True)
    assert sympy.expand(cand.bytes_saved - 1024 * batch) == 0
    assert fusion_advisor.should_fuse(cand) is None


def test_candidates_residual_and_masked_softmax():
    model = _model(
        "sum = Add(x, skip)\nn = LayerNormalization(sum, s)\n"
        "w = Where(m, n, x)\ny = Softmax(w)",
        "float[2, 8] x, float[2, 8] skip, float[8] s, bool[2, 8] m",
        "float[2, 8] y, float[2, 8] w",
        opset=20,
    )
    cands = fusion_advisor.fusion_candidates(model)
    by_kind = {c.kind: c for c in cands}
    # 64-byte sum: written once, read twice by the norm
    assert by_kind["residual_add_norm"].bytes_saved == 3 * 64
    # w is a graph output: it stays in memory, only the two reads go
    assert by_kind["masked_softmax"].bytes_saved == 2 * 64
    assert by_kind["masked_softmax"].tensors == ("w",)


def test_candidates_gridsample_saving():
    # The decomposed GridSample moves 1,618,944 bytes, the fused op 329,728.
    model = _model(
        'Y = GridSample<mode="bilinear", padding_mode="zeros", align_corners=0>(X, grid)',
        "float[1, 64, 32, 32] X, float[1, 16, 16, 2] grid",
        "float[1, 64, 16, 16] Y",
        opset=20,
        ir_version=10,
    )
    (cand,) = fusion_advisor.fusion_candidates(model)
    assert cand.kind == "gridsample_fusion"
    assert cand.tensors == ("X", "grid")
    assert cand.bytes_saved == 1618944 - 329728


def test_candidates_in_control_flow_body():
    model = _model(
        "y = If(c) <then_branch = t () => (float[4] r) { u = Add(a, a)\n r = Relu(u) },"
        " else_branch = e () => (float[4] q) { q = Neg(a) }>",
        "bool c, float[4] a",
        "float[4] y",
    )
    (cand,) = fusion_advisor.fusion_candidates(model)
    assert cand.op_types == ("Add", "Relu")
    assert cand.bytes_saved == 2 * 16


# --------------------------------------------------------------------------
# outline_residual_add_norm


def test_outline_pass_and_wrapper_agree():
    model = _residual()
    out, info = run_model_pass("outline_residual_add_norm", model)
    assert info == {"saved_bytes": [[[768, []]]]}
    res = local_function_fusion.outline_residual_add_norm(model)
    assert res.saved_bytes == (768,) and res.count == 1
    assert res.model.SerializeToString() == out.SerializeToString()
    (call,) = res.model.graph.node
    assert call.domain == LOCAL_DOMAIN and call.op_type == "ResidualAddNorm_0"
    assert list(call.input) == ["x", "skip", "s", "b"]
    (func,) = res.model.functions
    assert [n.op_type for n in func.node] == ["Add", "LayerNormalization"]
    assert any(o.domain == LOCAL_DOMAIN for o in res.model.opset_import)


def test_outline_threshold_and_fused_target_gate():
    model = _residual()
    assert local_function_fusion.outline_residual_add_norm(model, 769).count == 0
    assert local_function_fusion.outline_residual_add_norm(model, 768).count == 1
    axis1 = _residual(axis=1, bias=False)
    assert local_function_fusion.outline_residual_add_norm(axis1).count == 0
    res = local_function_fusion.outline_residual_add_norm(
        axis1, require_fused_target=False
    )
    assert res.count == 1


def test_outline_symbolic_saving():
    model = _residual("[n, 4, 8]", bias=False)
    res = local_function_fusion.outline_residual_add_norm(
        model, require_fused_target=False
    )
    n = sympy.Symbol("n", positive=True, integer=True)
    (saved,) = res.saved_bytes
    assert sympy.expand(saved - 384 * n) == 0
    # every n >= 1 clears 100 bytes; 10**6 is undecidable, as sympy says
    assert local_function_fusion.outline_residual_add_norm(model, 100, False).count == 1
    with pytest.raises(TypeError, match="cannot determine truth value"):
        local_function_fusion.outline_residual_add_norm(model, 10**6, False)


def test_outline_needs_a_default_opset():
    model = _residual()
    model.opset_import[0].domain = "other"
    with pytest.raises(ValueError, match="no default ONNX opset import"):
        local_function_fusion.outline_residual_add_norm(model)


# --------------------------------------------------------------------------
# fusion_error_bound


def _scale_pair():
    orig = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 15]>
        g (float[4] x) => (float[4] y) <float a = {3.0}, float b = {0.1}> {
          t = Mul(x, a)
          y = Mul(t, b)
        }
        """
    )
    fused = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 15]>
        g (float[4] x) => (float[4] y) <float c = {0.3}> {
          y = Mul(x, c)
        }
        """
    )
    return orig, fused


def test_error_bound_pass_and_wrapper_agree():
    orig, fused = _scale_pair()
    res = onnxsim.run_pass(
        "fusion_error_bound", _ranged(orig), _ranged(fused), precision="fp32"
    )
    info = res.info
    assert info["output_order"] == ["y"]
    out = fusion_error.fusion_error_bound(
        *_scale_pair(), input_ranges={"x": (-1.0, 1.0)}
    )
    y = out["outputs"]["y"]
    assert y["absolute"] == info["outputs"]["y"]["absolute"]
    assert 0 < y["absolute"] < 1e-5
    assert y["absolute"] == (
        y["real_difference"] + y["roundoff_original"] + y["roundoff_fused"]
    )
    assert out["worst_absolute"] == y["absolute"]
    assert out["worst_ulps"] == y["ulps"] > 0
    assert out["notes"] == info["notes"]


def test_error_bound_without_box_is_infinite():
    orig, fused = _scale_pair()
    info = onnxsim.run_pass("fusion_error_bound", orig, fused).info
    assert info["worst_absolute"] == "inf"
    out = fusion_error.fusion_error_bound(orig, fused)
    assert math.isinf(out["worst_absolute"])


def test_error_bound_rejects_bad_arguments():
    orig, fused = _scale_pair()
    with pytest.raises(ValueError, match="unknown precision 'fp64'"):
        fusion_error.fusion_error_bound(orig, fused, precision="fp64")
    fused.graph.output[0].name = "z"
    fused.graph.node[0].output[0] = "z"
    with pytest.raises(ValueError, match=r"graph outputs differ: \['y'\] vs \['z'\]"):
        fusion_error.fusion_error_bound(orig, fused)
