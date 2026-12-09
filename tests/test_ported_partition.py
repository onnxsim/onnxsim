# SPDX-License-Identifier: Apache-2.0

"""The C++ ports in ``onnxsim/ported_partition.cpp``, through the pass
registry (``onnxsim.run_pass``) and through the Python wrappers that delegate
to it (``graph_partition``, ``partition_export``, ``drop_by_drop``)."""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim.drop_by_drop import (
    quantize_weight_only_drop_by_drop,
    select_drop_by_drop_prefix,
)
from onnxsim.graph_partition import CPU, partition_graph
from onnxsim.partition_export import EXPORT_DOMAIN, export_partitioned_model
from onnxsim.passes import run_model_pass


def _model(body, inputs, outputs, opset=20, ir_version=9):
    return parser.parse_model(
        f"""
        <ir_version: {ir_version}, opset_import: ["" : {opset}]>
        g ({inputs}) => ({outputs}) {{
          {body}
        }}
        """
    )


CONV_IN = "float[1, 8, 16, 16] x, float[8, 8, 3, 3] w"
CONV_OUT = "float[1, 8, 16, 16] y"
TENSOR = 1 * 8 * 16 * 16 * 4
CHAIN = (
    "c = Conv<pads=[1, 1, 1, 1]>(x, w)\n"
    "  a = Relu(c)\n"
    "  m = Mod<fmod=1>(a, two)\n"
    "  y = Cast<to=1>(m)"
)


def _chain():
    return _model(CHAIN, CONV_IN + ", float[1] two = {2.0}", CONV_OUT)


def _names():
    return {p["name"] for p in onnxsim.list_passes()}


def test_passes_are_registered():
    assert {
        "partition_graph",
        "export_partitioned_model",
        "quantize_weight_only_drop_by_drop",
        "select_drop_by_drop_prefix",
    } <= _names()


# --------------------------------------------------------------- partition


def test_partition_graph_pass_info():
    info = onnxsim.run_pass("partition_graph", _chain(), primary="webnn").info
    assert info["assignment"] == [[0, "webnn"], [1, "webnn"], [2, CPU], [3, CPU]]
    assert info["boundary_tensors"] == [["a", "webnn", CPU]]
    assert info["transfer_bytes"] == TENSOR
    assert info["heavy_on_primary"] == info["heavy_total"] == 1
    assert [p["node_indices"] for p in info["partitions"]] == [[0, 1], [2, 3]]
    assert info["hazards"] == []


def test_partition_graph_wrapper():
    plan = partition_graph(_chain(), "webnn")
    assert plan.counts() == {"webnn": 2, CPU: 2}
    assert plan.boundary_tensors == [("a", "webnn", CPU)]
    assert plan.transfer_bytes == TENSOR
    assert plan.nonconvex_partitions == 0


def test_symbolic_boundary_is_unsized():
    model = _model(
        "c = Conv<pads=[1, 1, 1, 1]>(x, w)\n  m = Mod<fmod=1>(c, two)\n  y = Relu(m)",
        "float[N, 8, 16, 16] x, float[8, 8, 3, 3] w, float[1] two = {2.0}",
        "float[N, 8, 16, 16] y",
    )
    plan = partition_graph(model, "webnn")
    assert plan.boundary_tensors == [("c", "webnn", CPU)]
    assert plan.transfer_bytes is None


def test_webnn_dynamic_reshape_is_a_hazard():
    model = _model(
        "s = Shape(r)\n  y = Reshape(x, s)",
        "float[2, 8] x, float[4, 4] r",
        "float[4, 4] y",
    )
    plan = partition_graph(model, "webnn", ["webgpu"])
    assert plan.hazards == [1]
    assert plan.assignment[1] == "webgpu"


def test_webgpu_resize_align_corners_downsample_is_a_hazard():
    model = _model(
        'y = Resize<coordinate_transformation_mode="align_corners">(x, roi, sc)',
        "float[1, 1, 8, 8] x, float[0] roi = {}, float[4] sc = {1.0, 1.0, 0.5, 0.5}",
        "float[1, 1, 4, 4] y",
    )
    assert partition_graph(model, "webgpu").hazards == [0]


def test_unknown_device_raises():
    with pytest.raises(ValueError, match="unknown device"):
        partition_graph(_chain(), "tpu")


# ----------------------------------------------------------------- export


def test_export_pass_and_wrapper_agree():
    model = _chain()
    out, info = run_model_pass("export_partitioned_model", model, primary="webnn")
    result = export_partitioned_model(model, "webnn")
    assert out.SerializeToString() == result.model.SerializeToString()
    assert [f["name"] for f in info["functions"]] == [
        "webnn_partition_0",
        "cpu_partition_1",
    ]
    assert [f.name for f in result.functions] == [
        "webnn_partition_0",
        "cpu_partition_1",
    ]
    assert all(n.domain == EXPORT_DOMAIN for n in out.graph.node)
    onnx.checker.check_model(out, full_check=True)


def test_export_runs_like_the_original():
    model = _chain()
    feeds = {
        "x": np.random.default_rng(0)
        .standard_normal((1, 8, 16, 16))
        .astype(np.float32),
        "w": np.random.default_rng(1).standard_normal((8, 8, 3, 3)).astype(np.float32),
    }
    expected = ReferenceEvaluator(model).run(None, feeds)
    actual = ReferenceEvaluator(export_partitioned_model(model, "webnn").model).run(
        None, feeds
    )
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-6, atol=1e-6)


def test_export_skips_small_and_nonconvex_regions():
    small = export_partitioned_model(_chain(), "webnn", min_nodes=3)
    assert small.functions == ()
    assert small.inline_nodes == 4
    assert [s[2] for s in small.skipped] == ["fewer than 3 nodes"] * 2

    nonconvex = _model(
        "c = Conv<pads=[1, 1, 1, 1]>(x, w)\n  m = Mod<fmod=1>(c, two)\n  y = Mul(c, m)",
        CONV_IN + ", float[1] two = {2.0}",
        CONV_OUT,
    )
    r = export_partitioned_model(nonconvex, "webnn", min_nodes=1)
    assert ("webnn", (0, 2), "non-convex region") in r.skipped
    assert [f.device for f in r.functions] == ["cpu"]


def test_export_raises_ir_version_for_functions():
    model = _model(CHAIN, CONV_IN + ", float[1] two = {2.0}", CONV_OUT, ir_version=7)
    assert export_partitioned_model(model, "webnn").model.ir_version == 8


# ----------------------------------------------------------- drop-by-drop


def _matmul(K=32, N=8, seed=0, gemm_trans_b=False):
    rng = np.random.default_rng(seed)
    if gemm_trans_b:
        w = rng.standard_normal((N, K)).astype(np.float32)
        body = "Y = Gemm<transB=1>(X, W)"
    else:
        w = rng.standard_normal((K, N)).astype(np.float32)
        body = "Y = MatMul(X, W)"
    model = _model(body, f"float[2, {K}] X", f"float[2, {N}] Y", opset=13, ir_version=8)
    model.graph.initializer.append(numpy_helper.from_array(w, "W"))
    return model, w


def _const_value(model, name):
    """Evaluate tensor ``name`` (it only depends on initializers)."""
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.append(onnx.ValueInfoProto(name=name))
    feeds = {
        i.name: np.zeros(
            [d.dim_value for d in i.type.tensor_type.shape.dim], np.float32
        )
        for i in model.graph.input
    }
    return ReferenceEvaluator(probe).run([name], feeds)[0]


def test_drop_by_drop_pass_matches_wrapper():
    model, _ = _matmul()
    out, info = run_model_pass(
        "quantize_weight_only_drop_by_drop",
        model,
        group_dim=8,
        num_codebooks=3,
        codebook_size=16,
        seed=4,
    )
    assert info == {"layers": 1}
    wrapped = quantize_weight_only_drop_by_drop(
        model, group_dim=8, num_codebooks=3, codebook_size=16, seed=4
    )
    assert out.SerializeToString() == wrapped.SerializeToString()
    ops = [n.op_type for n in out.graph.node]
    assert ops == ["Gather"] * 3 + [
        "Identity",
        "Add",
        "Add",
        "Reshape",
        "Transpose",
        "MatMul",
    ]
    assert out.graph.node[-1].input[1] == "W_dbd_transposed"


def test_drop_by_drop_prefixes_improve_and_select_retargets():
    model, w = _matmul(seed=3)
    q = quantize_weight_only_drop_by_drop(
        model, group_dim=8, num_codebooks=4, codebook_size=16, seed=5
    )
    errors = []
    for k in range(1, 5):
        sel = select_drop_by_drop_prefix(q, k)
        reshape = next(n for n in sel.graph.node if n.name == "W_dbd_reshape_node")
        assert reshape.input[0] == f"W_dbd_partial{k}"
        rec = _const_value(sel, "W_dbd_transposed")
        errors.append(float(np.sum((rec - w) ** 2)))
    assert all(b <= a + 1e-6 for a, b in zip(errors, errors[1:]))


def test_drop_by_drop_gemm_trans_b_has_no_transpose():
    model, w = _matmul(gemm_trans_b=True, seed=2)
    q = quantize_weight_only_drop_by_drop(model, group_dim=8, codebook_size=16, seed=2)
    assert "Transpose" not in [n.op_type for n in q.graph.node]
    rec = _const_value(q, "W_dbd_unblocked")
    assert rec.shape == w.shape


def test_drop_by_drop_is_deterministic_per_seed():
    model, _ = _matmul(seed=1)
    a = quantize_weight_only_drop_by_drop(model, codebook_size=8, seed=11)
    b = quantize_weight_only_drop_by_drop(model, codebook_size=8, seed=11)
    c = quantize_weight_only_drop_by_drop(model, codebook_size=8, seed=12)
    assert a.SerializeToString() == b.SerializeToString()
    assert a.SerializeToString() != c.SerializeToString()


def test_drop_by_drop_skips_non_divisible_k():
    model, _ = _matmul(K=20, N=4)
    q = quantize_weight_only_drop_by_drop(model, group_dim=8)
    assert q.SerializeToString() == model.SerializeToString()


def test_select_prefix_rejects_out_of_range_k():
    model, _ = _matmul()
    q = quantize_weight_only_drop_by_drop(model, num_codebooks=2, codebook_size=8)
    with pytest.raises(ValueError):
        select_drop_by_drop_prefix(q, 0)
    with pytest.raises(ValueError, match="exceeds"):
        select_drop_by_drop_prefix(q, 3)
    with pytest.raises(ValueError):
        onnxsim.run_pass("select_drop_by_drop_prefix", q, k=0)
