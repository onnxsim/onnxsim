"""Tests for the NeRF-shaped op coverage added to the exporters.

Three additions, all aimed at graphs that torch emits for NeRF / novel-view-
synthesis models, and all three were previously refused by every hand-written
exporter:

* ``onnxsim/einsum_decompose.py`` -- rewrites batched-matrix-multiply
  ``Einsum`` into ``Transpose``/``MatMul`` before lowering, so Core ML, TFLite
  and WebNN all gain einsum support from one implementation. Lives at the ONNX
  level rather than inside each exporter's op table, so the coverage is shared
  and is testable without coremltools/TensorFlow installed.
* ``Sin``/``Cos`` on TFLite -- the sine/cosine positional-encoding head.
* ``GridSample`` on Core ML -- the sampling/warping op.

The einsum decomposition is the bulk of this file and needs nothing but
onnx/onnxruntime. The Core ML GridSample lowering is checked numerically via
MIL's own constant folding (the ``_mil_const_value`` trick already used by
``test_coreml_export.py``), so it needs coremltools but not a Core ML runtime.
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, parser

try:
    from onnxsim.einsum_decompose import decompose_einsum
except ImportError:  # the installed onnxsim predates einsum_decompose; load it
    # straight from the source tree so these tests exercise the working copy.
    import importlib.util as _ilu
    import pathlib as _pl

    _spec = _ilu.spec_from_file_location(
        "einsum_decompose",
        str(
            _pl.Path(__file__).resolve().parents[1] / "onnxsim" / "einsum_decompose.py"
        ),
    )
    assert _spec is not None and _spec.loader is not None
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    decompose_einsum = _mod.decompose_einsum
    opt_einsum = _mod.opt_einsum
else:
    import onnxsim.einsum_decompose as _mod

    opt_einsum = _mod.opt_einsum

needs_opt_einsum = pytest.mark.skipif(
    opt_einsum is None, reason="opt_einsum is not installed"
)

F = TensorProto.FLOAT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _model(body: str, initializer=(), opset: int = 17, ir_version: int = 8):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    onnx.checker.check_model(model)
    return model


def _einsum_model(equation: str, shape1, shape2, value1=None, value2=None):
    """A two-operand ``Einsum`` with the output shape derived from the equation.

    Built with ``onnx.helper`` rather than the text format because the text
    format has no spelling for a string attribute such as ``equation``.
    """
    from onnx import helper

    lhs, out = equation.split("->")
    term1, term2 = lhs.split(",")
    dims = {
        **{c: d for c, d in zip(term1, shape1)},
        **{c: d for c, d in zip(term2, shape2)},
    }
    out_shape = [dims[c] for c in out]
    graph = helper.make_graph(
        [helper.make_node("Einsum", ["A", "B"], ["C"], equation=equation)],
        "einsum",
        [
            helper.make_tensor_value_info("A", F, list(shape1)),
            helper.make_tensor_value_info("B", F, list(shape2)),
        ],
        [helper.make_tensor_value_info("C", F, out_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return model


def _run(model, feed):
    return ort.InferenceSession(model.SerializeToString()).run(None, feed)


def _assert_same_result(original, rewritten, feed):
    """The rewritten graph must be a valid ONNX model producing the same values."""
    onnx.shape_inference.infer_shapes(rewritten, strict_mode=True)
    onnx.checker.check_model(rewritten, full_check=True)
    expected = _run(original, feed)
    actual = _run(rewritten, feed)
    assert len(actual) == len(expected)
    for a, b in zip(expected, actual):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# Einsum decomposition
# ---------------------------------------------------------------------------

# Equations of the batched-matmul form, i.e. exactly one axis shared by both
# operands and summed over, one free axis per side. These are what torch emits
# for linear layers, attention projections and ray/sample contractions.
BATCHED_MATMUL_EQUATIONS = [
    # (equation, operand-1 shape, operand-2 shape, expected lowered ops)
    ("ij,jd->id", (5, 7), (7, 3), ["MatMul"]),  # no transpose needed either side
    ("ab,bc->ac", (5, 3), (3, 6), ["MatMul"]),
    ("bj,jk->bk", (4, 6), (6, 2), ["MatMul"]),
    ("ij,jk->ik", (7, 3), (3, 9), ["MatMul"]),
    ("nc,cd->nd", (6, 8), (8, 3), ["MatMul"]),
    # a shared batch axis must lead both operands' matrix axes
    ("bij,bjk->bik", (2, 5, 3), (2, 3, 4), ["MatMul"]),
    # operand 2's free axis precedes the contracted one, so it needs a transpose
    ("mj,nj->mn", (5, 3), (7, 3), ["Transpose", "MatMul"]),
    # per-side broadcast: the batch axis rides on operand 1 while rank-2
    # operand 2 broadcasts over it (and symmetrically a 3-D operand-1 axis).
    ("bnc,cd->bnd", (4, 6, 8), (8, 3), ["MatMul"]),
    ("abc,cd->abd", (2, 3, 4), (4, 5), ["MatMul"]),
    ("ijk,jl->ikl", (2, 3, 4), (3, 5), ["Transpose", "MatMul"]),
    # output order interleaves batch and free axes differently from MatMul's
    # `batch ++ [m, n]`, so an output transpose is appended.
    ("bnc,cd->bdn", (4, 6, 8), (8, 3), ["MatMul", "Transpose"]),
]

# Equations that are NOT a single matrix multiplication. Each must be left
# untouched so the exporter still raises its normal "unsupported op" error
# rather than lowering it to something wrong. Entries are
# ``(equation, operand-1 shape, operand-2 shape)``; ``shape2`` is ``None`` for
# the one-operand forms.
NON_BATCHED_MATMUL_EQUATIONS = [
    ("ii->i", (4, 4), None),  # trace
    ("i,j->ij", (3,), (4,)),  # outer product
    ("ij->", (3, 4), None),  # full reduction
    ("ij,jk->", (3, 4), (4, 5)),  # reduction to a scalar
    ("im,im->im", (2, 3), (2, 3)),  # shared axes that survive
    ("bj,bk->bk", (4, 6), (4, 7)),  # contracts nothing
    ("nchw,ncd->ndh", (2, 3, 8, 8), (2, 3, 5)),  # two contractions at once
]

_TWO_OPERAND_REFUSED = [e for e in NON_BATCHED_MATMUL_EQUATIONS if e[2] is not None]
_SINGLE_OPERAND_REFUSED = [e for e in NON_BATCHED_MATMUL_EQUATIONS if e[2] is None]


@pytest.mark.parametrize(
    "equation,shape1,shape2,expected_ops",
    BATCHED_MATMUL_EQUATIONS,
    ids=[eq for eq, _, _, _ in BATCHED_MATMUL_EQUATIONS],
)
def test_einsum_batch_matmul_is_lowered(equation, shape1, shape2, expected_ops):
    model = _einsum_model(equation, shape1, shape2)
    rewritten = decompose_einsum(model)
    assert [n.op_type for n in rewritten.graph.node] == expected_ops
    rng = np.random.default_rng(0)
    feed = {
        "A": rng.random(shape1).astype(np.float32),
        "B": rng.random(shape2).astype(np.float32),
    }
    _assert_same_result(model, rewritten, feed)


@pytest.mark.parametrize(
    "equation,shape1,shape2",
    _TWO_OPERAND_REFUSED,
    ids=[eq for eq, _, _ in _TWO_OPERAND_REFUSED],
)
def test_einsum_non_matmul_is_left_alone(equation, shape1, shape2):
    """Refused forms stay ``Einsum``, so the exporter reports them as unsupported."""
    model = _einsum_model(equation, shape1, shape2)
    assert decompose_einsum(model) is model
    assert [n.op_type for n in model.graph.node] == ["Einsum"]


@pytest.mark.parametrize(
    "equation,shape1",
    [(eq, s1) for eq, s1, _ in _SINGLE_OPERAND_REFUSED],
    ids=[eq for eq, _, _ in _SINGLE_OPERAND_REFUSED],
)
def test_einsum_single_operand_is_left_alone(equation, shape1):
    """A one-operand einsum (trace / full reduce) is never a matmul."""
    from onnx import helper

    graph = helper.make_graph(
        [helper.make_node("Einsum", ["A"], ["C"], equation=equation)],
        "einsum",
        [helper.make_tensor_value_info("A", F, list(shape1))],
        [helper.make_tensor_value_info("C", F, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    model.graph.output[0].type.tensor_type.ClearField("shape")
    assert decompose_einsum(model) is model


def test_einsum_model_without_einsum_is_returned_by_identity():
    model = _model(
        """
        relu (float[2,3] x) => (float[2,3] y)
        {
            y = Relu (x)
        }
        """
    )
    assert decompose_einsum(model) is model


def test_einsum_decomposition_does_not_mutate_its_input():
    model = _einsum_model("ij,jd->id", (5, 7), (7, 3))
    before = [n.op_type for n in model.graph.node]
    decompose_einsum(model)
    assert [n.op_type for n in model.graph.node] == before


def test_einsum_whitespace_in_equation_is_tolerated():
    """ONNX permits surrounding whitespace in ``equation``; it must not defeat
    the pattern match."""
    from onnx import helper

    graph = helper.make_graph(
        [helper.make_node("Einsum", ["A", "B"], ["C"], equation=" ij , jd -> id ")],
        "einsum",
        [
            helper.make_tensor_value_info("A", F, [5, 7]),
            helper.make_tensor_value_info("B", F, [7, 3]),
        ],
        [helper.make_tensor_value_info("C", F, [5, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    assert [n.op_type for n in decompose_einsum(model).graph.node] == ["MatMul"]


def test_einsum_transposed_operands_get_fresh_unique_names():
    """Generated Transpose outputs must not collide with existing tensor names."""
    model = _einsum_model("bj,bk->bk", (4, 6), (4, 7))
    model.graph.node[0].name = "C_einsum_b_1"  # collide with our naming scheme
    rewritten = decompose_einsum(model)
    names = {n for n in rewritten.graph.value_info}
    for node in rewritten.graph.node:
        names.update(node.output)
        names.update(t for t in node.input if t)
    outputs = [t for node in rewritten.graph.node for t in node.output]
    assert len(outputs) == len(set(outputs))
    onnx.checker.check_model(rewritten, full_check=True)


def test_einsum_multiple_einsums_in_one_graph_all_lower():
    from onnx import helper

    graph = helper.make_graph(
        [
            helper.make_node("Einsum", ["A", "B"], ["t"], equation="ij,jd->id"),
            helper.make_node("Einsum", ["t", "C"], ["Y"], equation="ij,jk->ik"),
        ],
        "einsum",
        [
            helper.make_tensor_value_info("A", F, [5, 7]),
            helper.make_tensor_value_info("B", F, [7, 3]),
            helper.make_tensor_value_info("C", F, [3, 4]),
        ],
        [helper.make_tensor_value_info("Y", F, [5, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    rewritten = decompose_einsum(model)
    assert "Einsum" not in [n.op_type for n in rewritten.graph.node]
    rng = np.random.default_rng(1)
    feed = {
        "A": rng.random((5, 7)).astype(np.float32),
        "B": rng.random((7, 3)).astype(np.float32),
        "C": rng.random((3, 4)).astype(np.float32),
    }
    _assert_same_result(model, rewritten, feed)


# ---------------------------------------------------------------------------
# Einsum chains (opt_einsum contraction paths)
# ---------------------------------------------------------------------------


def _einsum_chain_model(equation: str, shapes):
    """An N-operand ``Einsum`` with the output shape derived from the equation."""
    lhs, out = equation.split("->")
    terms = lhs.split(",")
    assert len(terms) == len(shapes)
    dims = {}
    for term, shape in zip(terms, shapes):
        for c, d in zip(term, shape):
            dims[c] = d

    def ty(shape):
        return f"float[{','.join(str(d) for d in shape)}]"

    ios = ", ".join(f"{ty(s)} X{i}" for i, s in enumerate(shapes))
    ins = ", ".join(f"X{i}" for i in range(len(shapes)))
    body = (
        f"chain ({ios}) => ({ty([dims[c] for c in out])} Y) "
        f'{{ Y = Einsum<equation="{equation}">({ins}) }}'
    )
    return _model(body, opset=17)


# Chains where every pairwise step is a batched matmul: the whole node lowers.
CHAIN_EQUATIONS = [
    # (equation, operand shapes)
    ("ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)]),
    ("bij,bjk,bkl->bil", [(2, 3, 4), (2, 4, 5), (2, 5, 6)]),
    ("bnc,cd,df->bnf", [(4, 6, 8), (8, 3), (3, 5)]),
    ("ij,jk,kl,lm->im", [(2, 3), (3, 4), (4, 5), (5, 6)]),
]

# Chains whose optimal path contains a non-matmul step (an outer product or a
# double contraction): the node is left alone so the exporter still raises its
# usual "unsupported op" error rather than lowering it to something wrong.
CHAIN_REFUSED_EQUATIONS = [
    ("nchw,ncd->ndh", [(2, 3, 8, 8), (2, 3, 5)]),  # two contractions at once
    ("ab,bc,de,ef->acdf", [(2, 3), (3, 4), (5, 6), (6, 7)]),  # ends in outer
]


@needs_opt_einsum
@pytest.mark.parametrize(
    "equation,shapes",
    CHAIN_EQUATIONS,
    ids=[eq for eq, _ in CHAIN_EQUATIONS],
)
def test_einsum_chain_is_lowered(equation, shapes):
    model = _einsum_chain_model(equation, shapes)
    rewritten = decompose_einsum(model)
    assert "Einsum" not in [n.op_type for n in rewritten.graph.node]
    assert any(n.op_type == "MatMul" for n in rewritten.graph.node)
    rng = np.random.default_rng(0)
    feed = {
        f"X{i}": rng.random(shape).astype(np.float32) for i, shape in enumerate(shapes)
    }
    _assert_same_result(model, rewritten, feed)


@needs_opt_einsum
@pytest.mark.parametrize(
    "equation,shapes",
    CHAIN_REFUSED_EQUATIONS,
    ids=[eq for eq, _ in CHAIN_REFUSED_EQUATIONS],
)
def test_einsum_chain_with_non_matmul_step_is_left_alone(equation, shapes):
    """A path containing an outer product or double contraction stays Einsum."""
    model = _einsum_chain_model(equation, shapes)
    assert decompose_einsum(model) is model
    assert [n.op_type for n in model.graph.node] == ["Einsum"]


@needs_opt_einsum
def test_einsum_chain_without_shapes_is_left_alone():
    """Unknown input shapes mean no contraction path: the node stays Einsum."""
    model = _einsum_chain_model("ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)])
    model.graph.input[1].type.tensor_type.ClearField("shape")
    assert decompose_einsum(model) is model


def test_einsum_chain_without_opt_einsum_is_left_alone(monkeypatch):
    """Without the optional dependency a chain stays Einsum (never an error)."""
    monkeypatch.setattr(_mod, "opt_einsum", None)
    model = _einsum_chain_model("ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)])
    assert decompose_einsum(model) is model


# ---------------------------------------------------------------------------
# The shared GridSample plan
# ---------------------------------------------------------------------------


GRIDSAMPLE_CASES = [
    # (x shape, grid shape, mode, padding_mode, align_corners)
    ((2, 3, 8, 8), (2, 4, 4, 2), "bilinear", "zeros", False),
    ((1, 2, 5, 5), (1, 3, 3, 2), "bilinear", "zeros", True),
    ((1, 2, 5, 5), (1, 3, 3, 2), "bilinear", "border", False),
    ((1, 2, 5, 5), (1, 3, 3, 2), "nearest", "zeros", False),
    ((1, 2, 5, 5), (1, 3, 3, 2), "nearest", "border", True),
    ((2, 4, 6, 6, 6), (2, 2, 2, 2, 3), "bilinear", "zeros", False),  # 3-D trilinear
    ((1, 2, 6, 6, 6), (1, 2, 2, 2, 3), "nearest", "zeros", False),
]


def test_grid_sample_plan_is_referenceable_without_coremltools():
    """The plan is pure numpy, so it is usable (and testable) on its own."""
    from onnxsim.gridsample_plan import grid_sample_plan

    rng = np.random.default_rng(0)
    grid = rng.random((2, 3, 3, 2)).astype(np.float32) * 3.0 - 1.5
    bilinear = grid_sample_plan((2, 3, 8, 8), (2, 3, 3, 2), grid)
    nearest = grid_sample_plan((2, 3, 8, 8), (2, 3, 3, 2), grid, mode="nearest")
    assert len(bilinear) == 4  # 2-D -> 4 corners
    assert len(nearest) == 1
    for tap in bilinear + nearest:
        assert tap.indices.shape == (2, 9, 3)  # (N, flat, 1 + xd)
        assert tap.indices.dtype == np.int32
        assert tap.gather_weight.shape == (2, 9)
        assert tap.valid.dtype == bool
    # Bilinear weights over the 4 corners sum to 1 per sample.
    total = sum(t.gather_weight for t in bilinear)
    np.testing.assert_allclose(total, np.ones((2, 9)), atol=1e-6)


def test_grid_sample_plan_rejects_unsupported_mode_and_padding():
    from onnxsim.gridsample_plan import grid_sample_plan

    grid = np.zeros((1, 2, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="mode"):
        grid_sample_plan((1, 1, 4, 4), (1, 2, 2, 2), grid, mode="bicubic")
    with pytest.raises(ValueError, match="padding_mode"):
        grid_sample_plan((1, 1, 4, 4), (1, 2, 2, 2), grid, padding_mode="reflection")


def test_grid_sample_plan_matches_onnx_reference():
    """Applying the plan's own indices and weights reproduces ONNX's GridSample.

    This is the plan applied independently of ``_numpy_grid_sample`` (which both
    exporters also consume), so a bug in either the plan or one of its two
    consumers shows up here as a mismatch rather than cancelling out.
    """
    from onnx import helper
    from onnx.reference import ReferenceEvaluator

    from onnxsim.gridsample_plan import grid_sample_plan

    rng = np.random.default_rng(0)
    for x_shape, grid_shape, mode, padding_mode, align_corners in GRIDSAMPLE_CASES:
        x = rng.random(x_shape).astype(np.float32)
        grid = rng.random(grid_shape).astype(np.float32) * 3.0 - 1.5
        plan = grid_sample_plan(
            x_shape, grid_shape, grid, mode, padding_mode, align_corners
        )
        n, xd = x_shape[0], len(x_shape) - 2
        out_shape = list(grid_shape[1:-1])
        # (N, *spatial, C); each plan index row is a batch column followed by one
        # index per spatial axis of this channel-last view.
        x_cl = np.moveaxis(x, 1, -1)
        batch = np.broadcast_to(
            np.arange(n).reshape([n] + [1] * len(out_shape)), [n] + out_shape
        )
        acc = 0
        for tap in plan:
            coords = tap.indices[:, :, 1:].reshape([n] + out_shape + [-1])
            vals = x_cl[(batch,) + tuple(coords[..., j] for j in range(xd))]
            vals = np.moveaxis(vals, -1, 1)  # (N, C, *out)
            per_sample = [n, 1] + out_shape
            term = vals * tap.gather_weight.reshape(per_sample)
            if padding_mode == "zeros":
                term = term * tap.valid.reshape(per_sample)
            acc = acc + term

        node = helper.make_node(
            "GridSample",
            ["X", "G"],
            ["Y"],
            mode="linear" if mode == "bilinear" else mode,
            padding_mode=padding_mode,
            align_corners=int(align_corners),
        )
        graph = helper.make_graph(
            [node],
            "gs",
            [
                helper.make_tensor_value_info("X", F, list(x_shape)),
                helper.make_tensor_value_info("G", F, list(grid_shape)),
            ],
            [helper.make_tensor_value_info("Y", F, None)],
        )
        ref_model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 20)]
        )
        ref_model.ir_version = 9
        ref = ReferenceEvaluator(ref_model).run(None, {"X": x, "G": grid})[0]
        assert acc.shape == ref.shape
        np.testing.assert_allclose(acc, ref, atol=1e-5, rtol=1e-4)
