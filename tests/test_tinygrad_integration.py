"""tinygrad integration test.

``docs/dlpack-executor.md`` frames onnxsim's DLPack executor boundary as an
"embeddability" seam: onnxsim should be droppable into another ONNX-based
compiler or runtime stack with the host only implementing one executor
callback. ``tests/test_tvm_integration.py`` is the regression test for that
claim against Apache TVM's own ONNX frontend. This module is the
analogous test for `tinygrad <https://github.com/tinygrad/tinygrad>`_, a
small tensor library with its own eager ``OnnxRunner``
(``tinygrad.nn.onnx.OnnxRunner``) that imports and executes an ONNX
``ModelProto`` directly -- no separate "compile" step, and no vendor
hardware or driver needed: it runs on tinygrad's own default backend
(typically the CPU/CLANG device on an ordinary CI runner), so
this is a genuine independent ONNX backend to cross-check onnxsim's
simplifications against.

Every op used by the models below (``Conv``, ``BatchNormalization``,
``Relu``, ``Transpose``, ``Shape``, ``Gather``, ``Concat``, ``Reshape``) is
implemented by tinygrad's ``onnx_ops`` table.

This module feeds onnxsim's simplified output into tinygrad and checks two
things:

1. Simplification must not make a graph *harder* for tinygrad to run:
   whatever tinygrad accepted before simplification, it must still accept
   after.
2. Simplification must not change what tinygrad computes: the original and
   simplified graphs must agree numerically on tinygrad's own runner.

A third, more interesting case is also covered: the classic
``Shape -> Gather -> Concat -> Reshape`` chain that ships fully-constant
dimensions. onnxsim constant-folds the whole chain into a literal
``Reshape`` target shape, which tinygrad ingests fine either way here, but
is the same regression guard the TVM module carries for a
fixed-shape-preferring backend.

``tinygrad`` is not part of onnxsim's test requirements, so the whole module
is skipped when it is not installed. The dedicated ``backend-integration``
CI workflow installs it and runs these tests; the regular build-and-test
matrix skips them.
"""

import os
import tempfile

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

tinygrad = pytest.importorskip("tinygrad", reason="tinygrad is not installed")
# some tinygrad installs have no tinygrad.nn.onnx (the module this test runs); skip rather than fail collection
OnnxRunner = pytest.importorskip(
    "tinygrad.nn.onnx", reason="tinygrad.nn.onnx (OnnxRunner) not available"
).OnnxRunner  # noqa: E402

import onnxsim  # noqa: E402  (imported after the tinygrad availability check)

_OPSET = 17
_IR_VERSION = 8


def _model(
    body, initializer=(), opset=_OPSET, ir_version=_IR_VERSION
) -> onnx.ModelProto:
    model = parser.parse_model(
        f"""
        <
          ir_version: {ir_version},
          opset_import: ["": {opset}]
        >
        {body}
        """
    )
    model.graph.initializer.extend(initializer)
    onnx.checker.check_model(model)
    return model


def _rand(*shape, seed=0) -> np.ndarray:
    return np.random.RandomState(seed).randn(*shape).astype(np.float32)


def _conv_bn_relu() -> onnx.ModelProto:
    """Conv -> BatchNormalization -> Relu: onnxsim folds BN into the Conv."""
    w = numpy_helper.from_array(_rand(8, 3, 3, 3, seed=1), "w")
    scale = numpy_helper.from_array(_rand(8, seed=2), "scale")
    shift = numpy_helper.from_array(_rand(8, seed=3), "shift")
    mean = numpy_helper.from_array(_rand(8, seed=4), "mean")
    var = numpy_helper.from_array(np.abs(_rand(8, seed=5)) + 1.0, "var")
    return _model(
        """
        conv_bn_relu (float[1,3,8,8] x) => (float[1,8,8,8] y)
        {
          c = Conv<pads = [1, 1, 1, 1]>(x, w)
          bn = BatchNormalization(c, scale, shift, mean, var)
          y = Relu(bn)
        }
        """,
        initializer=[w, scale, shift, mean, var],
    )


def _redundant_transpose() -> onnx.ModelProto:
    """An identity Transpose (perm=[0,1,2,3]) that onnxsim removes outright."""
    w = numpy_helper.from_array(_rand(8, 3, 3, 3, seed=1), "w")
    return _model(
        """
        redundant_transpose (float[1,3,8,8] x) => (float[1,8,8,8] y)
        {
          t = Transpose<perm = [0, 1, 2, 3]>(x)
          c = Conv<pads = [1, 1, 1, 1]>(t, w)
          y = Relu(c)
        }
        """,
        initializer=[w],
    )


def _foldable_shape_reshape() -> onnx.ModelProto:
    """Shape -> Gather -> Concat -> Reshape, fully determined by constants.

    onnxsim folds the whole chain into the ``Reshape``'s literal target
    shape, which tinygrad ingests either way -- the same regression guard
    the TVM equivalent carries for backends that do prefer a literal
    target.
    """
    w = numpy_helper.from_array(_rand(8, 3, 3, 3, seed=1), "w")
    return _model(
        """
        foldable_shape_reshape (float[1,3,8,8] x) => (float[1,8,64] y)
        <int64[1] idx = {0}, int64[1] ch = {8}, int64[1] m1 = {-1}>
        {
          c = Conv<pads = [1, 1, 1, 1]>(x, w)
          r = Relu(c)
          shp = Shape(r)
          n = Gather<axis = 0>(shp, idx)
          newshape = Concat<axis = 0>(n, ch, m1)
          y = Reshape(r, newshape)
        }
        """,
        initializer=[w],
    )


_MODELS = {
    "conv_bn_relu": _conv_bn_relu,
    "redundant_transpose": _redundant_transpose,
    "foldable_shape_reshape": _foldable_shape_reshape,
}


def _random_feeds(model: onnx.ModelProto, seed: int = 0):
    """Deterministic random float32 input for every non-initializer graph input."""
    rng = np.random.RandomState(seed)
    initializer_names = {init.name for init in model.graph.initializer}
    feeds = {}
    for inp in model.graph.input:
        if inp.name in initializer_names:
            continue
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        feeds[inp.name] = (rng.rand(*shape).astype(np.float32) - 0.5) * 2.0
    return feeds


def _run_with_tinygrad(model: onnx.ModelProto, feeds):
    """Import ``model`` into tinygrad's ``OnnxRunner`` and evaluate it.

    ``OnnxRunner`` takes a file path (or ``Tensor``), not an in-memory
    ``ModelProto`` or raw bytes, so the model is round-tripped through a
    temporary ``.onnx`` file -- tiny for these synthetic graphs.
    """
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        f.write(model.SerializeToString())
        path = f.name
    try:
        runner = OnnxRunner(path)
        outputs = runner(dict(feeds))
    finally:
        os.unlink(path)
    return [outputs[o.name].numpy() for o in model.graph.output]


@pytest.mark.parametrize("name", sorted(_MODELS))
def test_simplified_model_runs_on_tinygrad(name):
    """The simplified graph must always import and run on tinygrad."""
    model = _MODELS[name]()
    simplified, check_ok = onnxsim.simplify(model)
    assert check_ok

    feeds = _random_feeds(model, seed=0)
    simplified_out = _run_with_tinygrad(simplified, feeds)

    # Whatever tinygrad did with the original graph, it must still accept the
    # simplified one -- and if it also accepted the original, the two must
    # agree numerically (simplification must be semantics-preserving on
    # tinygrad).
    try:
        original_out = _run_with_tinygrad(model, feeds)
    except Exception:
        return
    for orig, simp in zip(original_out, simplified_out):
        np.testing.assert_allclose(orig, simp, rtol=1e-3, atol=1e-4)


def test_simplify_is_bit_exact_on_tinygrad():
    """Removing a redundant (identity) Transpose must not change the tinygrad result.

    onnxsim removes the ``Transpose`` node entirely, so the simplified graph
    is exactly the same arithmetic the original ran -- tinygrad's output must
    be bit-identical.
    """
    model = _redundant_transpose()
    simplified, check_ok = onnxsim.simplify(model)
    assert check_ok
    assert len(simplified.graph.node) < len(model.graph.node)

    feeds = _random_feeds(model, seed=1)
    original_out = _run_with_tinygrad(model, feeds)
    simplified_out = _run_with_tinygrad(simplified, feeds)
    for orig, simp in zip(original_out, simplified_out):
        np.testing.assert_array_equal(orig, simp)


def test_tinygrad_output_matches_onnx_reference():
    """The tinygrad result for a simplified model must match onnx's reference evaluator."""
    model = _conv_bn_relu()
    simplified, check_ok = onnxsim.simplify(model)
    assert check_ok

    feeds = _random_feeds(model, seed=2)
    tinygrad_out = _run_with_tinygrad(simplified, feeds)

    from onnx.reference import ReferenceEvaluator

    evaluator = ReferenceEvaluator(simplified)
    reference_out = evaluator.run(None, feeds)
    for ref, cand in zip(reference_out, tinygrad_out):
        np.testing.assert_allclose(ref, cand, rtol=1e-3, atol=1e-4)


def test_simplify_constant_folds_shape_reshape_chain():
    """Regression guard for the constant-fold-Shapes-into-Reshape case.

    onnxsim must collapse the ``Shape -> Gather -> Concat -> Reshape`` chain
    into a literal ``Reshape`` target, and the simplified graph must still
    compute the same result on tinygrad as the original.
    """
    model = _foldable_shape_reshape()
    simplified, check_ok = onnxsim.simplify(model)
    assert check_ok
    # The whole Shape/Gather/Concat chain collapses into the Reshape's target.
    assert len(simplified.graph.node) < len(model.graph.node)

    feeds = _random_feeds(model, seed=3)
    simplified_out = _run_with_tinygrad(simplified, feeds)
    original_out = _run_with_tinygrad(model, feeds)
    for orig, simp in zip(original_out, simplified_out):
        np.testing.assert_allclose(orig, simp, rtol=1e-3, atol=1e-4)


def test_custom_domain_local_function_runs_on_tinygrad():
    """A model whose only non-standard content is a local function in a private domain.

    tinygrad's frontend rejects the ``ai.onnxsim`` opset import and has no local
    function support, so the unmodified model does not load. Inlining the
    function and dropping the unused domain (``tinygrad_loadable_model``, which
    the RPC tinygrad runtime applies) gives a model tinygrad runs, with the same
    result as onnx's reference evaluator on the original.
    """
    from onnx.reference import ReferenceEvaluator

    from onnxsim.tinygrad_domain import tinygrad_loadable_model

    model = parser.parse_model(
        """
        <ir_version: 9, opset_import: ["ai.onnxsim" : 1, "" : 17]>
        agraph (float[2,3] x) => (float[2,3] y)
        {
          y = ai.onnxsim.scaled_relu(x)
        }
        <domain: "ai.onnxsim", opset_import: ["" : 17]>
        scaled_relu (x) => (z)
        {
          r = Relu(x)
          two = Constant<value_float=2.0>()
          z = Mul(r, two)
        }
        """
    )
    feeds = _random_feeds(model, seed=4)
    loadable = tinygrad_loadable_model(model)
    tinygrad_out = _run_with_tinygrad(loadable, feeds)
    reference_out = ReferenceEvaluator(model).run(None, feeds)
    for ref, cand in zip(reference_out, tinygrad_out):
        np.testing.assert_allclose(ref, cand, rtol=1e-3, atol=1e-4)


def test_attached_istft_function_runs_on_tinygrad():
    """A real onnxsim exporter output: ``attach_istft_function`` on an opset-13 model.

    The function is imported at opset 18 (``max(18, model's)``), so the graph must be raised to
    18 before inlining. The result must match onnx's reference evaluator on tinygrad.
    """
    from onnx import helper
    from onnx.reference import ReferenceEvaluator

    from onnxsim.export_torch import attach_istft_function
    from onnxsim.tinygrad_domain import tinygrad_loadable_model

    spec_frames, freq = 6, 5
    node = helper.make_node(
        "ISTFT",
        ["spec", "window"],
        ["y"],
        domain="ai.onnxsim",
        n_fft=8,
        hop_length=4,
        normalized=0,
        center=1,
    )
    model = helper.make_model(
        helper.make_graph(
            [node],
            "istft",
            [
                helper.make_tensor_value_info(
                    "spec", onnx.TensorProto.FLOAT, [1, freq, spec_frames, 2]
                ),
                helper.make_tensor_value_info("window", onnx.TensorProto.FLOAT, [8]),
            ],
            [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    model = attach_istft_function(model)
    feeds = {
        "spec": _rand(1, freq, spec_frames, 2, seed=6),
        "window": np.hanning(8).astype(np.float32),
    }
    reference = ReferenceEvaluator(model).run(None, feeds)[0]
    tinygrad_out = _run_with_tinygrad(tinygrad_loadable_model(model), feeds)[0]
    np.testing.assert_allclose(tinygrad_out, reference, rtol=1e-3, atol=1e-4)
