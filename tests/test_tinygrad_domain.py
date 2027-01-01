"""Unit tests for ``onnxsim.tinygrad_domain`` -- no tinygrad needed.

tinygrad's ONNX frontend refuses any ``opset_import`` domain its ``Domain``
enum does not list, and does not support local functions. These tests pin the
model rewrite that works around both, with the domain set passed explicitly so
they run the same whatever tinygrad version (if any) is installed.
"""

import numpy as np
import onnx
import pytest
from onnx import parser
from onnx.reference import ReferenceEvaluator

from onnxsim.tinygrad_domain import tinygrad_known_domains, tinygrad_loadable_model

_KNOWN = {"", "ai.onnx", "ai.onnx.ml", "com.microsoft"}


def _model(body: str, opset_imports: str = '"" : 17') -> onnx.ModelProto:
    return parser.parse_model(
        f"<ir_version: 9, opset_import: [{opset_imports}]>\n{body}"
    )


def _function_model() -> onnx.ModelProto:
    """``y = ai.onnxsim.scaled_relu(x)``, where the function is Relu followed by Mul by 2."""
    return parser.parse_model(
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


def test_model_tinygrad_can_parse_is_returned_unchanged():
    model = _model(
        "g (float[2,3] x) => (float[2,3] y) { y = Relu(x) }",
        '"" : 17, "com.microsoft" : 1',
    )
    assert tinygrad_loadable_model(model, known_domains=_KNOWN) is model


def test_unused_unknown_opset_domain_is_dropped():
    model = _model(
        "g (float[2,3] x) => (float[2,3] y) { y = Relu(x) }",
        '"" : 17, "com.amd.quark" : 1, "ai.onnxsim" : 1',
    )
    out = tinygrad_loadable_model(model, known_domains=_KNOWN)
    assert out is not model
    assert [o.domain for o in out.opset_import] == [""]
    # The input is left as it was.
    assert {o.domain for o in model.opset_import} == {"", "com.amd.quark", "ai.onnxsim"}


def test_unknown_domain_still_used_by_a_node_is_kept():
    """Nothing can run an unimplemented custom op; keep its domain so the failure names it."""
    model = _model(
        "g (float[2,3] x) => (float[2,3] y) { y = custom.op(x) }",
        '"" : 17, "custom" : 1',
    )
    out = tinygrad_loadable_model(model, known_domains=_KNOWN)
    assert "custom" in {o.domain for o in out.opset_import}


def test_domain_used_only_inside_a_subgraph_is_kept():
    model = parser.parse_model(
        """
        <ir_version: 9, opset_import: ["" : 17, "custom" : 1]>
        g (bool c, float[2,3] x) => (float[2,3] y)
        {
          y = If(c) <then_branch = tb () => (float[2,3] t) { t = custom.op(x) },
                    else_branch = eb () => (float[2,3] e) { e = Identity(x) }>
        }
        """
    )
    out = tinygrad_loadable_model(model, known_domains=_KNOWN)
    assert "custom" in {o.domain for o in out.opset_import}


def test_local_function_is_inlined_and_matches_the_reference():
    model = _function_model()
    out = tinygrad_loadable_model(model, known_domains=_KNOWN)
    assert len(out.functions) == 0
    assert {n.domain for n in out.graph.node} == {""}
    assert "ai.onnxsim" not in {o.domain for o in out.opset_import}
    onnx.checker.check_model(out)

    x = np.array([[-1, 2, 3], [4, -5, 6]], np.float32)
    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
    got = ReferenceEvaluator(out).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, expected)
    np.testing.assert_allclose(got, [[0, 4, 6], [8, 0, 12]])


def test_known_domains_default_is_the_frontend_enum_or_fallback():
    domains = tinygrad_known_domains()
    assert "" in domains and "ai.onnx" in domains
    assert "ai.onnxsim" not in domains


@pytest.mark.parametrize("domains", [None, _KNOWN])
def test_model_without_custom_domains_is_unchanged(domains):
    model = _model("g (float[2,3] x) => (float[2,3] y) { y = Relu(x) }")
    assert tinygrad_loadable_model(model, known_domains=domains) is model


def test_function_opset_raises_the_graph_default_opset():
    """A function written against a newer ai.onnx opset than the graph must set the graph's.

    ``attach_istft_function`` imports opset max(18, model's): a model at opset 13 gets a
    function at 18. The inlined body runs under the graph's version, so the rewrite raises it.
    """
    model = parser.parse_model(
        """
        <ir_version: 9, opset_import: ["" : 13, "ai.onnxsim" : 1]>
        agraph (float[2,3] x) => (float[2,3] y)
        {
          y = ai.onnxsim.relu_copy(x)
        }
        <domain: "ai.onnxsim", opset_import: ["" : 18]>
        relu_copy (x) => (z)
        {
          z = Relu(x)
        }
        """
    )
    out = tinygrad_loadable_model(model, known_domains=_KNOWN)
    assert {o.domain: o.version for o in out.opset_import} == {"": 18}
    assert len(out.functions) == 0
    assert [n.op_type for n in out.graph.node] == ["Relu"]
    onnx.checker.check_model(out)
