"""Tests for the C++ ports in ``onnxsim/ported_quark_compat.cpp``: the graph
logic and pure-data config resolution of ``onnxsim/quark_compat.py``
(``quark_register_domains``, ``quark_qdq_to_ms_domain``, ``quark_match_nodes``,
``quark_quantizable``, ``quark_quantized_batch_norms``,
``quark_without_batch_norm``, ``quark_transformer_scope``,
``quark_matmul_add_consumers``, ``quark_layer_overrides``,
``quark_activation_rules`` and ``quark_block_attr_overrides``), through the pass
registry and the ``quark_compat`` helpers that now delegate to them."""

import json

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper, parser

import onnxsim
from onnxsim import quark_compat as qc

PASSES = (
    "quark_register_domains",
    "quark_qdq_to_ms_domain",
    "quark_match_nodes",
    "quark_quantizable",
    "quark_quantized_batch_norms",
    "quark_without_batch_norm",
    "quark_transformer_scope",
    "quark_matmul_add_consumers",
    "quark_layer_overrides",
    "quark_activation_rules",
    "quark_block_attr_overrides",
)


def _model(body, initializer=(), opset=17, ir_version=9, domains=()):
    imports = ", ".join([f'"": {opset}', *(f'"{d}": {v}' for d, v in domains)])
    model = parser.parse_model(
        f"<ir_version: {ir_version}, opset_import: [{imports}]> {body}"
    )
    model.graph.initializer.extend(initializer)
    return model


def _w(name, shape=(4, 4)):
    return numpy_helper.from_array(np.ones(shape, np.float32), name)


def _net():
    """MatMuls with a constant, a Constant-node and an activation operand, a
    Relu, an Add and an integer-only Shape."""
    return _model(
        """
        g (float[2, 4] x, int64[2] s) => (float[2, 4] y, int64[1] k) {
          c = Constant <value = float[4, 4] {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}> ()
          ["/blk.0/mm"] m1 = MatMul(x, w)
          ["/blk.1/mm"] m2 = MatMul(m1, c)
          ["relu"] r = Relu(m2)
          m3 = MatMul(r, r)
          ["add"] y = Add(m3, w0)
          ["shape"] k = Shape(s)
        }
        """,
        [_w("w"), _w("w0", (4,))],
    )


def test_passes_are_registered():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in PASSES:
        assert name in passes, name
    assert passes["quark_activation_rules"]["model_inputs"] == []
    assert passes["quark_block_attr_overrides"]["model_inputs"] == []
    assert not passes["quark_match_nodes"]["returns_model"]
    opts = {o["name"]: o for o in passes["quark_activation_rules"]["options"]}
    assert opts["RemoveQDQConvRelu"]["default"] is True
    assert opts["RemoveQDQConvGelu"]["default"] is False
    assert opts["symmetric"]["required"]


@pytest.mark.parametrize(
    "domains, expect",
    [
        ((), [("", 17), ("com.microsoft", 1), ("com.amd.quark", 1)]),
        (
            (("com.amd.quark", 0), ("com.microsoft", 3)),
            [("", 17), ("com.amd.quark", 1), ("com.microsoft", 3)],
        ),
    ],
)
def test_register_domains(domains, expect):
    m = _model("g (float[1] x) => (float[1] y) { y = Relu(x) }", domains=domains)
    out = onnxsim.run_pass("quark_register_domains", m).model
    assert [(o.domain, o.version) for o in out.opset_import] == expect
    # the Python helper works in place, like the original
    assert qc._register_domains(m) is m
    assert [(o.domain, o.version) for o in m.opset_import] == expect


def _qdq_model():
    body = """
    g (float[4] x) => (float[4] y, float[4] f, float[4] h) {
      ["q8"] q = QuantizeLinear(x, s, z8)
      ["d8"] d = DequantizeLinear(q, s, z8)
      ["q32"] q32 = QuantizeLinear(d, s, z32)
      ["d32"] e = DequantizeLinear(q32, s, z32)
      ["d32nz"] y = DequantizeLinear(q32, s, z32nz)
      ["nozp"] f = DequantizeLinear(q, s)
      ["other"] h = com.x.DequantizeLinear(q, s, z8)
      ["fzp"] g2 = DequantizeLinear(q, s, zf)
    }
    """
    inits = [
        numpy_helper.from_array(np.array(0.5, np.float32), "s"),
        numpy_helper.from_array(np.array(0, np.int8), "z8"),
        numpy_helper.from_array(np.array(0, np.int32), "z32"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zf"),
        # (typed int32_data rather than raw_data)
        helper.make_tensor("z32nz", TensorProto.INT32, [], [3]),
    ]
    return _model(body, inits)


def test_qdq_to_ms_domain():
    m = _qdq_model()
    res = onnxsim.run_pass("quark_qdq_to_ms_domain", m)
    assert res.info == {"changed": True}
    domains = {n.name: n.domain for n in res.model.graph.node}
    assert domains == {
        "q8": "com.microsoft",
        "d8": "com.microsoft",
        "q32": "",  # an int32 QuantizeLinear stays
        "d32": "com.microsoft",
        "d32nz": "",  # a non-zero int32 zero point stays
        "nozp": "",
        "other": "com.x",
        "fzp": "",
    }
    out = qc._qdq_to_ms_domain(m)
    assert out is m
    assert {n.name: n.domain for n in m.graph.node} == domains
    # an untouched node is left as it was
    assert m.graph.node[2] == _qdq_model().graph.node[2]


def test_match_nodes():
    m = _net()
    names = onnxsim.run_pass(
        "quark_match_nodes", m, patterns=["^/blk.*", "plain", "^.*\\.1/.*"]
    ).info["names"]
    assert names == ["/blk.0/mm", "/blk.1/mm", "plain", "/blk.1/mm"]
    assert qc._match_nodes(m, ["^/blk.*", "plain"]) == [
        "/blk.0/mm",
        "/blk.1/mm",
        "plain",
    ]
    with pytest.raises(ValueError, match="invalid pattern '\\^relu'"):
        qc._match_nodes(m, ["^relu"])
    with pytest.raises(ValueError, match="matches no node"):
        qc._match_nodes(m, ["^zz.*"])
    with pytest.raises(NotImplementedError, match="subgraph"):
        qc._match_nodes(m, ["relu", ("a", "b")])
    with pytest.raises(TypeError, match="got int"):
        qc._match_nodes(m, ["relu", 3])
    # a pattern error before the bad item wins, as in the original
    with pytest.raises(ValueError, match="matches no node"):
        qc._match_nodes(m, ["^zz.*", 3])
    assert qc._match_nodes(m, []) == []


@pytest.mark.parametrize(
    "op_types, exclude, expect",
    [
        (None, [], True),
        ([], ["relu"], True),  # an empty list means every op type
        (["Shape"], [], False),  # int64 in, int64 out
        (["Relu"], [], True),
        (["Relu"], ["relu"], False),  # by name
        (["Relu"], ["r"], False),  # by first output
        (["Add"], [], True),  # m3 is float by shape inference
    ],
)
def test_quantizable(op_types, exclude, expect):
    m = _net()
    info = onnxsim.run_pass(
        "quark_quantizable", m, op_types=op_types, exclude=exclude
    ).info
    assert info == {"quantizable": expect}
    assert qc._quantizable(m, op_types, exclude) is expect


def test_quantizable_needs_shape_inference_for_inner_tensors():
    # the only float tensor a Cast-only scope touches is the inner one
    m = _model(
        """
        g (int32[2] x) => (int32[2] y) {
          f = Cast <to = 1> (x)
          y = Cast <to = 6> (f)
        }
        """
    )
    assert qc._quantizable(m, ["Cast"], [])
    assert not qc._quantizable(m, ["Cast"], ["f", "y"])


def _bn_model():
    return _model(
        """
        g (float[1, 2, 2, 2] x) => (float[1, 2, 2, 2] z) {
          ["bn0"] y = BatchNormalization(x, s, b, mu, v)
          ["bn1"] z = BatchNormalization(y, s, b, mu, v)
          ["relu"] r = Relu(x)
        }
        """,
        [_w(n, (2,)) for n in ("s", "b", "mu", "v")],
    )


def test_batch_norm_scopes():
    m = _bn_model()
    assert qc._quantized_batch_norms(m, None, []) == set()
    assert qc._quantized_batch_norms(m, ["Conv"], []) == set()
    assert qc._quantized_batch_norms(m, {"BatchNormalization"}, ["z"]) == {"bn0"}
    info = onnxsim.run_pass(
        "quark_quantized_batch_norms", m, op_types=["BatchNormalization"]
    ).info
    assert info == {"names": ["bn0", "bn1"]}
    assert qc._without_batch_norm(m, None) == {"Relu"}
    assert qc._without_batch_norm(m, {"Conv", "BatchNormalization"}) == {"Conv"}
    # a model without BatchNorm keeps op_types as given (None stays None)
    net = _net()
    assert qc._without_batch_norm(net, None) is None
    assert qc._without_batch_norm(net, {"BatchNormalization"}) == {"BatchNormalization"}


@pytest.mark.parametrize(
    "opts, expect",
    [
        ({}, (None, [])),
        ({"NPUTransformer": True}, ({"Gemm", "MatMul"}, ["m3"])),
        ({"NPUTransformer": True, "MatMulConstBOnly": False}, ({"Gemm", "MatMul"}, [])),
        # a kept Constant node is an activation
        (
            {"NPUTransformer": True, "SkipPreprocess": True},
            ({"Gemm", "MatMul"}, ["/blk.1/mm", "m3"]),
        ),
    ],
)
def test_transformer_scope(opts, expect):
    q = qc.ModelQuantizer(qc.QConfig(qc.QLayerConfig(), **opts))
    assert q._transformer_scope(_net()) == expect


def test_matmul_add_consumers():
    m = _model(
        """
        g (float[2, 4] x) => (float[2, 4] y, float[2, 4] z) {
          ["mm"] a = MatMul(x, w)
          ["add"] y = Add(a, w0)
          ["mm2"] b = MatMul(x, w)
          z = Relu(b)
          c = MatMul(x, w)
          d = Add(c, w0)
        }
        """,
        [_w("w"), _w("w0", (4,))],
    )
    assert qc._matmul_add_consumers(m, ["mm_Q4", "mm2_Q4"]) == ["mm"]
    assert qc._matmul_add_consumers(m, ["mm2_Q4"]) == []
    info = onnxsim.run_pass("quark_matmul_add_consumers", m, converted=["mm_Q4"]).info
    assert info == {"names": ["mm"]}


def test_layer_overrides_pass():
    rules = [
        {"op_types": ["MatMul"], "input": ["int16", True], "output": None},
        {"op_types": ["Relu", "Shape"], "exclude": True},
        {
            "patterns": ["^/blk.1.*"],
            "input": ["uint8", False],
            "output": ["uint16", False],
        },
    ]
    info = onnxsim.run_pass(
        "quark_layer_overrides", _net(), rules_json=json.dumps(rules)
    ).info
    # activation inputs stop at the first initializer; a Constant node's output is
    # an activation; later rules win but keep the first position
    assert info["tensors"] == [
        ["x", "int16", True],
        ["m1", "uint8", False],
        ["c", "uint8", False],
        ["r", "int16", True],
        ["m2", "uint16", False],
    ]
    assert info["excluded"] == ["relu", "shape"]
    assert [e[0] for e in info["events"]] == ["apply"] * 4


def _quantizer(**kw):
    return qc.ModelQuantizer(qc.QConfig(qc.QLayerConfig(), **kw))


def test_layer_overrides_through_the_quantizer():
    q = _quantizer(
        layer_type_config={
            qc.QLayerConfig(activation=qc.Int16Spec(), bias=qc.Int8Spec()): ["Relu"],
            None: ["Add"],
        },
        specific_layer_config={
            qc.QLayerConfig(output_tensors=qc.UInt8Spec()): ["^/blk.0.*"]
        },
    )
    dtypes, sym, excluded = q._layer_overrides(_net())
    assert dtypes == {"m2": "int16", "m1": "uint8"}
    assert sym == {"m2": True, "m1": False}
    assert excluded == ["add"]
    # one approximation per node the bias spec reaches, as in the original
    assert q.last_approximations == ["per-layer bias specs ignored (biases stay int32)"]

    q = _quantizer(
        specific_layer_config={qc.QLayerConfig(activation=qc.Int16Spec()): ["x1"]}
    )
    with pytest.raises(ValueError, match="no node named 'x1'"):
        q._layer_overrides(_net())
    q = _quantizer(layer_type_config={qc.QLayerConfig(weight=qc.Int16Spec()): ["Relu"]})
    with pytest.raises(NotImplementedError, match="weight dtype int16"):
        q._layer_overrides(_net())
    # ... only when the rule reaches a node
    q = _quantizer(layer_type_config={qc.QLayerConfig(weight=qc.Int16Spec()): ["Conv"]})
    assert q._layer_overrides(_net()) == ({}, {}, [])
    q = _quantizer(
        layer_type_config={qc.QLayerConfig(activation=qc.BFP16Spec()): ["Relu"]}
    )
    with pytest.raises(NotImplementedError, match="activation dtype bfp16"):
        q._layer_overrides(_net())
    q = _quantizer(specific_layer_config={qc.QLayerConfig(): ["relu", ("a",)]})
    with pytest.raises(NotImplementedError, match="subgraph"):
        q._layer_overrides(_net())
    q = _quantizer(
        layer_type_config={qc.QLayerConfig(activation=qc.Int16Spec()): ["Relu"]}
    )
    assert q._layer_overrides(_net(), allow_dtypes=False) == ({}, {}, [])
    assert q.last_approximations == [
        "per-layer activation dtypes ignored (dynamic quantization)"
    ]


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize("npu_cnn", [False, True])
def test_activation_rules(symmetric, extended, npu_cnn):
    opts = {
        "RemoveQDQConvClip": 0,
        "RemoveQDQConvGelu": "yes",
        "RemoveQDQInstanceNorm": True,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignPool": None,
        "ExtraOpTypesToQuantize": ("PRelu",),
    }
    rules = qc._activation_rules(opts, symmetric, extended, npu_cnn)
    assert rules == {
        "remove_qdq_after": ["Relu", "LeakyRelu", "PRelu", "Gelu"],
        "remove_qdq_producers": (
            "Conv",
            "Add",
            "MaxPool",
            "AveragePool",
            "GlobalAveragePool",
            "MatMul",
            "Gemm",
            "ConvTranspose",
            "InstanceNormalization",
        ),
        "fold_activation": not symmetric,
        "adjust_activation_ranges": True,
        "quantize_prelu_slope": True,
        "align_ops": ["Concat"] if extended else [],
        "unshared_ops": (
            "Slice",
            "Flatten",
            "Expand",
            "Tile",
            "Identity",
            "GridSample",
            "DepthToSpace",
            "SpaceToDepth",
        ),
        "shared_ops": () if extended or npu_cnn else ("AveragePool",),
    }
    plain = qc._activation_rules({}, False, extended, False)
    assert plain["remove_qdq_after"] == ["Relu", "Clip", "LeakyRelu", "PRelu"]
    assert plain["fold_activation"] is (not extended)
    assert plain["quantize_prelu_slope"] is extended


def test_block_attr_overrides():
    q = _quantizer()
    attrs = q._block_attr_overrides(qc.MX6Spec(), qc.MX6Spec())
    assert attrs["BFPQuantizeDequantize"] == dict(
        bfp_method="to_bfp_prime",
        axis=1,
        bit_width=13,
        block_size=16,
        rounding_mode=2,
        sub_block_size=2,
        sub_block_shift_bits=1,
        convert_to_bfloat_before_bfp=0,
    )
    assert attrs["MXQuantizeDequantize"] == dict(
        element_dtype="int8", axis=1, block_size=32, rounding_mode=0
    )
    # a different weight format: the plain defaults
    attrs = q._block_attr_overrides(qc.BFloat16Spec(), qc.MXFP8E4M3Spec())
    assert attrs["MXQuantizeDequantize"]["rounding_mode"] == 0
    attrs = q._block_attr_overrides(qc.MXFP8E4M3Spec(), qc.MXFP8E4M3Spec())
    assert attrs["MXQuantizeDequantize"] == dict(
        element_dtype="fp8_e4m3", axis=1, block_size=32, rounding_mode=2
    )
    # the extra options win; new keys are appended in their order, value types kept
    q = _quantizer(MXAttributes={"zeta": 1.0, "axis": 0, "alpha": "s"})
    mx = q._block_attr_overrides(qc.MX9Spec(), qc.MX9Spec())["MXQuantizeDequantize"]
    assert list(mx.items()) == [
        ("element_dtype", "int8"),
        ("axis", 0),
        ("block_size", 32),
        ("rounding_mode", 0),
        ("zeta", 1.0),
        ("alpha", "s"),
    ]
    assert isinstance(mx["zeta"], float)
    info = onnxsim.run_pass(
        "quark_block_attr_overrides",
        act_dtype="bfp16",
        wt_dtype="bfp16",
        bfp_attributes_json=json.dumps([["rounding_mode", 2]]),
    ).info
    assert dict(map(tuple, info["BFPQuantizeDequantize"]))["rounding_mode"] == 2


def test_quantize_model_still_registers_domains():
    # end to end through ModelQuantizer: the helpers' results reach the output
    m = _model("g (float[1, 4] x) => (float[1, 4] y) { y = MatMul(x, w) }", [_w("w")])
    data = [{"x": np.linspace(-1, 1, 4, dtype=np.float32)[None]}]
    out = qc.ModelQuantizer(qc.QConfig.get_default_config("A8W8")).quantize_model(
        m, calibration_data_reader=data
    )
    domains = [o.domain for o in out.opset_import]
    assert "com.microsoft" in domains and "com.amd.quark" in domains
    assert any(n.domain == "com.microsoft" for n in out.graph.node)
