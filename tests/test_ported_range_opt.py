"""The C++ range_opt passes (``onnxsim/ported_range_opt.cpp``) through the pass registry and through
the :mod:`onnxsim.range_opt` wrappers that now delegate to them.

Byte parity of the rewritten models with the former pure-Python implementation was checked on
randomized and edge-case models while porting; these tests pin the observable contract: the passes'
JSON, the metadata text (``json.dumps`` formatting), the rewrites and the CROWN hand-off.
"""

import json
import math

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import interval
from onnxsim import range_opt as RO

INF = float("inf")


def _model(body, initializer=(), opset=15, ir_version=8):
    m = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    m.graph.initializer.extend(initializer)
    return m


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _meta(m, key):
    return next((p.value for p in m.metadata_props if p.key == key), None)


_RELU = "m (float[4] x) => (float[4] y) { a = Add(x, C)  y = Relu(a) }"
_C = [numpy_helper.from_array(np.full(4, 0.5, np.float32), "C")]


def test_passes_are_registered_with_their_options():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in (
        "range_opt_analyze",
        "range_opt_apply",
        "range_opt_edit",
        "range_opt_stamp",
    ):
        assert name in passes
    assert not passes["range_opt_analyze"]["returns_model"]
    opts = {o["name"] for o in passes["range_opt_apply"]["options"]}
    assert {"input_ranges", "rules", "margin", "max_passes"} <= opts


def test_analyze_pass_json():
    m = _model(_RELU, _C)
    info = onnxsim.run_pass(
        "range_opt_analyze", m, input_ranges=json.dumps([["x", 1.0, "inf"]])
    ).info
    (rw,) = [r for r in info["rewrites"] if r["applies"]]
    assert rw["rule"] == "dead_relu" and rw["node"] == "Relu#1"
    assert rw["action"] == ["bypass", "a"] and rw["index"] == 1
    proof = dict(rw["proof"])
    assert proof["tensor"] == "a" and proof["hull"][1] == "inf"
    assert proof["hull"][0] == pytest.approx(1.5)
    assert proof["engine"] == "interval"
    # the wrapper decodes the proof back to floats, in the original key order
    (py,) = [r for r in RO.analyze(m, {"x": (1.0, INF)}) if r.applies]
    assert list(py.proof) == ["tensor", "hull", "needs", "engine"]
    assert py.proof["hull"][1] == INF and py.action == ("bypass", "a")


def test_apply_pass_metadata_is_json_dumps_text():
    m = _model(_RELU, _C)
    res = onnxsim.run_pass(
        "range_opt_apply", m, input_ranges=json.dumps([["x", 1.0, 2.0]])
    )
    assert _ops(res.model) == ["Add", "Identity"]
    assert res.model.graph.node[1].name == "Relu_1_bypass"
    pre = _meta(res.model, RO.PRECONDITION_PREFIX + "x")
    assert pre == json.dumps({"min": 1.0, "max": 2.0})
    log = _meta(res.model, RO.LOG_KEY)
    assert log == json.dumps(
        [
            {
                "rule": "dead_relu",
                "node": "Relu#1",
                "op_type": "Relu",
                "description": "Relu(a) is the identity: a in [1.5, 2.5] is non-negative",
                "unconditional": False,
                "interface_change": False,
            }
        ]
    )
    assert [e["applied"] for e in res.info["log"]] == [True, False]
    # same through the wrapper
    new, py_log = RO.apply(m, {"x": (1.0, 2.0)})
    assert new.SerializeToString() == res.model.SerializeToString()
    assert py_log[0]["pass_no"] == 0 and "pass_no" not in py_log[1]


def test_precondition_json_per_element_and_unbounded_sides():
    m = _model("m (float[4] x) => (float[4] y) { y = Relu(x) }")
    lo = np.array([0.0, 1e-05, 1e16, 0.1])
    hi = np.array([1.0, 2.0, INF, 3.0])
    new, _ = RO.apply(m, {"x": (lo, hi)})
    assert _meta(new, RO.PRECONDITION_PREFIX + "x") == json.dumps(
        {"min": lo.tolist(), "max": hi.tolist()}
    )
    pre = RO.preconditions(new)["x"]
    np.testing.assert_array_equal(pre[0], lo)
    np.testing.assert_array_equal(pre[1], hi)
    new2, _ = RO.apply(m, {"x": (0.5, INF)})
    assert _meta(new2, RO.PRECONDITION_PREFIX + "x") == '{"min": 0.5, "max": null}'


def test_log_metadata_escapes_like_json_dumps():
    m = _model(_RELU, _C)
    m.graph.node[1].name = 'rélu\U0001f600\t"q"'
    new, _ = RO.apply(m, {"x": (1.0, 2.0)})
    entry = json.loads(_meta(new, RO.LOG_KEY))[0]
    assert entry["node"] == m.graph.node[1].name
    assert "\\u00e9" in _meta(new, RO.LOG_KEY)
    assert "\\ud83d\\ude00" in _meta(new, RO.LOG_KEY)


def test_rewrites_through_the_wrappers():
    m = _model(
        """m (float[4] x) => (float[4] y) {
            a = Abs(x)
            c = Clip(x, lo, hi)
            b = Greater(x, z)
            w = Where(b, a, c)
            s = Add(a, c)
            y = Add(s, w)
        }""",
        [
            numpy_helper.from_array(np.asarray(0.0, np.float32), "lo"),
            numpy_helper.from_array(np.asarray(6.0, np.float32), "hi"),
            numpy_helper.from_array(np.asarray(0.0, np.float32), "z"),
        ],
    )
    props = RO.analyze(m, {"x": (-3.0, -1.0)})
    by_rule = {p.rule: p for p in props if p.applies}
    assert by_rule["dead_abs"].action == ("to_neg",)
    assert by_rule["decided_where"].proof["decided"] is False
    assert by_rule["dead_clip"].action == ("clip_drop", "max", "inputs")
    assert by_rule["dead_clip"].proof["clip"] == [0.0, 6.0]
    assert (
        "Clip(x, 0.0, 6.0) keeps only its min bound" in by_rule["dead_clip"].description
    )
    new, log = RO.apply(m, {"x": (-3.0, -1.0)})
    assert "Neg" in _ops(new) and "Where" not in _ops(new)
    assert [n for n in new.graph.node if n.op_type == "Clip"][0].input == ["x", "lo"]


def test_narrowing_and_interface_change():
    m = _model(
        """m (float[10, 4] x, int64[3] ids) => (float[3, 4] y, float[?, ?] z) {
            g = Gather<axis = 0>(x, I)
            h = Gather<axis = 0>(x, ids)
            y = Add(g, h)
            z = Slice(x, S, E)
        }""",
        [
            numpy_helper.from_array(np.array([0, 3, 9], np.int64), "I"),
            numpy_helper.from_array(np.array([1], np.int64), "S"),
            numpy_helper.from_array(np.array([2**63 - 1], np.int64), "E"),
        ],
    )
    props = RO.analyze(m, {"ids": (0, 9)})
    narrow = {p.proof["tensor"]: p for p in props if p.rule == "narrow_const_index"}
    assert set(narrow) == {"I", "S", "E"} and narrow["E"].proof["clamped"]
    assert narrow["E"].proof["max"] == 2**63 - 1  # exact int through JSON
    (inp,) = [p for p in props if p.rule == "narrow_input"]
    assert not inp.applies and inp.interface_change
    new, _ = RO.apply(m, {"ids": (0, 9)}, allow_interface_change=True)
    assert new.graph.input[1].type.tensor_type.elem_type == onnx.TensorProto.INT32
    inits = {t.name: numpy_helper.to_array(t) for t in new.graph.initializer}
    assert inits["E"].dtype == np.int32 and inits["E"][0] == 2**31 - 1
    assert inits["I"].tolist() == [0, 3, 9]


def test_softmax_and_if():
    sm = _model(
        """m (float[2, 16] x) => (float[2, 16] y) {
            m = ReduceMax<axes = [-1], keepdims = 1>(x)
            d = Sub(x, m)
            e = Exp(d)
            s = ReduceSum(e, ax)
            y = Div(e, s)
        }""",
        [numpy_helper.from_array(np.array([1], np.int64), "ax")],
    )
    (rw,) = [
        p for p in RO.analyze(sm, {"x": (-5.0, 5.0)}) if p.rule == "softmax_no_max"
    ]
    assert rw.proof["reduced_elements"] == 16
    assert rw.proof["needs"] == "hi + ln(n) <= 88.0 and lo >= -80.0"
    new, _ = RO.apply(sm, {"x": (-5.0, 5.0)})
    assert _ops(new) == ["Exp", "ReduceSum", "Div"]
    im = _model(
        """m (float[4] x) => (float[4] y) {
            c = ReduceMax<keepdims = 0>(x)
            b = Greater(c, T)
            y = If(b) <then_branch = g1 () => (float[4] o1) { o1 = Relu(x) },
                       else_branch = g2 () => (float[4] o2) { o2 = Neg(x) }>
        }""",
        [numpy_helper.from_array(np.asarray(0.0, np.float32), "T")],
    )
    new, log = RO.apply(im, {"x": (-3.0, -1.0)})
    assert _ops(new) == ["Neg", "Identity"]
    assert new.graph.node[0].output == ["If_2_else__o2"]
    assert log[0]["rule"] == "decided_if"


def test_edit_and_stamp_passes():
    m = _model(_RELU, _C)
    (rw,) = [r for r in RO.analyze(m, {"x": (1.0, 2.0)}) if r.applies]
    res = onnxsim.run_pass(
        "range_opt_edit", m, rewrites=json.dumps([RO._rewrite_to_json(rw)])
    )
    assert res.info["done"] == [0] and "Relu" not in _ops(res.model)
    assert not res.model.metadata_props
    st = onnxsim.run_pass(
        "range_opt_stamp",
        res.model,
        input_ranges=json.dumps([["x", 1.0, 2.0]]),
        log=json.dumps([RO._rewrite_to_json(rw)]),
    ).model
    assert _meta(st, RO.PRECONDITION_PREFIX + "x") == '{"min": 1.0, "max": 2.0}'
    assert json.loads(_meta(st, RO.LOG_KEY))[0]["rule"] == "dead_relu"


def test_errors():
    m = _model("m (float[4] x) => (float[4] y) { y = Relu(x) }")
    with pytest.raises(ValueError, match="needs at least one input range"):
        RO.apply(m)
    with pytest.raises(ValueError, match="needs at least one input range"):
        onnxsim.run_pass("range_opt_apply", m)
    with pytest.raises(ValueError, match="unknown rule"):
        RO.analyze(m, {"x": (0, 1)}, rules=["nope"])
    with pytest.raises(ValueError, match="unknown rule"):
        onnxsim.run_pass("range_opt_analyze", m, rules=["nope"])


def test_given_result_is_used_instead_of_propagating():
    m = _model(_RELU, _C)
    box = {"x": (1.0, 2.0)}
    res = interval.propagate(m, box)
    a = [r.as_dict() for r in RO.analyze(m, box, result=res)]
    b = [r.as_dict() for r in RO.analyze(m, box)]
    assert a == b
    # a result from a wider box proves less
    wide = interval.propagate(m, {"x": (-1.0, 2.0)})
    assert not [r for r in RO.analyze(m, box, result=wide) if r.rule == "dead_relu"]


def test_crown_hulls_are_handed_back_to_the_pass():
    pytest.importorskip("torch")
    m = _model(
        "m (float[4] x) => (float[4] y) { a = Sub(x, x)  b = Add(a, C)  y = Relu(b) }",
        _C,
    )
    box = {"x": (-1.0, 1.0)}
    assert not [r for r in RO.analyze(m, box) if r.rule == "dead_relu"]
    info = onnxsim.run_pass(
        "range_opt_analyze", m, input_ranges=json.dumps([["x", -1.0, 1.0]])
    ).info
    assert info["crown_operands"] == ["b"]
    (rw,) = [r for r in RO.analyze(m, box, engine="crown") if r.rule == "dead_relu"]
    assert rw.proof["engine"] == "crown"
    new, log = RO.apply(m, box, engine="crown")
    assert "Relu" not in _ops(new) and log[0]["proof"]["engine"] == "crown"
    assert json.loads(_meta(new, RO.LOG_KEY))[0]["rule"] == "dead_relu"


def test_unconditional_and_fp16_report():
    m = _model("m (float[4] x) => (float[4] y) { s = Sigmoid(x)  y = Relu(s) }")
    (rw,) = [r for r in RO.analyze(m, {"x": (-3.0, 3.0)}) if r.rule == "dead_relu"]
    assert rw.unconditional
    (rw2,) = [
        r
        for r in RO.analyze(m, {"x": (-3.0, 3.0)}, check_unconditional=False)
        if r.rule == "dead_relu"
    ]
    assert not rw2.unconditional
    w = np.full((8, 4), 100.0, np.float32)
    mm = _model(
        "m (float[2, 8] x) => (float[2, 4] y) { y = MatMul(x, W) }",
        [numpy_helper.from_array(w, "W")],
    )
    (rep,) = [
        r for r in RO.analyze(mm, {"x": (-1000.0, 1000.0)}) if r.rule == "fp16_risk"
    ]
    assert not rep.applies and rep.proof["risk_count"] >= 1
    acc = [
        e
        for e in rep.proof["risk"]
        if e["op"] == "MatMul" and "accumulator" in e["why"]
    ]
    assert acc and list(acc[0]) == ["tensor", "op", "max_abs", "why"]
    assert acc[0]["max_abs"] == pytest.approx(800.0 * 1000.0)
    assert math.isfinite(acc[0]["max_abs"])
