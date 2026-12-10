"""The C++ ports of onnxsim.ranges and onnxsim.grad_health (ported_numeric_analysis.cpp).

Exercised both through :func:`onnxsim.run_pass` (the route every binding takes) and through the
Python wrappers, against reference values computed the way the original Python modules did.
"""

import json

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import grad_health, ranges


def _model(body: str, opset: int = 17) -> onnx.ModelProto:
    return parser.parse_model(f'<ir_version: 8, opset_import: ["" : {opset}]> {body}')


_MUL = """
agraph (float[4] dY, float[4] W) => (float[4] dX) {
    dX = Mul(dY, W)
}
"""
_SUB = """
agraph (float[4] A, float[4] B) => (float[4] G) {
    G = Sub(A, B)
}
"""


def _reference_payload(lo, hi) -> str:
    """The original ranges.set_range payload: json.dumps of the float64 values."""

    def enc(b):
        if b is None:
            return None
        a = np.asarray(b, dtype=np.float64)
        return a.item() if a.ndim == 0 else a.tolist()

    return json.dumps({"min": enc(lo), "max": enc(hi)})


def _meta(m: onnx.ModelProto):
    return [(p.key, p.value) for p in m.metadata_props]


def test_passes_are_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert {
        "ranges_get",
        "ranges_set",
        "ranges_clear",
        "ranges_check_outputs",
        "grad_health_check",
    } <= names


@pytest.mark.parametrize(
    "lo, hi",
    [
        (0, 1),
        (None, 2.5),
        (-1e-5, None),
        (np.zeros((1, 3, 1, 1)), np.array([[[[1.0]], [[1e16]], [[0.1]]]])),
        (np.float32(0.1), 1e22),
        (-np.arange(4, dtype=np.int64), 1 / 3),
        (-0.0, 0.0001),
    ],
)
def test_set_range_payload_matches_json_dumps(lo, hi):
    m = _model(_MUL)
    ranges.set_range(m, "dY", lo, hi)
    assert _meta(m) == [("onnxsim.range.dY", _reference_payload(lo, hi))]
    got_lo, got_hi = ranges.get_ranges(m)["dY"]
    want_lo = np.asarray(-np.inf if lo is None else lo, dtype=np.float64)
    want_hi = np.asarray(np.inf if hi is None else hi, dtype=np.float64)
    assert got_lo.dtype == np.float64 and got_lo.shape == want_lo.shape
    assert got_lo.tobytes() == want_lo.tobytes()
    assert got_hi.tobytes() == want_hi.tobytes()


def test_set_range_rejects_bad_bounds():
    m = _model(_MUL)
    with pytest.raises(ValueError, match="min > max"):
        ranges.set_range(m, "dY", [0.0, 3.0], 1.0)
    with pytest.raises(ValueError, match="use None"):
        ranges.set_range(m, "dY", np.inf, None)
    with pytest.raises(ValueError):
        ranges.set_range(m, "dY", [0.0, 0.0], [1.0, 1.0, 1.0])
    assert _meta(m) == []


def test_set_clear_keep_other_metadata_in_order():
    m = _model(_MUL)
    onnx.helper.set_model_props(m, {"author": "me"})
    ranges.set_range(m, "a", 0, 1)
    ranges.set_range(m, "b", 0, 1)
    ranges.set_range(m, "a", -1, 1)  # moves last
    assert [k for k, _ in _meta(m)] == [
        "author",
        "onnxsim.range.b",
        "onnxsim.range.a",
    ]
    assert list(ranges.get_ranges(m)) == ["b", "a"]
    ranges.clear_range(m, "b")
    assert list(ranges.get_ranges(m)) == ["a"]
    ranges.clear_range(m)
    assert _meta(m) == [("author", "me")]


def test_get_ranges_reads_hand_written_annotations():
    m = _model(_MUL)
    onnx.helper.set_model_props(
        m,
        {
            "onnxsim.range.x": '{"min": " -inf ", "max": [true, null]}',
            "onnxsim.range.y": "{}",
        },
    )
    got = ranges.get_ranges(m)
    assert np.isneginf(got["x"][0])
    assert got["x"][1][0] == 1.0 and np.isnan(got["x"][1][1])
    assert np.isneginf(got["y"][0]) and np.isposinf(got["y"][1])
    for bad in ("[1, 2]", '{"min": [1, [2]]}', '{"min": "abc"}', "nope"):
        b = _model(_MUL)
        onnx.helper.set_model_props(b, {"onnxsim.range.b": bad})
        with pytest.raises(ValueError, match="malformed range annotation"):
            ranges.get_ranges(b)


def test_ranges_passes_through_run_pass():
    m = _model(_MUL)
    res = onnxsim.run_pass("ranges_set", m, tensor="dY", min="1e-9", max="[1e-8]")
    assert res.model is not None
    assert _meta(res.model) == [("onnxsim.range.dY", '{"min": 1e-09, "max": [1e-08]}')]
    got = onnxsim.run_pass("ranges_get", res.model)
    assert got.info["names"] == ["dY"]
    assert got.model is not None
    packed = {t.name: numpy_helper.to_array(t) for t in got.model.graph.initializer}
    assert packed["lo:dY"] == 1e-9 and packed["hi:dY"].tolist() == [1e-8]
    cleared = onnxsim.run_pass("ranges_clear", res.model)
    assert cleared.model is not None and _meta(cleared.model) == []

    values = onnx.ModelProto()
    values.graph.initializer.append(
        numpy_helper.from_array(np.array([5e-9, 1.0], np.float32), "dY")
    )
    chk = onnxsim.run_pass("ranges_check_outputs", res.model, values)
    assert chk.model is None
    assert len(chk.info["problems"]) == 1
    assert "(1 of 2 elements)" in chk.info["problems"][0]


def test_check_outputs_messages():
    box = {"y": (np.asarray(0.0), np.asarray(1.0)), "z": (np.zeros(3), np.ones(3))}
    outs = {
        "y": np.array([0.5, 1.5, -0.25], np.float32),
        "z": np.array([0.0, 1.0000001, 0.5]),  # inside the slack
        "w": np.array([9.0]),  # not annotated
        "i": np.array([7]),
    }
    assert ranges.check_outputs(box, outs) == [
        "y: observed [-0.25, 1.5] leaves the annotated range (2 of 3 elements)"
    ]
    assert ranges.check_outputs(box, outs, rtol=0.0, atol=0.0)[1].startswith(
        "z: observed [0, 1]"
    )
    assert ranges.check_outputs(box, {"i": np.array([7])}) == []


def test_grad_health_through_run_pass():
    m = _model(_MUL)
    info = onnxsim.run_pass(
        "grad_health_check",
        m,
        precision="fp32",
        input_ranges={"dY": [0.0, 0.0], "W": [0.5, 1.0]},
    ).info
    assert info["precision"] == "fp32"
    assert [(f["tensor"], f["kind"]) for f in info["findings"]] == [("dX", "dead")]
    assert info["unanalysed"] == []
    with pytest.raises(ValueError, match="unknown precision"):
        onnxsim.run_pass("grad_health_check", m, precision="fp8")


def test_grad_health_wrapper():
    m = _model(_MUL)
    box = {"dY": (1e-9, 1e-8), "W": (0.5, 1.0)}
    rep = grad_health.check_gradient_health(m, box, precision="fp16")
    flushed = [f for f in rep.findings if f.kind == "flushed"]
    assert len(flushed) == 1 and flushed[0].tensor == "dX"
    assert 0.0 < flushed[0].magnitude <= 2.0**-25
    assert (
        flushed[0].detail == f"|g| <= {flushed[0].magnitude:.3g} rounds to zero in fp16"
    )
    assert not rep.vanishing_free
    assert grad_health.check_gradient_health(m, box, precision="fp32").vanishing_free

    # annotations on the model act as the box; unknown tensors are unanalysed
    ann = _model(_MUL)
    ranges.set_range(ann, "dY", 0.0, 0.0)
    ranges.set_range(ann, "W", 0.5, 1.0)
    rep = grad_health.check_gradient_health(ann, grads=["dX", "nope"], precision="fp32")
    assert [(f.tensor, f.kind) for f in rep.findings] == [("dX", "dead")]
    assert rep.unanalysed == ["nope"] and not rep.healthy


def test_grad_health_cancellation_imprecise_in_fp16_only():
    m = _model(_SUB)
    box = {"A": (1000.0, 1000.01), "B": (999.99, 1000.0)}
    rep16 = grad_health.check_gradient_health(m, box, precision="fp16")
    assert [(f.tensor, f.kind) for f in rep16.findings] == [("G", "imprecise")]
    assert np.isfinite(rep16.findings[0].error)
    assert grad_health.check_gradient_health(m, box, precision="fp32").precise


@pytest.mark.parametrize(
    "pass_name",
    ["ranges_get", "interval_propagate", "zonotope_propagate", "range_opt_analyze"],
)
@pytest.mark.parametrize(
    "bad", ['{"min": [1, [2]]}', '{"max": [[1], 2]}', '{"min": "1abc"}']
)
def test_every_range_reader_rejects_the_same_malformed_bounds(pass_name, bad):
    # All passes that read onnxsim.range.* annotations share one decoder
    # (range_bound_json.h), so a ragged list or a non-numeric string is
    # rejected everywhere, as np.asarray(v, dtype=np.float64) rejects it.
    m = _model(_MUL)
    onnx.helper.set_model_props(m, {"onnxsim.range.dY": bad})
    with pytest.raises(ValueError, match="malformed range annotation"):
        onnxsim.run_pass(pass_name, m)


@pytest.mark.parametrize(
    "pass_name",
    ["ranges_get", "interval_propagate", "zonotope_propagate", "range_opt_analyze"],
)
def test_every_range_reader_accepts_rectangular_bounds(pass_name):
    m = _model(_MUL)
    onnx.helper.set_model_props(
        m,
        {
            "onnxsim.range.dY": '{"min": [-1, " -2 ", false, 0], "max": [1, "2.5", true, 4]}',
            "onnxsim.range.W": '{"min": -1, "max": 1}',
        },
    )
    onnxsim.run_pass(pass_name, m)
