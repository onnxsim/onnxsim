"""The C++ ports of nan_check / overflow_certificate / exact_fold_check (ported_analysis_checks.cpp).

The passes are reached both through :func:`onnxsim.run_pass` directly and through the Python
modules, which now delegate their analysis to them.
"""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import interval
from onnxsim.exact_fold_check import check_constant_fold
from onnxsim.nan_check import _pack_intervals, check_nan
from onnxsim.overflow_certificate import certify_no_overflow

_NAMES = ("check_nan", "certify_no_overflow", "check_constant_fold")


def _model(body, initializer=(), opset=17):
    model = parser.parse_model(f'<ir_version: 8, opset_import: ["" : {opset}]> {body}')
    model.graph.initializer.extend(initializer)
    return model


def test_passes_are_registered_as_analyses():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in _NAMES:
        assert name in passes
        assert passes[name]["returns_model"] is False
        assert passes[name]["category"] == "analysis"
    assert passes["check_nan"]["model_inputs"] == ["model", "intervals"]
    assert passes["check_constant_fold"]["model_inputs"] == ["original", "simplified"]


def test_check_nan_pass_on_packed_intervals():
    w = numpy_helper.from_array(np.array([0.0, 1.0, 2.0], np.float32), "W")
    model = _model("agraph (float[3] X) => (float[3] Y) { Y = Div(X, W) }", [w])
    res = interval.propagate(model, {"X": (-1.0, 1.0)})
    packed = _pack_intervals(res, model)
    # The weight's bounds are its own value: listed by name, not shipped again.
    names = [t.name for t in packed.graph.initializer]
    assert "points" in names and "lo:W" not in names
    info = onnxsim.run_pass("check_nan", model, packed).info
    assert [(h["op_type"], h["kind"], h["count"]) for h in info["hazards"]] == [
        ("Div", "nan", 1),
        ("Div", "inf", 1),
    ]
    rep = check_nan(model, {"X": (-1.0, 1.0)})
    assert [(h.kind, h.count, h.detail) for h in rep.hazards] == [
        (h["kind"], h["count"], h["detail"]) for h in info["hazards"]
    ]
    assert not rep.nan_free


def test_check_nan_counts_follow_broadcasting():
    model = _model(
        "agraph (float[2, 3] A, float[3] B) => (float[2, 3] Y) { Y = Add(A, B) }"
    )
    rep = check_nan(
        model,
        {
            "A": (0.0, np.inf),
            "B": (np.array([-np.inf, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        },
    )
    assert [(h.kind, h.count) for h in rep.hazards] == [("nan", 2), ("inf", 6)]


def test_check_nan_ranged_operand_is_unanalysed_and_custom_op_unmodelled():
    model = parser.parse_model(
        '<ir_version: 8, opset_import: ["" : 17, "custom" : 1]>'
        " agraph (float[3, 4] X) => (float Y, float Z) {"
        " N = NonZero(X) C = Cast<to = 1>(N) Y = Sqrt(C) Z = custom.Foo(X) }"
    )
    rep = check_nan(model, {"X": (-1.0, 1.0)})
    assert "C" in rep.unanalysed and "Y" in rep.unanalysed
    assert rep.unmodelled == ["Foo"]
    assert not rep.complete


def test_certify_no_overflow_pass_returns_exact_big_bounds():
    model = _model("agraph (float[2] X) => (int64[2] Y) { Y = Cast<to = 7>(X) }")
    res = interval.propagate(model, {"X": (-1e30, 1e30)})
    p = 2**255 - 19
    info = onnxsim.run_pass(
        "certify_no_overflow", model, _pack_intervals(res, model), field_modulus=str(p)
    ).info
    assert info["window"] == f"F_{p}"
    cast, tensor = info["findings"]
    assert cast["kind"] == "cast" and cast["hi"] == int(1e30) and not cast["fits"]
    assert tensor["kind"] == "tensor" and tensor["fits"]
    assert tensor["required_bits"] == 101
    rep = certify_no_overflow(model, {"X": (-1e30, 1e30)}, field_modulus=p)
    assert [(f.kind, f.lo, f.hi, f.fits) for f in rep.findings] == [
        (f["kind"], f["lo"], f["hi"], f["fits"]) for f in info["findings"]
    ]
    assert not rep.fits and rep.window == f"F_{p}"


def test_certify_no_overflow_accumulator_through_wrapper():
    w = numpy_helper.from_array(np.full((4, 2), 127, np.int8), "W")
    model = _model(
        "agraph (int8[1, 4] x) => (int32[1, 2] y) { y = MatMulInteger(x, W) }", [w]
    )
    rep = certify_no_overflow(model, bits=32)
    (acc,) = [f for f in rep.findings if f.kind == "accumulator"]
    assert (acc.lo, acc.hi, acc.required_bits, acc.fits) == (
        -4 * 127 * 128,
        4 * 127 * 128,
        17,
        True,
    )
    assert not certify_no_overflow(model, bits=16).fits


def test_certify_no_overflow_float_accumulator_sums_like_numpy():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((37, 3)).astype(np.float32)
    model = _model(
        "agraph (float[2, 3] X) => (float Y) { Y = Gemm<transB = 1, alpha = 0.7>(X, W) }",
        [numpy_helper.from_array(w, "W")],
    )
    rep = certify_no_overflow(model, {"X": (-1e6, 3e6)}, field_modulus=2**61 - 1)
    (acc,) = [f for f in rep.findings if f.kind == "accumulator"]
    expect = 0.7 * np.abs(w.T.astype(np.float64)).sum(axis=0).max(initial=0.0) * 3e6
    assert acc.hi == int(np.ceil(expect))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "exactly one"),
        ({"bits": 1}, "bits must be in"),
        ({"field_modulus": 9}, None),
        ({"field_modulus": 10}, "odd and at least 3"),
    ],
)
def test_certify_no_overflow_window_validation(kwargs, message):
    model = _model("agraph (int32[2] X) => (int32[2] Y) { Y = Add(X, X) }")
    if message is None:
        assert certify_no_overflow(model, **kwargs).window == "F_9"
    else:
        with pytest.raises(ValueError, match=message):
            certify_no_overflow(model, **kwargs)


def _fold_models():
    rng = np.random.default_rng(1)
    a = np.abs(rng.standard_normal((4, 4))).astype(np.float32)
    b = rng.standard_normal((4, 4)).astype(np.float32)
    original = _model(
        """agraph (float[4, 4] X) => (float[4, 4] Y) {
            C = MatMul(A, Bw)
            D = Sqrt(A)
            R = RandomUniform<shape = [4, 4]>()
            E = Add(C, D)
            F = Add(E, R)
            Y = Add(X, F)
        }""",
        [numpy_helper.from_array(a, "A"), numpy_helper.from_array(b, "Bw")],
    )
    simplified = onnx.ModelProto()
    simplified.CopyFrom(original)
    del simplified.graph.initializer[:]
    simplified.graph.initializer.extend(
        [
            numpy_helper.from_array(a, "A"),
            numpy_helper.from_array((a @ b).astype(np.float32), "C"),
            numpy_helper.from_array(np.sqrt(a), "D"),
            numpy_helper.from_array(b + 1, "Bw"),
            numpy_helper.from_array(np.zeros((4, 4), np.float32), "F"),
        ]
    )
    return original, simplified


def test_check_constant_fold_pass_plan():
    original, simplified = _fold_models()
    tensors = onnxsim.run_pass("check_constant_fold", original, simplified).info[
        "tensors"
    ]
    by_name = {t["tensor"]: t for t in tensors}
    assert [t["tensor"] for t in tensors] == ["A", "C", "D", "Bw", "F"]
    assert by_name["A"]["status"] == "finding" and by_name["A"]["ok"]
    assert by_name["Bw"]["status"] == "finding" and not by_name["Bw"]["ok"]
    assert by_name["Bw"]["max_rel"] == "inf"  # non-finite floats travel as strings
    assert by_name["C"]["status"] == "evaluate" and by_name["C"]["nodes"] == [0]
    assert by_name["C"]["freivalds"]["operands"] == ["A", "Bw"]
    assert by_name["D"]["status"] == "evaluate" and "freivalds" not in by_name["D"]
    assert by_name["F"]["status"] == "unanalysed"


def test_check_constant_fold_wrapper():
    original, simplified = _fold_models()
    rep = check_constant_fold(original, simplified, freivalds_min_flops=0)
    methods = {f.tensor: (f.method, f.ok) for f in rep.findings}
    assert methods == {
        "A": ("initializer", True),
        "C": ("freivalds", True),
        "D": ("evaluation", True),
        "Bw": ("initializer", False),
    }
    assert rep.unanalysed == ["F"]
    assert not rep.matches and not rep.complete


def test_check_constant_fold_pins_inputs():
    p = np.arange(4, dtype=np.float32).reshape(2, 2)
    original = _model(
        "agraph (float[2, 2] X, float[2, 2] P) => (float[2, 2] Y) { C = Neg(P) Y = Add(X, C) }"
    )
    simplified = onnx.ModelProto()
    simplified.CopyFrom(original)
    simplified.graph.initializer.append(numpy_helper.from_array(-p, "C"))
    assert check_constant_fold(original, simplified).unanalysed == ["C"]
    rep = check_constant_fold(original, simplified, {"P": (p, p.copy())})
    assert [(f.tensor, f.method, f.ok) for f in rep.findings] == [
        ("C", "evaluation", True)
    ]
