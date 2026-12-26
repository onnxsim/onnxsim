"""onnxsim.proved_arith: the machine-checked range of an integer accumulator.

The formulas are proved (nfcxx's lean/Arith); what is tested is the way to them:
that the right numbers go in and come back in the right places.
"""

import itertools
import subprocess
import sys
from fractions import Fraction

import numpy as np
import onnx
import pytest
from onnx import parser

from onnxsim import llm_int8, model_info, precision_estimator, proved_arith
from onnxsim.memory_planning import plan_activation_memory

INT32 = np.iinfo(np.int32)


def _sums(w, values, bias=0):
    return [bias + int(np.dot(w, d)) for d in itertools.product(values, repeat=len(w))]


def test_ranges_against_every_activation():
    rng = np.random.default_rng(0)
    for _ in range(30):
        w = rng.integers(-5, 6, size=(3, 4))
        lo = int(rng.integers(-4, 3))
        hi = lo + int(rng.integers(0, 4))
        bias = rng.integers(-9, 9, size=3)
        box = range(lo, hi + 1)
        plain = proved_arith.accumulator_ranges(w, lo, hi, bias)
        padded = proved_arith.padded_accumulator_ranges(w, lo, hi, bias)
        for c in range(3):
            inside = _sums(w[c], box, int(bias[c]))
            window = _sums(w[c], {0, *box}, int(bias[c]))
            assert plain[c] == (min(inside), max(inside), True)
            assert padded[c][:3] == (min(window), max(window), True)
            # "attained" is a promise about a window inside, never the reverse
            assert not padded[c].lo_attained or min(inside) == min(window)
            assert not padded[c].hi_attained or max(inside) == max(window)


def test_dynamic_range_against_every_zero_point():
    rng = np.random.default_rng(1)
    for _ in range(20):
        w = rng.integers(-5, 6, size=(2, 3))
        zl, zh = sorted(int(z) for z in rng.integers(0, 6, size=2))
        for c, r in enumerate(proved_arith.dynamic_accumulator_ranges(w, zl, zh, 5)):
            by_zp = {z: _sums(w[c], range(-z, 5 - z + 1)) for z in range(zl, zh + 1)}
            assert (
                r.lo == min(map(min, by_zp.values())) == min(by_zp[r.zero_point_at_lo])
            )
            assert (
                r.hi == max(map(max, by_zp.values())) == max(by_zp[r.zero_point_at_hi])
            )


def test_fits_changes_at_the_edge_of_int32():
    one = np.ones((1, 1), np.int64)
    for bias, fits in ((INT32.max - 1, True), (INT32.max, False)):
        assert proved_arith.accumulator_ranges(one, 0, 1, bias)[0].fits_int32 is fits
    for bias, fits in ((INT32.min + 1, True), (INT32.min, False)):
        assert proved_arith.accumulator_ranges(one, -1, 0, bias)[0].fits_int32 is fits


def test_depth_is_the_limit_the_quantizers_use():
    depth = proved_arith.max_safe_depth(127, 255)
    assert depth == 66311
    assert depth == llm_int8._MAX_SAFE_INT32_REDUCTION_DEPTH
    assert depth == precision_estimator.MAX_SAFE_INT32_REDUCTION_DEPTH
    at = proved_arith.accumulator_ranges(np.full((1, depth), 127), -255, 255)[0]
    past = proved_arith.accumulator_ranges(np.full((1, depth + 1), 127), -255, 255)[0]
    assert at.fits_int32 and not past.fits_int32


def test_what_is_refused():
    w = np.ones((1, 2), np.int64)
    with pytest.raises(ValueError, match="bad bounds"):
        proved_arith.accumulator_ranges(w, 3, 2)
    with pytest.raises(ValueError, match="channels"):
        proved_arith.accumulator_ranges(w[0], 0, 1)
    assert proved_arith.accumulator_ranges(w, 0, 1)[0] == (0, 2, True)


def _huge(n="4611686018427387904"):
    return parser.parse_model(
        f"""<ir_version: 8, opset_import: ["" : 17]>
        g (float[N,{n},8] x) => (float[N,{n},8] y) {{ y = Relu(x) }}"""
    )


def test_a_size_past_64_bits_is_an_error_not_a_wrong_number():
    with pytest.raises(OverflowError, match="does not fit 64 bits"):
        model_info.ModelInfo(_huge())
    assert model_info.ModelInfo(_huge("1024")).mem_access.subs({"N": 2}) >= 0


def test_the_command_line_still_succeeds_when_the_report_overflows(tmp_path):
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(_huge(), src)
    done = subprocess.run(
        [sys.executable, "-m", "onnxsim", str(src), str(dst), "0"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "does not fit 64 bits" in done.stdout
    assert onnx.load(dst).graph.node[0].op_type == "Relu"


def test_a_loop_whose_two_sides_wrap_has_no_trip_count():
    # Both sides of a < b grow by 2^40 a pass. b passes the end of int64 first,
    # after 2^23 passes, and the comparison fails there: long before the trip
    # count of 2^24, which was once the answer.
    def runs(limit):
        model = parser.parse_model(
            f"""
            <ir_version: 8, opset_import: ["" : 17]>
            g (float[4] x) => (float[4] y)
            <int64 limit = {{{limit}}}, int64 zero = {{0}}, int64 step = {{{1 << 40}}}>
            {{
              a_n, b_n, y = Loop (limit, , zero, step, x) <body = body
                (int64 i, bool go, int64 a, int64 b, float[4] h)
                => (bool go_on, int64 a2, int64 b2, float[4] h2)
              {{
                go_on = Less (a, b)
                a2 = Add (a, step)
                b2 = Add (b, step)
                h2 = Relu (h)
              }}>
            }}
            """
        )
        loop = model.graph.node[0]
        body = next(a.g for a in loop.attribute if a.name == "body")
        return model_info._loop_trips(loop, body, (model.graph,))

    assert runs(1 << 24) is None
    assert runs(1000) == 1000


def test_a_tensor_read_only_inside_a_branch_stays_alive():
    # `a` is read by Neg and then, without being an input of the If, by its
    # branches.
    model = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 17]>
        g (float[25] x, bool c) => (float[25] y)
        <float[25] a, float[25] b, float[25] d>
        {
          a = Relu (x)
          b = Neg (a)
          d = Softmax (b)
          y = If (c) <
            then_branch = then_g () => (float[25] p) { p = Add (a, d) },
            else_branch = else_g () => (float[25] q) { q = Sub (a, d) }>
        }
        """
    )
    place = plan_activation_memory(model).tensor_offsets
    assert place["a"][0] not in (place["b"][0], place["d"][0], place["y"][0])
    assert place["d"][0] != place["y"][0]
    nodes = {n.output[0]: n for n in model.graph.node}
    assert model_info._names_read(nodes["y"]) == {"c", "a", "d"}
    info = model_info.ModelInfo(model)
    assert info._peak_memory_footprint(model.graph) == info.memory_footprint


def test_numbers_beyond_64_bits_are_exact():
    w = np.full((1, 2), 2**61, np.int64)
    assert proved_arith.accumulator_ranges(w, -3, 2**20)[0] == (
        -3 * 2**62,
        2**82,
        False,
    )


def test_requant_comparison_against_every_accumulator():
    rng = np.random.default_rng(11)
    off_by_two = 0
    for trial in range(12):
        qmin, qmax = [(0, 255), (-128, 127), (-32768, 32767)][trial % 3]
        zy = int(rng.integers(qmin, qmax + 1))
        channels, floats = [], []
        for _ in range(3):
            sa, sb, sy = (np.float32(2.0 ** rng.uniform(-6, 1)) for _ in range(3))
            if rng.random() < 0.5:  # exact ties
                sa, sb, sy = np.float32(0.25), np.float32(0.5), np.float32(1)
            m = Fraction(float(sa)) * Fraction(float(sb)) / Fraction(float(sy))
            m32 = np.float32(np.float32(sa * sb) / sy)
            if rng.random() < 0.3:  # a wrong multiplier: outputs that are far off
                m32 = np.float32(m32 * 1.1)
            lo = int(rng.integers(-(2**31), 2**31 - 20000))
            if rng.random() < 0.8:
                lo = int(rng.integers(-15000, 0))
            channels.append((m, Fraction(float(m32)), lo, lo + 15000))
            floats.append(m32)
        answers = proved_arith.requant_comparison(channels, zy, qmin, qmax)
        for (m, _, lo, hi), m32, answer in zip(channels, floats, answers):
            acc = np.arange(lo, hi + 1, dtype=np.int64)
            got = np.rint(acc.astype(np.float32) * m32).astype(np.int64) + zy
            # round half to even in exact integers
            n, d = acc.astype(object) * m.numerator, m.denominator
            q, r2 = n // d, 2 * (n % d)
            want = (q + ((r2 > d) | ((r2 == d) & (q % 2 == 1)))).astype(np.int64) + zy
            got, want = np.clip(got, qmin, qmax), np.clip(want, qmin, qmax)
            listed = [a for lo, hi in answer.differ for a in range(lo, hi + 1)]
            assert listed == acc[got != want].tolist()
            assert answer.total() == len(listed)
            assert answer.within_one == bool(np.abs(got - want).max() <= 1)
            off_by_two += not answer.within_one
    assert off_by_two > 0


def test_requant_comparison_refuses_multipliers_outside_the_model():
    one = Fraction(1)
    for m32 in (Fraction(0), Fraction(1, 2**65), Fraction(2**65)):
        with pytest.raises(ValueError):
            proved_arith.requant_comparison([(one, m32, 0, 1)], 0, 0, 255)


def test_product_relative_error_is_three_roundings():
    u = Fraction(1, 2**24)
    assert proved_arith.product_relative_error(2**24) == (1 + u) ** 2 - 1
    assert proved_arith.product_relative_error(2**24 + 1) == (1 + u) ** 3 - 1


def test_same_computation():
    from onnxsim.proved_arith import same_computation

    classes = ["0", "1 0", "2 1 1"]  # x, f(x), g(f(x), f(x))
    first = ["0 0", "1 1 0", "1 1 0", "2 2 1 2"]
    second = ["0 0", "0 = 0", "1 1 1", "2 2 2 2"]
    assert same_computation(classes, first, second)
    assert not same_computation(classes, first, ["0 0", "1 1 0", "2 2 1 0"])
    assert not same_computation(classes, first, ["0 0", "1 2 0"])
    assert not same_computation(classes, first, ["0 0", "1 1 1"])  # uses itself
    with pytest.raises(ValueError, match="not a graph"):
        same_computation(classes, first, ["0"])


def test_reach_layer_against_the_corners_of_the_box():
    from onnxsim.proved_arith import reach_layer, same_tensor, within

    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(60):
        n = int(rng.integers(1, 5))
        w, b = rng.normal(size=(2, n)), rng.normal(size=2)
        s, t = rng.normal(size=2), rng.normal(size=2)
        v = (w * s[:, None]).astype(np.float32).astype(np.float64)
        c = (b * s + t).astype(np.float32).astype(np.float64)
        lo, hi = np.sort(rng.normal(size=2)).tolist()

        # The difference is linear in each input, so a corner has the greatest.
        worst = Fraction(0)
        for x in itertools.product([lo, hi], repeat=n):
            for k in range(2):
                one = sum(Fraction(a) * Fraction(z) for a, z in zip(w[k], x))
                one = (one + Fraction(b[k])) * Fraction(s[k]) + Fraction(t[k])
                two = sum(Fraction(a) * Fraction(z) for a, z in zip(v[k], x))
                worst = max(worst, abs(one - two - Fraction(c[k])))
        fact = reach_layer(same_tensor((lo, hi)), (w, b, [(s, t)]), (v, c, []))
        assert worst <= fact.difference <= float(worst) * (1 + 1e-12)
        for tolerance in (float(worst) * 0.999, float(worst) * 1.001):
            answer = within(fact, tolerance)
            assert answer == (worst <= Fraction(tolerance))
            seen.add(answer)
    assert seen == {True, False}


def test_only_rounded_agrees_with_exact_arithmetic():
    rng = np.random.default_rng(3)
    answers = []
    for trial in range(60):
        weights, bias = rng.standard_normal((3, 4)), rng.standard_normal(3)
        s, t = rng.uniform(-2, 2, 3), rng.standard_normal(3)
        fused = (weights * s[:, None]).astype(np.float32).astype(np.float64)
        shift = (bias * s + t).astype(np.float32).astype(np.float64)
        ratio = float(rng.choice([1e-8, 3e-8, 2.0**-24, 1e-6]))
        ok = True
        for c in range(3):
            sc, off = Fraction(s[c]), Fraction(ratio)
            for w, v in zip(weights[c], fused[c]):
                ok &= abs(Fraction(w) * sc - Fraction(v)) <= off * abs(Fraction(w) * sc)
            made_of = abs(Fraction(bias[c]) * sc) + abs(Fraction(t[c]))
            exact = Fraction(bias[c]) * sc + Fraction(t[c])
            ok &= abs(exact - Fraction(shift[c])) <= off * made_of
        assert ok == proved_arith.only_rounded(
            (weights, bias, [(s, t)]), (fused, shift, []), ratio
        )
        answers.append(ok)
    assert any(answers) and not all(answers)
    with pytest.raises(ValueError):
        proved_arith.only_rounded(
            (np.zeros((0, 1)), np.zeros(0), []), (np.zeros((0, 1)), np.zeros(0), []), 1
        )
