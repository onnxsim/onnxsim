"""Certified floating-point roundoff bounds for ONNX graphs.

``onnxsim.interval``, ``onnxsim.crown``, ``onnxsim.zonotope`` and ``onnxsim.certify``
all reason about the *real-number* semantics of a model, but a model runs in float32
(or float16/bfloat16). This module bounds the gap: for every input in a box,

    |execution(x) - real_semantics(x)|  <=  bound            (per output element)

``roundoff_bound`` computes ``bound`` by first-order error propagation with the
standard model ``fl(a op b) = (a op b)(1 + d), |d| <= u`` (``u`` = 2**-24 for fp32), carried
next to the real-value intervals of :func:`onnxsim.interval.propagate`.
``tolerance_for(orig, simplified, ...)`` combines it with the zonotope difference bound
into a certified ``atol`` for comparing the two models' *executions*, replacing the
arbitrary constant ``simplify(check_atol=...)`` / ``certify(atol=...)`` otherwise use.

What is proved, and what is only assumed -- read this before trusting a number:

PROVED (pure arithmetic, no hypothesis about any particular runtime)
  * Add/Sub/Mul/Div/Neg/Pow(2)/Relu/Clip/Max/Min and the data-movement ops follow from the
    model above and, for the exact ops, from 1-Lipschitzness.
  * A dot product / convolution of ``n`` terms is bounded by ``gamma_n * sum|w||x|`` with
    ``gamma_n = n*u / (1 - n*u)`` (Higham, "Accuracy and Stability of Numerical Algorithms",
    Thm 3.5 / eq. (3.12)). That bound holds for **any summation order** -- sequential,
    pairwise, blocked, SIMD lanes, tree reductions -- and with fused multiply-add, which is
    what makes it valid for kernels that order their reductions differently from each other.
  * Softmax with the usual max-subtraction: input sensitivity ``expm1(2*||e||_inf)`` plus a
    relative error built from the argument rounding, the exp error, the n-term sum and the
    final division (derivation in ``_softmax``).

ASSUMED (a hypothesis about the runtime, stated and parameterised -- not a theorem)
  * **Library functions** (Sigmoid, Tanh, Exp, Erf, Sqrt, Log, Softplus) are not correctly
    rounded in fast kernels. Their error is the :class:`LibmModel` ``rel*u*|f| + abs*u``.
    The defaults are about 3x the worst error measured for onnxruntime 1.x CPU fp32 on
    2 million points per range (max observed, in units of ``u``: Exp 1.3 rel, Erf 1.4 rel,
    Sqrt 1.0 rel, Tanh 5.3 rel, Softplus 5.5 rel, Log 4 rel / 1.4 abs near 1, Sigmoid 3.0
    abs / 4 rel away from the tails). They are *measurements of one runtime*; a different
    kernel, or fp16/bf16 (where they are reused in units of that precision), can be worse.
    Pass your own ``lib=`` to certify against a runtime you have characterised.
  * **Graph execution as written.** Runtime graph rewrites change roundoff. The BatchNorm bound
    is made robust to the most common one (folding BatchNorm into the preceding Conv/Gemm
    weights) by scaling its constant-rounding term with ``sum|w||x|`` of the producer instead
    of ``|conv output|``; other fusions (fused GELU, fused attention, LayerNorm kernels) are not
    modelled. Winograd/FFT convolution has larger error than any direct summation, so it is
    **not** covered; a kernel that accumulates in a *wider* format only makes the bound
    conservative.
  * **No overflow or NaN.** If a computed magnitude could exceed the format's largest finite
    number the error is reported ``inf``. Underflow is covered by an absolute term ``eta``.
  * **Inputs are the numbers actually fed.** The input box describes values already
    representable in the target precision (error 0 at the inputs). Constants stored in a wider
    format than the analysed precision are rounded: a relative error ``u`` on each weight.
  * The real-value ranges come from :func:`onnxsim.interval.propagate`, which encloses real
    semantics in float64 with a ``1e-14`` relative widening; its own float64 rounding
    (~1e-16 relative) is far below every bound here and is not added.

Anything without a rule yields an infinite error for that tensor and a note, never a
silently small bound. Errors are elementwise arrays shaped like the tensor.

The forward analysis is C++ (the ``fp_roundoff_bound`` pass, ``onnxsim/ported_fp_error.{h,cpp}``,
also reachable from the C API, Rust and WebAssembly through the pass registry). The parts that
need :mod:`onnxsim.zonotope` -- the zonotope range tightening of ``ranges="zonotope"/"auto"`` and
the correlation-aware ``tight`` pass -- run here and meet the pass through data: zonotope ranges
go in as its ``range_hints`` model, and the per-node rounding radii it returns drive the tight pass.
"""

import dataclasses
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import numpy_helper

from . import interval as _interval
from . import ranges as _ranges
from .passes import run_pass

_INF = float("inf")


@dataclasses.dataclass(frozen=True)
class Precision:
    """A floating-point format: unit roundoff ``u``, largest finite value, and ``eta``.

    ``eta`` is the absolute error bound that underflow can add to a product (half the
    smallest subnormal), the term the textbook model ``(1+d)`` leaves out.
    """

    name: str
    u: float
    fmax: float
    eta: float
    mantissa_bits: int  # explicit significand bits + 1


PRECISIONS: Dict[str, Precision] = {
    "fp32": Precision("fp32", 2.0**-24, 3.4028234663852886e38, 2.0**-150, 24),
    "fp16": Precision("fp16", 2.0**-11, 65504.0, 2.0**-25, 11),
    "bf16": Precision("bf16", 2.0**-8, 3.3895313892515355e38, 2.0**-134, 8),
}

#: ``ranges="auto"`` uses zonotope ranges only up to this many input elements (the generator
#: matrices are dense), else it stays with interval ranges and says so in the notes.
_ZONOTOPE_MAX_INPUTS = 4096

#: The tight pass gives every rounding event its own noise symbol; the generator matrices are
#: dense, so it only runs up to this many (input + noise) elements.
_TIGHT_MAX_SYMBOLS = 8192


@dataclasses.dataclass(frozen=True)
class LibmModel:
    """Error of the runtime's elementary functions: ``rel*u*|f(z)| + abs*u`` per call.

    Defaults are ~3x the worst error observed for onnxruntime 1.x CPU fp32; see the
    module docstring. This is a measurement of one runtime, not a guarantee.
    """

    rel: Dict[str, float] = dataclasses.field(
        default_factory=lambda: {
            "Sigmoid": 12.0,
            "Tanh": 16.0,
            "Exp": 4.0,
            "Erf": 4.0,
            "Sqrt": 2.0,
            "Log": 12.0,
            "Softplus": 16.0,
        }
    )
    abs_: Dict[str, float] = dataclasses.field(
        default_factory=lambda: {
            "Sigmoid": 8.0,
            "Tanh": 0.0,
            "Exp": 0.0,
            "Erf": 0.0,
            "Sqrt": 0.0,
            "Log": 4.0,
            "Softplus": 4.0,
        }
    )


DEFAULT_LIBM = LibmModel()


@dataclasses.dataclass
class RoundoffResult:
    """Certified roundoff error of a graph; see :func:`roundoff_bound`."""

    precision: str
    errors: Dict[str, np.ndarray]  # every analysed tensor: elementwise abs error bound
    outputs: Dict[str, np.ndarray]  # graph outputs only
    notes: List[str]
    unsupported: List[str]  # op types that fell back to an infinite error

    def bound(self, name: str) -> float:
        """Largest elementwise error bound of tensor ``name`` (``inf`` if unbounded)."""
        e = self.errors[name]
        return float(np.max(e)) if np.size(e) else 0.0

    @property
    def worst(self) -> float:
        """Largest bound over all graph outputs (``inf`` if any is unbounded or unknown)."""
        if not self.outputs:
            return _INF
        return float(
            max(np.max(v) if np.size(v) else 0.0 for v in self.outputs.values())
        )

    @property
    def bounded(self) -> bool:
        return bool(np.isfinite(self.worst))


def _gamma(n: float, u: float) -> float:
    """Higham's ``gamma_n = n*u / (1 - n*u)``; ``inf`` once ``n*u >= 1`` (no bound)."""
    nu = n * u
    return nu / (1.0 - nu) if nu < 1.0 else _INF


def _json_number(v: float) -> object:
    """A float for JSON; non-finite values as the strings the C++ side parses back."""
    v = float(v)
    if math.isfinite(v):
        return v
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


def _with_ranges(
    model: onnx.ModelProto, input_ranges: Optional[Dict[str, Tuple]]
) -> onnx.ModelProto:
    """``model`` with ``input_ranges`` appended as range annotations, as
    :func:`onnxsim.interval.propagate` hands them to the C++ propagation (the last
    annotation of a name wins, so explicit ranges override the model's own)."""
    if not input_ranges:
        return model
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for k, (lo, hi) in input_ranges.items():
        entry = m.metadata_props.add()
        entry.key = _ranges.KEY_PREFIX + k
        entry.value = json.dumps(
            {"min": _interval._json_bound(lo), "max": _interval._json_bound(hi)}
        )
    return m


def _zonotope_hints(
    model: onnx.ModelProto, input_ranges: Optional[Dict[str, Tuple]]
) -> onnx.ModelProto:
    """Zonotope ranges of every tensor as the ``range_hints`` model of ``fp_roundoff_bound``.

    Plain interval arithmetic inflates a magnitude by about ``sum|w|`` per layer (the
    dependency problem); every roundoff term scales with these magnitudes, so tighter
    ranges directly tighten the bound. The pass intersects them with its interval ranges
    (both enclose the real value, so the intersection is sound).
    """
    from . import zonotope

    z = zonotope.propagate(model, input_ranges)
    hints = onnx.ModelProto()
    for name in z.tensors:
        lo, hi = (np.asarray(b, dtype=np.float64) for b in z.bounds(name))
        if lo.shape != hi.shape:
            lo, hi = np.broadcast_arrays(lo, hi)
        hints.graph.initializer.extend(
            [
                numpy_helper.from_array(np.ascontiguousarray(lo), "lo:" + name),
                numpy_helper.from_array(np.ascontiguousarray(hi), "hi:" + name),
            ]
        )
    return hints


class _Forward:
    """The decoded result of one ``fp_roundoff_bound`` run."""

    def __init__(self, res: Any) -> None:
        assert res.model is not None
        self.info: Dict[str, Any] = res.info
        self.err: Dict[str, np.ndarray] = {}
        self.local: Dict[str, np.ndarray] = {}
        for t in res.model.graph.initializer:
            if t.name.startswith("err:"):
                self.err[t.name[4:]] = numpy_helper.to_array(t)
            elif t.name.startswith("local:"):
                self.local[t.name[6:]] = numpy_helper.to_array(t)


def _forward(
    model: onnx.ModelProto,
    hints: onnx.ModelProto,
    precision: str,
    lib: LibmModel,
    bn_ulps: float,
    weights_exact: Optional[bool],
    input_exact: bool,
) -> _Forward:
    options: Dict[str, Any] = {
        "precision": precision,
        "lib_rel": json.dumps({k: _json_number(v) for k, v in lib.rel.items()}),
        "lib_abs": json.dumps({k: _json_number(v) for k, v in lib.abs_.items()}),
        "bn_ulps": float(bn_ulps),
        "input_exact": bool(input_exact),
    }
    if weights_exact is not None:
        options["weights_exact"] = bool(weights_exact)
    return _Forward(run_pass("fp_roundoff_bound", model, hints, **options))


def _tighten_errors(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]],
    fw: _Forward,
    input_exact: bool,
    notes: List[str],
) -> None:
    """Replace the ``|W|``-style forward bounds by a zonotope difference (correlation-aware).

    The forward recursion carries a layer's error through ``|W|``, i.e. it assumes the
    error of every unit can align against the sign of every weight, and it compounds that
    per layer (about ``sum|w|`` per layer: ~1e4x pessimistic at depth 3, ~1e8x at depth 6
    in measurements). The true propagation is ``W @ e``, where signs cancel.

    Here every rounding event becomes a bounded noise symbol. Its radius is the local
    radius the first pass already certified (the rounding a node adds when applied to its
    *computed* inputs, evaluated against sound magnitude bounds), so the executed model is
    contained in "the real model with those bounded perturbations added after each node".
    :func:`onnxsim.zonotope.bound_difference` of that perturbed model against the clean one,
    on shared noise symbols, then gives ``|perturbed - clean|`` with the weights acting as
    ``W`` not ``|W|``. Both bounds are sound; the elementwise minimum is kept (in ``fw.err``).
    """
    from . import zonotope

    g = model.graph
    err, local = fw.err, fw.local
    if fw.info["overflowed"]:
        # The noise model assumes finite arithmetic. If a value may overflow, execution can
        # return inf and no finite difference bound applies; keep the first pass's infinity.
        notes.append("tight pass skipped: a value may overflow the format")
        return
    if not fw.info["tight_ok"]:
        notes.append(
            "tight pass skipped: a node's rounding is not expressible as noise (e.g. Gemm alpha/beta)"
        )
        return
    if not input_exact or any(
        np.any(err[t.name]) for t in g.initializer if t.name in err
    ):
        notes.append(
            "tight pass skipped: inputs/constants are not exactly representable in this precision"
        )
        return
    names = [t for t, r in local.items() if np.any(r)]
    if any(not np.all(np.isfinite(local[t])) for t in names):
        notes.append("tight pass skipped: a rounding radius is unbounded")
        return
    n_in = int(fw.info["n_free_input_elements"])
    n_noise = sum(local[t].size for t in names)
    if n_in + n_noise > _TIGHT_MAX_SYMBOLS:
        notes.append(
            f"tight pass skipped: {n_in + n_noise} noise symbols > {_TIGHT_MAX_SYMBOLS}"
        )
        return
    if not names:
        return
    targets = set(names)
    noise_in = {t: f"__fp_noise_{k}" for k, t in enumerate(names)}

    def extended(noisy: bool) -> onnx.ModelProto:
        m = onnx.ModelProto()
        m.CopyFrom(model)
        del m.graph.value_info[:]
        for t in names:  # the clean model declares (and ignores) the noise inputs
            m.graph.input.append(
                onnx.helper.make_tensor_value_info(
                    noise_in[t], onnx.TensorProto.FLOAT, list(err[t].shape)
                )
            )
        if not noisy:
            return m
        nodes = []
        for node in m.graph.node:
            adds = []
            for idx, o in enumerate(node.output):
                if o in targets:
                    node.output[idx] = o + "__pre"
                    adds.append(
                        onnx.helper.make_node(
                            "Add", [o + "__pre", noise_in[o]], [o], name=o + "__noise"
                        )
                    )
            nodes.append(node)
            nodes.extend(adds)
        del m.graph.node[:]
        m.graph.node.extend(nodes)
        return m

    try:
        ranges = dict(input_ranges or {})
        ranges.update({noise_in[t]: (-local[t], local[t]) for t in names})
        diff = zonotope.bound_difference(extended(False), extended(True), ranges)
    except Exception as e:  # never let the optional tightening break the sound bound
        notes.append(f"tight pass failed ({type(e).__name__}: {e}); forward bound kept")
        return
    improved = 0
    for o in g.output:
        d = diff.max_abs.get(o.name)
        if d is None or o.name not in err or d.shape != err[o.name].shape:
            continue
        new = np.minimum(err[o.name], d)
        improved += int(np.any(new < err[o.name]))
        err[o.name] = new
    notes.extend(f"tight pass (zonotope): {n}" for n in diff.notes)
    notes.append(f"tight pass: tightened {improved} of {len(g.output)} outputs")


def roundoff_bound(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    precision: str = "fp32",
    lib: Optional[LibmModel] = None,
    bn_ulps: float = 8.0,
    weights_exact: Optional[bool] = None,
    input_exact: bool = True,
    ranges: str = "auto",
    tight: bool = True,
) -> RoundoffResult:
    """Certified bound on ``|float execution - real semantics|`` for inputs in a box.

    :param input_ranges: ``{input: (lo, hi)}`` (merged over ``onnxsim.ranges`` annotations on
        the model). Without a box the real-value ranges are unbounded and every error that
        depends on a magnitude is ``inf`` -- the bound is meaningless without one.
    :param precision: ``"fp32"`` (default), ``"fp16"`` or ``"bf16"``: the format the model is
        executed in. Constants stored in a wider format are rounded to it (relative error ``u``).
    :param lib: error model of the elementary functions (see :class:`LibmModel`); an assumption.
    :param bn_ulps: relative error, in units of ``u``, of BatchNorm's re-derived constants
        (covers the unfused run-time form and the folded-into-weights form).
    :param weights_exact: force constants exact (``True``) or rounded (``False``); default is
        automatic from the stored dtype versus ``precision``.
    :param input_exact: the box holds numbers already representable in ``precision``.
    :param ranges: where the real-value magnitudes come from. ``"interval"``: plain interval
        arithmetic (cheap, but inflates magnitudes ~``sum|w|`` per layer, so deep-net bounds are
        very loose). ``"zonotope"``: intersect with :func:`onnxsim.zonotope.propagate` ranges
        (much tighter; dense, small/medium nets only; raises if it cannot run). ``"auto"``
        (default): zonotope when affordable, else interval, noted in ``notes``.
    :param tight: after the forward bound, also run the correlation-aware pass
        (:func:`_tighten_errors`) and keep the elementwise minimum of the two sound
        bounds. Needs a bounded box and a modest graph (dense generators); otherwise skipped
        with a note and the forward bound stands.

    Returns per-tensor and per-output elementwise bounds. Tensors the analysis cannot size
    (unknown shape) are absent from ``errors``; an output without a bound is absent from
    ``outputs`` and ``worst`` is then ``inf``.
    """
    if precision not in PRECISIONS:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {sorted(PRECISIONS)}"
        )
    if ranges not in ("interval", "zonotope", "auto"):
        raise ValueError(
            f"unknown ranges {ranges!r}; expected interval, zonotope or auto"
        )
    lib = lib or DEFAULT_LIBM
    annotated = _with_ranges(model, input_ranges)

    def forward(hints: onnx.ModelProto) -> _Forward:
        return _forward(
            annotated, hints, precision, lib, bn_ulps, weights_exact, input_exact
        )

    notes: List[str] = []
    fw: Optional[_Forward] = None
    hints: Optional[onnx.ModelProto] = None
    if ranges == "zonotope":
        hints = _zonotope_hints(model, input_ranges)  # raises if it cannot run
    elif ranges == "auto":
        fw = forward(onnx.ModelProto())  # the interval-only bound, and the input size
        n_in = int(fw.info["n_input_elements"])
        if n_in > _ZONOTOPE_MAX_INPUTS:
            notes.append(
                f"zonotope ranges skipped: {n_in} input elements > {_ZONOTOPE_MAX_INPUTS}"
            )
        else:
            try:
                hints = _zonotope_hints(model, input_ranges)
            except Exception as e:  # unbounded input, memory, unsupported shape...
                notes.append(
                    f"zonotope ranges unavailable ({type(e).__name__}: {e}); interval ranges used"
                )
    if hints is not None or fw is None:
        fw = forward(hints if hints is not None else onnx.ModelProto())
    notes.extend(fw.info["notes"])
    if tight:
        _tighten_errors(model, input_ranges, fw, input_exact, notes)
    notes.extend(fw.info["output_notes"])
    outputs = {o: fw.err[o] for o in fw.info["outputs"]}
    return RoundoffResult(
        precision, fw.err, outputs, notes, list(fw.info["unsupported"])
    )


@dataclasses.dataclass
class Tolerance:
    """Certified tolerance for comparing the executions of two models; see :func:`tolerance_for`."""

    atol: Dict[str, float]  # per output: |orig_run - simplified_run| <= atol (absolute)
    real_difference: Dict[
        str, float
    ]  # part from real-arithmetic reasoning (zonotope bound)
    roundoff_orig: Dict[str, float]
    roundoff_simplified: Dict[str, float]
    notes: List[str]

    @property
    def worst(self) -> float:
        return float(max(self.atol.values())) if self.atol else _INF

    @property
    def bounded(self) -> bool:
        return bool(np.isfinite(self.worst))


def tolerance_for(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    precision: str = "fp32",
    lib: Optional[LibmModel] = None,
) -> Tolerance:
    """Certified ``atol`` so that ``|run(orig) - run(simplified)| <= atol`` for every input in the box.

    ``|o^ - s^| <= |o^ - o| + |o - s| + |s - s^|``: the two models' roundoff bounds
    (:func:`roundoff_bound`) plus the real-arithmetic difference bound
    (:func:`onnxsim.zonotope.bound_difference`). Absolute only -- there is no rtol, which keeps
    it sound where an output crosses zero. All assumptions of :func:`roundoff_bound` apply to both
    models (notably the library-function error model and execution-as-written).
    """
    from . import zonotope

    diff = zonotope.bound_difference(orig, simplified, input_ranges)
    ra = roundoff_bound(orig, input_ranges, precision, lib)
    rb = roundoff_bound(simplified, input_ranges, precision, lib)
    names = [o.name for o in orig.graph.output]
    atol: Dict[str, float] = {}
    d_real: Dict[str, float] = {}
    r_a: Dict[str, float] = {}
    r_b: Dict[str, float] = {}
    notes = (
        [f"zonotope: {n}" for n in diff.notes]
        + [f"orig: {n}" for n in ra.notes]
        + [f"simplified: {n}" for n in rb.notes]
    )
    for nm in names:
        d = diff.max_abs.get(nm)
        d_real[nm] = (
            float(np.max(d))
            if d is not None and np.size(d)
            else (_INF if d is None else 0.0)
        )
        r_a[nm] = float(np.max(ra.outputs[nm])) if nm in ra.outputs else _INF
        r_b[nm] = float(np.max(rb.outputs[nm])) if nm in rb.outputs else _INF
        atol[nm] = d_real[nm] + r_a[nm] + r_b[nm]
    return Tolerance(atol, d_real, r_a, r_b, notes)
