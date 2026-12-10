"""Interval analysis of an ONNX model, and quantization bounds built on it.

``propagate(model, input_ranges)`` computes, for every tensor, an elementwise
``[lo, hi]`` that encloses every value the tensor can take for inputs inside the
given box. ``quantization_bounds`` then answers, per MatMul/Gemm/Conv with
constant weights and *from the reachable activation range instead of the
scheme's full range*:

* the worst-case int32 accumulator magnitude, and whether it can overflow
  int32 or lose integer exactness in a float32 cast (2**24). This is the same
  question ``onnxsim.precision_estimator`` answers with ``K * 127 * 255``, which
  assumes the activation can use all 8 bits; the interval bound uses the
  activation range the model can actually produce, so it is never looser and is
  often several times tighter;
* a certified worst-case output error from rounding weights and activations to
  their grids (``eps_x*sum|w| + eps_w*sum|x| + K*eps_x*eps_w``, the lemma proved
  in ``tests/test_formal_verify_quantized_mac_bound.py``), as a fraction of the
  layer's output range;
* the activation scale / zero-point that range implies.

Transfer functions use midpoint-radius arithmetic (linear ops, products),
monotonicity (Relu, Sigmoid, Tanh, ...), and applying the op to ``lo`` and ``hi``
separately for data movement (Reshape, Slice, Concat, ...). An op without a rule
yields an unbounded interval for its outputs, never a wrong bound.

The propagation itself is C++ (the ``interval_propagate`` and
``interval_quant_bounds`` passes, ``onnxsim/ported_interval.{h,cpp}``, also
reachable from the C API, Rust and WebAssembly through the pass registry);
this module packs the arguments and rebuilds the Python result types.

What an interval means, so it is not over-read:

* It encloses the **real-number** function, computed in float64 with a small
  relative widening. Running the model in float32 can exceed the enclosure by
  float32 rounding (about 1e-6 relative per op); ``slack`` in
  :func:`contains` is for that.
* Plain intervals lose correlations (``x - x`` is not 0), so bounds loosen with
  depth and with residual/branching structure. They are sound, not tight.
* The quantization numbers are worst-case over the box, not an estimate of
  accuracy on real data. A calibrated scale is usually far narrower than the
  interval range; use this to prove safety and spot risk, and calibration to
  choose scales.
"""

import dataclasses
import json
import math
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import onnx
from onnx import numpy_helper

from . import ranges as _ranges
from . import shape_ranges as _sr
from .passes import run_pass

Interval = Tuple[np.ndarray, np.ndarray]

_INF = np.inf


@dataclasses.dataclass
class RangedTensor:
    """A tensor whose *shape* is only known to lie in ranges (see :mod:`shape_ranges`).

    ``hull`` is one ``(lo, hi)`` enclosing **every** element: with a dynamic number of
    elements there is no fixed per-element array to hold, so the interval is the
    scalar hull. Such tensors live in :attr:`IntervalResult.ranged`, not in
    :attr:`IntervalResult.intervals`.
    """

    shape: _sr.Shape
    hull: Tuple[float, float]


@dataclasses.dataclass
class IntervalResult:
    intervals: Dict[str, Interval]
    unsupported: List[str]  # op types that fell back to "unbounded"
    #: Tensors whose shape is ranged (data-dependent ops such as NonZero/TopK, dynamic
    #: inputs, and anything computed from them) -- ``name -> RangedTensor``. Tensors
    #: with a fully known shape stay in ``intervals`` exactly as before.
    ranged: Dict[str, RangedTensor] = dataclasses.field(default_factory=dict)

    @property
    def ranged_names(self) -> List[str]:
        return sorted(self.ranged)

    def hull(self, name: str) -> Tuple[float, float]:
        if name in self.ranged:
            return self.ranged[name].hull
        lo, hi = self.intervals[name]
        return float(np.min(lo)), float(np.max(hi))

    def shape(self, name: str) -> _sr.Shape:
        """Ranged shape of a tensor (exact dims for tensors in ``intervals``)."""
        if name in self.ranged:
            return self.ranged[name].shape
        return _sr.from_ints(self.intervals[name][0].shape)

    def contains(self, name: str, value: np.ndarray, slack: float = 1e-4) -> bool:
        """Is ``value`` inside the interval of ``name``, up to relative+absolute ``slack``?

        For a ranged tensor this also requires the value's shape to be one of the
        shapes the ranged shape allows.
        """
        v = np.asarray(value, dtype=np.float64)
        pad = slack * (1.0 + np.abs(v))
        if name in self.ranged:
            r = self.ranged[name]
            if not _sr.contains_shape(r.shape, v.shape):
                return False
            return bool(np.all(v >= r.hull[0] - pad) and np.all(v <= r.hull[1] + pad))
        lo, hi = self.intervals[name]
        return bool(np.all(v >= lo - pad) and np.all(v <= hi + pad))


def einsum_term_count(equation: str, shapes: List[Tuple[int, ...]]) -> int:
    """Upper bound on the products summed into one output element."""
    if not equation or "..." in equation:
        return max(
            1, int(np.prod([max(1, int(np.prod(s, dtype=np.int64))) for s in shapes]))
        )
    lhs, arrow, rhs = equation.partition("->")
    terms = lhs.split(",")
    sizes: Dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        for label, dim in zip(term, shape):
            sizes.setdefault(label, dim)
    if arrow:
        kept = set(rhs)
    else:
        counts: Dict[str, int] = {}
        for term in terms:
            for label in term:
                counts[label] = counts.get(label, 0) + 1
        kept = {label for label, n in counts.items() if n == 1}
    return max(1, math.prod(d for label, d in sizes.items() if label not in kept))


def _widen(lo: np.ndarray, hi: np.ndarray) -> Interval:
    eps = 64 * np.finfo(np.float64).eps
    with np.errstate(invalid="ignore"):
        lo = np.where(np.isfinite(lo), lo - eps * np.abs(lo), lo)
        hi = np.where(np.isfinite(hi), hi + eps * np.abs(hi), hi)
    return lo, hi


def _unbounded(shape) -> Interval:
    return np.full(shape, -_INF), np.full(shape, _INF)


def _point(a: np.ndarray) -> Interval:
    a = np.asarray(a)
    return a, a


def _is_point(iv: Interval) -> bool:
    return iv[0] is iv[1] or (
        iv[0].shape == iv[1].shape and np.array_equal(iv[0], iv[1])
    )


def _finite(iv: Interval) -> bool:
    return bool(np.all(np.isfinite(iv[0])) and np.all(np.isfinite(iv[1])))


_INT_RANGE = {
    onnx.TensorProto.INT8: (-(2**7), 2**7 - 1),
    onnx.TensorProto.UINT8: (0, 2**8 - 1),
    onnx.TensorProto.INT16: (-(2**15), 2**15 - 1),
    onnx.TensorProto.UINT16: (0, 2**16 - 1),
    onnx.TensorProto.INT32: (-(2**31), 2**31 - 1),
    onnx.TensorProto.UINT32: (0, 2**32 - 1),
}


def _elem_types(model: onnx.ModelProto) -> Dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model)
    g = inferred.graph
    types = {}
    for vi in [*g.input, *g.value_info, *g.output]:
        if vi.type.tensor_type.elem_type:
            types[vi.name] = vi.type.tensor_type.elem_type
    for t in model.graph.initializer:
        types[t.name] = t.data_type
    return types


def _attrs(node: onnx.NodeProto) -> Dict[str, Any]:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


class _Runner:
    """Evaluate a single ONNX node on float64/int arrays via onnx's reference evaluator."""

    def __init__(self, model: onnx.ModelProto):
        self.opsets = list(model.opset_import)
        self.ir = model.ir_version

    def run(
        self, node: onnx.NodeProto, inputs: List[np.ndarray], **override
    ) -> List[np.ndarray]:
        from onnx.reference import ReferenceEvaluator

        # Interval arrays are float64 but constants (initializers) are usually float32,
        # and the reference evaluator rejects a binary op on mixed float dtypes (MatMul
        # with a float32 weight, for one) -- which would silently turn the op into
        # "unsupported". Promote every float operand to float64.
        inputs = [
            np.asarray(a, dtype=np.float64)
            if np.asarray(a).dtype.kind == "f"
            else np.asarray(a)
            for a in inputs
        ]
        n = onnx.NodeProto()
        n.CopyFrom(node)
        names = [f"i{k}" for k in range(len(inputs))]
        del n.input[:]
        n.input.extend(names)
        del n.output[:]
        n.output.extend(f"o{k}" for k in range(max(1, len(node.output))))
        for key, val in override.items():
            for a in list(n.attribute):
                if a.name == key:
                    n.attribute.remove(a)
            n.attribute.append(onnx.helper.make_attribute(key, val))
        g = onnx.helper.make_graph(
            [n], "n",
            [onnx.helper.make_tensor_value_info(nm, onnx.helper.np_dtype_to_tensor_dtype(np.asarray(a).dtype), np.asarray(a).shape)
             for nm, a in zip(names, inputs)],
            [onnx.helper.make_empty_tensor_value_info(o) for o in n.output],
        )  # fmt: skip
        m = onnx.helper.make_model(g, opset_imports=self.opsets)
        m.ir_version = self.ir
        return list(ReferenceEvaluator(m).run(None, dict(zip(names, inputs))))


# --------------------------------------------------------------------------
# Propagation: the C++ ``interval_propagate`` pass
# --------------------------------------------------------------------------


def _json_number(v: float) -> Any:
    """A float for JSON; non-finite values as the strings numpy parses back."""
    v = float(v)
    if math.isfinite(v):
        return v
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


def _json_bound(b: Any) -> Any:
    """``np.asarray(b, float64)`` as (nested) JSON lists, non-finite values as strings."""
    a = np.asarray(b, dtype=np.float64)
    if a.ndim == 0:
        return _json_number(a.item())
    return [_json_bound(x) for x in a]


def _spec_json(s: Any) -> Any:
    """One ``input_shapes`` dim: an int, ``[lo, hi]`` or ``None``."""
    if s is None:
        return None
    if isinstance(s, (int, np.integer)):
        return int(s)
    return [int(s[0]), None if s[1] is None else int(s[1])]


def _shape_from_json(v: Any) -> Optional[_sr.Shape]:
    if v is None:
        return None
    return tuple(
        _sr.Dim(int(lo), None if hi is None else int(hi), sym) for lo, hi, sym in v
    )


def _shape_to_json(shape: Sequence[_sr.Dim]) -> List[Any]:
    return [[int(d.lo), None if d.hi is None else int(d.hi), d.sym] for d in shape]


class _ResultTensors:
    """The tensors of an ``interval_propagate`` result model, decoded on demand."""

    def __init__(
        self,
        result_model: onnx.ModelProto,
        info: Dict[str, Any],
        model: onnx.ModelProto,
    ):
        self.tensors = {t.name: t for t in result_model.graph.initializer}
        self.inits = {t.name: t for t in model.graph.initializer}
        self.init_points = set(info["init_points"])
        self.order: List[str] = list(info["order"])

    def interval(self, name: str) -> Interval:
        if name in self.init_points:
            a = numpy_helper.to_array(self.inits[name])
            return a, a
        pt = self.tensors.get("pt:" + name)
        if pt is not None:
            a = numpy_helper.to_array(pt)
            return a, a
        return (
            numpy_helper.to_array(self.tensors["lo:" + name]),
            numpy_helper.to_array(self.tensors["hi:" + name]),
        )

    def hull(self, name: str) -> Tuple[float, float]:
        h = numpy_helper.to_array(self.tensors["ranged:" + name])
        return float(h[0]), float(h[1])


class _LazyIntervals(Mapping):
    """The static intervals of a (partial) run, as the ``intervals`` a shape fallback reads."""

    def __init__(self, tensors: _ResultTensors):
        self._t = tensors
        self._names = set(tensors.order)
        self._cache: Dict[str, Interval] = {}

    def __getitem__(self, name: str) -> Interval:
        if name not in self._names:
            raise KeyError(name)
        if name not in self._cache:
            self._cache[name] = self._t.interval(name)
        return self._cache[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._t.order)

    def __len__(self) -> int:
        return len(self._t.order)


def propagate(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    input_shapes: Optional[Dict[str, Sequence[Any]]] = None,
    shape_fallback: Optional[
        Callable[
            [onnx.NodeProto, List[Optional[_sr.Shape]], Dict[str, Interval]],
            Sequence[Optional[_sr.Shape]],
        ]
    ] = None,
) -> IntervalResult:
    """Propagate input boxes through ``model``; see the module docstring for guarantees.

    :param input_ranges: ``{input: (lo, hi)}`` (scalars or arrays). Merged over the
        model's own ``onnxsim.range.*`` annotations; an input with neither is unbounded.
    :param input_shapes: optional ``{input: [dim, ...]}`` overriding an input's shape,
        each ``dim`` an ``int``, a ``(lo, hi)`` range, or ``None`` (unbounded). An input
        whose shape is not fully static (a ``dim_param`` or an unknown dim) becomes a
        :class:`RangedTensor` (value hull only) instead of being dropped; tensors that
        depend on a data-dependent op (``NonZero``, ``TopK``, ...) do too. See
        :mod:`onnxsim.shape_ranges`.
    :param shape_fallback: optional ``f(node, input_shapes, intervals) -> output_shapes``
        called for a node this module has no rule for (an op unsupported for ranged
        operands, say ``Conv`` with a dynamic batch) whose output shapes are still
        unknown. ``input_shapes`` holds each operand's ranged shape (``None`` for an
        omitted or unknown operand), ``intervals`` the static intervals computed so far
        (so a rule can read a constant such as ``Resize``'s scales). Each shape it returns
        (aligned with ``node.output``; ``None`` for "cannot say") becomes a
        :class:`RangedTensor` with an unbounded value hull, so downstream nodes keep
        going. A rule must be sound: the returned dims contain the dims of every valid
        execution. ``onnxsim.shape_cost`` uses this; the default (``None``) changes nothing.
    """
    m = model
    if input_ranges:
        # explicit ranges travel as range annotations appended after the model's own
        # (the last annotation of a name wins, as in ``ranges.get_ranges``)
        m = onnx.ModelProto()
        m.CopyFrom(model)
        for k, (lo, hi) in input_ranges.items():
            entry = m.metadata_props.add()
            entry.key = _ranges.KEY_PREFIX + k
            entry.value = json.dumps({"min": _json_bound(lo), "max": _json_bound(hi)})
    options: Dict[str, Any] = {}
    if input_shapes:
        options["input_shapes"] = json.dumps(
            {k: [_spec_json(s) for s in v] for k, v in input_shapes.items()}
        )
    # A Python shape fallback is replayed: each run reports the nodes that failed with
    # unknown outputs (and their operand shapes); the shapes the fallback states for
    # them are forced onto those outputs in the next run, until nothing new is learnt.
    overrides: Dict[str, List[Any]] = {}
    asked: set = set()
    while True:
        if overrides:
            options["shape_overrides"] = json.dumps(overrides)
        res = run_pass("interval_propagate", m, **options)
        assert res.model is not None
        tensors = _ResultTensors(res.model, res.info, model)
        if shape_fallback is None:
            break
        learnt = False
        lazy = _LazyIntervals(tensors)
        for index, shapes_json in res.info["failed"]:
            if index in asked:
                continue
            asked.add(index)
            node = model.graph.node[index]
            in_shapes = [_shape_from_json(s) for s in shapes_json]
            try:
                out_shapes = shape_fallback(node, in_shapes, lazy)  # type: ignore[arg-type]
            except Exception:  # a rule that cannot say leaves the outputs unknown
                continue
            for o, shape in zip(node.output, out_shapes):
                if o and shape is not None and o not in overrides:
                    overrides[o] = _shape_to_json(shape)
                    learnt = True
        if not learnt:
            break
    intervals = {name: tensors.interval(name) for name in tensors.order}
    ranged = {
        name: RangedTensor(_shape_from_json(shape) or (), tensors.hull(name))
        for name, shape in res.info["ranged"]
    }
    return IntervalResult(intervals, list(res.info["unsupported"]), ranged)


def declare_input_dims(
    model: onnx.ModelProto, input_shapes: Dict[str, Sequence[Any]]
) -> onnx.ModelProto:
    """A copy of ``model`` whose graph inputs carry the dims of ``input_shapes``.

    ONNX shape inference works from the declared input shapes, so after an override they must
    describe the analysed model: an ``int`` becomes a static dim, anything else (a ``(lo, hi)`` range
    or ``None``) an unnamed symbolic dim. Without this, a model exported with static shapes would
    keep its static inferred shapes for tensors that an override has made dynamic.
    """
    m = onnx.ModelProto()
    m.CopyFrom(model)
    stale = False  # an override contradicts a declared *static* dim
    for vi in m.graph.input:
        spec = input_shapes.get(vi.name)
        if spec is None or not vi.type.HasField("tensor_type"):
            continue
        declared = [
            int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else None
            for d in vi.type.tensor_type.shape.dim
        ]
        if len(declared) != len(spec) or any(
            dv is not None and not (isinstance(s, (int, np.integer)) and int(s) == dv)
            for dv, s in zip(declared, spec)
        ):
            stale = True
    if stale:
        # shapes the exporter declared for intermediates and outputs describe the *export*, not the
        # override, and ONNX inference would keep them: drop them so they are re-derived
        del m.graph.value_info[:]
        for vo in m.graph.output:
            if vo.type.HasField("tensor_type"):
                vo.type.tensor_type.ClearField("shape")
    for vi in m.graph.input:
        spec = input_shapes.get(vi.name)
        if spec is None:
            continue
        del vi.type.tensor_type.shape.dim[:]
        vi.type.tensor_type.shape.SetInParent()
        for i, s in enumerate(spec):
            d = vi.type.tensor_type.shape.dim.add()
            if isinstance(s, (int, np.integer)):
                d.dim_value = int(s)
            else:
                d.dim_param = f"__override_{vi.name}_{i}"
    return m


# --------------------------------------------------------------------------
# Quantization bounds
# --------------------------------------------------------------------------

INT32_MAX = 2**31 - 1
FP32_EXACT_INT = 2**24


@dataclasses.dataclass
class LayerQuantBound:
    node: str
    op_type: str
    reduction_depth: int
    act_range: Tuple[float, float]
    act_scale: float
    act_zero_point: int
    acc_bound: int  # worst-case |int32 accumulator| from the activation range
    acc_bound_full_range: int  # what K*qmax_w*qmax_act would give, for comparison
    int32_safe: bool
    fp32_cast_exact: bool
    max_abs_error: (
        float  # certified worst-case |float - quantized| of any output element
    )
    output_width: float  # width of the output interval hull
    notes: str = ""

    @property
    def relative_error(self) -> float:
        # An unbounded output interval means the error cannot be compared to the output
        # range at all: that is "unknown" (nan), not a tiny ratio.
        if not np.isfinite(self.output_width):
            return float("nan")
        return (
            self.max_abs_error / self.output_width
            if self.output_width > 0
            else float("inf")
        )

    @property
    def tightening(self) -> float:
        return self.acc_bound_full_range / max(1, self.acc_bound)


def _pack_for_bounds(model: onnx.ModelProto, result: IntervalResult) -> onnx.ModelProto:
    """The intervals ``quantization_bounds`` reads (layer inputs and outputs) as a model."""
    wanted = []
    for node in model.graph.node:
        if node.op_type in ("Conv", "MatMul", "Gemm") and len(node.input) >= 2:
            wanted.append(node.input[0])
            if node.output:
                wanted.append(node.output[0])
    m = onnx.ModelProto()
    seen = set()
    for name in wanted:
        if name in seen or name not in result.intervals:
            continue
        seen.add(name)
        lo, hi = (np.asarray(a, dtype=np.float64) for a in result.intervals[name])
        if lo.shape != hi.shape:
            lo, hi = np.broadcast_arrays(lo, hi)
        m.graph.initializer.extend(
            [
                numpy_helper.from_array(np.ascontiguousarray(lo), "lo:" + name),
                numpy_helper.from_array(np.ascontiguousarray(hi), "hi:" + name),
            ]
        )
    return m


def quantization_bounds(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    weight_bits: int = 8,
    act_bits: int = 8,
    result: Optional[IntervalResult] = None,
) -> List[LayerQuantBound]:
    """Per-layer int-quantization bounds from interval analysis (see module docstring).

    Weights: symmetric per-output-channel. Activations: asymmetric, scale and
    zero point from the interval hull of the layer input (extended to include 0,
    as ONNX's QuantizeLinear conventions do). Layers whose input interval is
    unbounded, or whose weight is not a constant, are omitted.
    """
    result = result or propagate(model, input_ranges)
    info = run_pass(
        "interval_quant_bounds",
        model,
        _pack_for_bounds(model, result),
        weight_bits=int(weight_bits),
        act_bits=int(act_bits),
    ).info
    return [
        LayerQuantBound(
            node=b["node"],
            op_type=b["op_type"],
            reduction_depth=int(b["reduction_depth"]),
            act_range=(float(b["act_range"][0]), float(b["act_range"][1])),
            act_scale=float(b["act_scale"]),
            act_zero_point=int(b["act_zero_point"]),
            acc_bound=int(b["acc_bound"]),
            acc_bound_full_range=int(b["acc_bound_full_range"]),
            int32_safe=bool(b["int32_safe"]),
            fp32_cast_exact=bool(b["fp32_cast_exact"]),
            max_abs_error=float(b["max_abs_error"]),
            output_width=float(b["output_width"]),
        )
        for b in info["layers"]
    ]


def format_quantization_report(bounds: List[LayerQuantBound]) -> str:
    rows = [
        f"{'node':28s} {'K':>6s} {'act range':>20s} {'acc bound':>12s} {'x tighter':>9s} {'int32':>5s} {'fp32':>5s} {'rel err':>8s}"
    ]
    for b in bounds:
        rows.append(
            f"{b.node[:28]:28s} {b.reduction_depth:6d} {f'[{b.act_range[0]:.3g}, {b.act_range[1]:.3g}]':>20s} "
            f"{b.acc_bound:12d} {b.tightening:9.2f} {'ok' if b.int32_safe else 'OVER':>5s} "
            f"{'exact' if b.fp32_cast_exact else 'round':>5s} {b.relative_error:8.3f}"
        )  # fmt: skip
    return "\n".join(rows)
