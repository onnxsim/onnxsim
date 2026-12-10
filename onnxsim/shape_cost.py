"""Certified memory and compute bounds for models with dynamic or data-dependent shapes.

``onnxsim.memory_planning`` and ``onnxsim.model_info`` need static shapes or dim-symbol
polynomials. A model with a bounded dynamic batch (``batch <= 8``), a bounded sequence
(``seq <= 2048``) or a data-dependent op (``NonZero``, ``NonMaxSuppression``, ...) gets no
certified answer from them, although the question a deployment target asks is exactly
"does it provably fit?". :func:`bounds` answers it with **intervals**: for every tensor a
range of element counts and bytes, and for the whole graph a range of

* ``peak_live_bytes`` -- weights resident plus the activations live at once, with
  :mod:`onnxsim.model_info`'s liveness convention (live from production to last use, graph
  outputs to the end, an unconsumed tensor stays live);
* ``macs`` / ``flops`` -- the multiply-accumulates of the compute-dominant operators
  (``Conv``, ``ConvTranspose``, ``Gemm``, ``MatMul``, ``Attention`` and the quantized twins),
  ``flops = 2 * macs``;
* ``mem_access_bytes`` -- every node's inputs (weights included) plus outputs read/written;
* ``arena`` -- a static byte-offset allocation (below).

Shapes come from :func:`onnxsim.interval.propagate` (ranged shapes, shape arithmetic through
``Shape -> Gather -> Concat -> Reshape`` chains, the ``NonZero``/``TopK``/``Compress``/
``Unique``/``NonMaxSuppression`` rules of :mod:`onnxsim.shape_ranges`), extended with
interval shape rules for the ops it has no ranged rule for (``Conv``, pooling, ``Gemm``,
norms, ``Resize``, ``Split``, ``Einsum``, ...), and intersected with what ONNX's own shape
inference states. An op with no rule, a tensor whose dtype is unknown, a dimension without a
range, or a control-flow subgraph makes the affected quantity **unbounded with a note**; it
is never guessed, and a total that depends on one is unbounded too.

What each bound means
---------------------

*Per tensor and per node*: every valid execution with all dynamic dims inside the given
ranges produces tensors whose element counts lie in ``[lo, hi]``. The upper bound is attained
only if every dim sits at its upper bound at once (independent dims; a dim named by the same
``dim_param`` in two inputs is one number at run time, which the bound does not use).

*``peak_live_bytes``*: ``max_t sum_{i live at t} size_i`` is monotone in every size, and which
tensors are live at step ``t`` depends only on the graph and its (fixed) node order, not on
sizes. Evaluating it at the upper (lower) sizes therefore bounds the same quantity for every
shape in range. It is the peak of an *ideal* allocator with zero fragmentation; a real
allocator can need more (that is what ``arena`` is for).

*``arena``*: ``onnxsim.memory_planning``'s greedy planner is **not monotone in sizes** (see
``docs/shape-cost.md``: arena at smaller shapes exceeded arena at larger ones in 3 of 3,000
random graphs), so "plan at the upper-bound shapes" is *not* claimed to bound what the planner
would return at other shapes. What is claimed is smaller and checkable: the plan computed at
the upper-bound shapes assigns every tensor a slot of its *upper-bound* size, so it is a valid
static allocation for **every** shape in range, provided no two tensors that are live together
overlap in the arena. That is verified here independently of the planner (``ArenaPlan.verified``);
a plan that fails the check is dropped with a note.

Soundness is conditional on the model being valid for the sampled dims (an ONNX model that
errors at run time has no execution to bound), on the ranges being honest, and on
:mod:`onnxsim.interval`'s shape rules (cross-checked against onnxruntime in
``tests/test_shape_cost.py``).

Implementation: the analysis (the interval shape rules, MACs, liveness, the arena plan and its
verification) runs in C++ (``onnxsim/ported_shape_cost.cpp``) as the ``shape_cost_bounds``,
``shape_cost_node`` and ``shape_cost_verify_arena`` passes, reachable from every binding through
the pass registry; this module rebuilds its dataclasses from their JSON and keeps the budget
check and the command line. Shape and byte arithmetic is int64 there: a quantity that would
overflow it is reported unbounded.
"""

import argparse
import dataclasses
import json
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import onnx
from onnx import numpy_helper

from . import interval as _interval
from . import shape_ranges as _sr
from .passes import run_pass
from .shape_ranges import Shape

# --------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Bound:
    """An inclusive integer range; ``hi=None`` means unbounded above."""

    lo: int
    hi: Optional[int]

    @property
    def bounded(self) -> bool:
        return self.hi is not None

    def __str__(self) -> str:
        return f"[{self.lo}, {'inf' if self.hi is None else self.hi}]"

    def __add__(self, other: "Bound") -> "Bound":
        return Bound(
            self.lo + other.lo,
            None if self.hi is None or other.hi is None else self.hi + other.hi,
        )

    def scale(self, k: int) -> "Bound":
        return Bound(self.lo * k, None if self.hi is None else self.hi * k)


ZERO = Bound(0, 0)
UNBOUNDED = Bound(0, None)


@dataclasses.dataclass
class TensorBound:
    name: str
    kind: str  # "input" | "weight" | "activation" | "output"
    shape: Optional[Shape]
    bits_per_element: Optional[int]
    numel: Bound
    bytes: Bound
    note: str = ""


@dataclasses.dataclass
class NodeCost:
    name: str
    op_type: str
    macs: Optional[
        Bound
    ]  # None: not a MAC op; UNBOUNDED when it is but cannot be bounded
    mem_access: Bound


@dataclasses.dataclass
class ArenaPlan:
    """A static allocation valid for every shape in range (see the module docstring)."""

    arena_bytes: int
    naive_bytes: int
    tensor_offsets: Dict[
        str, Tuple[int, int]
    ]  # name -> (offset, size at the upper bound)
    verified: bool
    note: str = ""


@dataclasses.dataclass
class CostBounds:
    tensors: Dict[str, TensorBound]
    nodes: List[NodeCost]
    weight_bytes: int
    peak_live_bytes: Bound  # weights + live activations (model_info convention)
    peak_activation_bytes: Bound  # live activations only
    macs: Bound
    mem_access_bytes: Bound
    arena: Optional[ArenaPlan]
    unbounded_tensors: List[str]
    notes: List[str]
    complete: bool  # False: a control-flow subgraph or similar was not analysed

    @property
    def flops(self) -> Bound:
        return self.macs.scale(2)

    def summary(self) -> Dict[str, Any]:
        def b(x: Bound) -> Dict[str, Any]:
            return {"lo": x.lo, "hi": x.hi}

        return {
            "weight_bytes": self.weight_bytes,
            "peak_live_bytes": b(self.peak_live_bytes),
            "peak_activation_bytes": b(self.peak_activation_bytes),
            "arena_bytes": None if self.arena is None else self.arena.arena_bytes,
            "arena_verified": None if self.arena is None else self.arena.verified,
            "macs": b(self.macs),
            "flops": b(self.flops),
            "mem_access_bytes": b(self.mem_access_bytes),
            "complete": self.complete,
            "unbounded_tensors": list(self.unbounded_tensors),
            "notes": list(self.notes),
        }


@dataclasses.dataclass
class BudgetCheck:
    metric: str
    limit: int
    bound: Bound
    status: str  # "proved" (hi <= limit) | "exceeds" (lo > limit) | "unknown"


@dataclasses.dataclass
class BudgetVerdict:
    checks: List[BudgetCheck]
    fits: Optional[
        bool
    ]  # True: every limit proved; False: some limit provably exceeded
    notes: List[str]

    def __str__(self) -> str:
        head = {True: "FITS", False: "DOES NOT FIT", None: "UNKNOWN"}[self.fits]
        lines = [f"budget: {head}"]
        for c in self.checks:
            lines.append(
                f"  {c.metric}: {c.status}  (bound {c.bound}, limit {c.limit})"
            )
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


# --------------------------------------------------------------------------
# The C++ passes (onnxsim/ported_shape_cost.cpp) and their JSON
# --------------------------------------------------------------------------


def _bound(v: Sequence[Any]) -> Bound:
    return Bound(int(v[0]), None if v[1] is None else int(v[1]))


def _shape(v: Any) -> Optional[Shape]:
    return _interval._shape_from_json(v)


def _shape_json(shape: Optional[Shape]) -> Any:
    return None if shape is None else _interval._shape_to_json(shape)


def _dim_range_json(r: Any) -> Any:
    if isinstance(r, (int, np.integer)):
        return int(r)
    return [int(r[0]), None if r[1] is None else int(r[1])]


def _node_model(
    node: onnx.NodeProto, iv: Optional[Dict[str, Any]] = None
) -> onnx.ModelProto:
    """A one-node model for ``shape_cost_node``: the operands with a constant (point)
    interval in ``iv`` become initializers, so a rule can read them (``Resize`` scales)."""
    m = onnx.ModelProto()
    m.graph.node.add().CopyFrom(node)
    for name in dict.fromkeys(x for x in node.input if x):
        v = (iv or {}).get(name)
        if v is not None and np.array_equal(v[0], v[1]):
            m.graph.initializer.append(numpy_helper.from_array(np.asarray(v[0]), name))
    return m


def _run_node(
    node: onnx.NodeProto,
    shapes: Dict[str, Optional[Shape]],
    iv: Optional[Dict[str, Any]] = None,
    alias_pairs: Sequence[Tuple[str, str]] = (),
) -> Dict[str, Any]:
    return run_pass(
        "shape_cost_node",
        _node_model(node, iv),
        shapes=json.dumps({k: _shape_json(v) for k, v in shapes.items()}),
        alias_pairs=json.dumps([list(p) for p in alias_pairs]),
    ).info


def shape_fallback(
    node: onnx.NodeProto, in_shapes: List[Optional[Shape]], iv: Dict[str, Any]
) -> List[Optional[Shape]]:
    """Interval shape rule for ``node`` (the hook :func:`onnxsim.interval.propagate` accepts).

    Returns ``[None] * n_outputs`` for an op without a rule: the outputs stay unknown. The
    rules (``Conv``, pooling, ``Gemm``, norms, ``Resize``, ``Split``, ``Einsum``, ...) live
    in the C++ ``shape_cost_node`` pass; :func:`bounds` applies them inside the C++
    propagation directly. Raises ``ValueError`` where a rule cannot say (malformed node).
    """
    shapes: Dict[str, Optional[Shape]] = {}
    for name, sh in zip(node.input, in_shapes):
        if name and sh is not None:
            shapes[name] = tuple(sh)
    info = _run_node(node, shapes, iv)
    if info["outputs"] is None:
        raise ValueError(info["error"])
    return [_shape(s) for s in info["outputs"]]


def _node_macs(
    node: onnx.NodeProto, shape_of: Callable[[str], Optional[Shape]]
) -> Optional[Bound]:
    """MACs of one node on interval shapes (model_info conventions): ``None`` if it is not
    a MAC op, :data:`UNBOUNDED` when it is but cannot be bounded."""
    names = [x for x in node.input if x]
    if node.output and node.output[0]:
        names.append(node.output[0])
    shapes = {n: shape_of(n) for n in dict.fromkeys(names)}
    macs = _run_node(node, shapes)["macs"]
    return None if macs is None else _bound(macs)


def _alias_allowed(
    node: onnx.NodeProto, x: str, o: str, tensors: Dict[str, TensorBound]
) -> bool:
    """May output ``o`` share storage with input ``x`` of ``node`` at *every* shape in range?

    Unary elementwise and view ops alias their first input with their first output; a
    binary op (``Add``, ``Mul``, ...) only when both tensors provably have one static shape.
    """
    shapes = {n: tensors[n].shape for n in (x, o) if n in tensors}
    return bool(_run_node(node, shapes, alias_pairs=[(x, o)])["alias"][0])


def _verify_plan(
    model: onnx.ModelProto,
    offsets: Dict[str, Tuple[int, int]],
    arena_bytes: int,
    tensors: Dict[str, TensorBound],
    in_names: Set[str],
    out_names: Set[str],
) -> Tuple[bool, str]:
    """Check a plan against the model's liveness, independently of the planner.

    Passes iff (1) every activation has a slot at least as large as its *upper-bound* size
    and inside the arena, and (2) any two tensors that are live together occupy disjoint
    address ranges -- except an in-place pair: the input and output of one node, at the same
    offset, where the node is the input's last use (the planner's documented aliasing).
    Runs the C++ ``shape_cost_verify_arena`` pass.
    """
    info = run_pass(
        "shape_cost_verify_arena",
        model,
        offsets=json.dumps({k: [int(v[0]), int(v[1])] for k, v in offsets.items()}),
        arena_bytes=int(arena_bytes),
        tensors=json.dumps(
            [
                {
                    "name": n,
                    "kind": t.kind,
                    "shape": _shape_json(t.shape),
                    "bytes_hi": t.bytes.hi,
                }
                for n, t in tensors.items()
            ]
        ),
        inputs=sorted(in_names),
        outputs=sorted(out_names),
    ).info
    return bool(info["ok"]), str(info["why"])


def bounds(
    model: Union[onnx.ModelProto, str],
    dim_ranges: Optional[Dict[str, Any]] = None,
    input_shapes: Optional[Dict[str, Sequence[Any]]] = None,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    plan_arena: bool = True,
) -> CostBounds:
    """Certified bounds on memory and compute for every shape allowed by the ranges.

    :param dim_ranges: ``{dim_param: (lo, hi)}`` (or an ``int``, or ``(lo, None)``) for the
        dynamic dimensions of the graph inputs, e.g. ``{"batch": (1, 8), "seq": (1, 2048)}``.
        A dimension with neither a static size nor a range is unbounded.
    :param input_shapes: per-input dim lists (``int``, ``(lo, hi)`` or ``None``), overriding
        the declaration, as in :func:`onnxsim.interval.propagate`.
    :param input_ranges: ``{input: (lo, hi)}`` *value* ranges, which matter for data-dependent
        shapes (a ``TopK`` ``K`` input, a ``NonZero`` over an input known to be positive).
        Other inputs are unbounded (the model's ``onnxsim.range.*`` annotations are not
        needed for shapes and are not used).
    :param plan_arena: also compute (and verify) the static arena plan at the upper bounds.

    The analysis runs in the C++ ``shape_cost_bounds`` pass (``onnxsim/ported_shape_cost.cpp``).
    """
    if isinstance(model, str):
        model = onnx.load(model)
    options: Dict[str, Any] = {"plan_arena": bool(plan_arena)}
    if dim_ranges:
        options["dim_ranges"] = json.dumps(
            {k: _dim_range_json(r) for k, r in dim_ranges.items()}
        )
    if input_shapes:
        options["input_shapes"] = json.dumps(
            {k: [_interval._spec_json(s) for s in v] for k, v in input_shapes.items()}
        )
    if input_ranges:
        options["input_ranges"] = json.dumps(
            {
                k: {"min": _interval._json_bound(lo), "max": _interval._json_bound(hi)}
                for k, (lo, hi) in input_ranges.items()
            }
        )
    info = run_pass("shape_cost_bounds", model, **options).info

    tensors: Dict[str, TensorBound] = {}
    for t in info["tensors"]:
        tensors[t["name"]] = TensorBound(
            name=t["name"],
            kind=t["kind"],
            shape=_shape(t["shape"]),
            bits_per_element=t["bits"],
            numel=_bound(t["numel"]),
            bytes=_bound(t["bytes"]),
            note=t["note"],
        )
    nodes = [
        NodeCost(
            n["name"],
            n["op_type"],
            None if n["macs"] is None else _bound(n["macs"]),
            _bound(n["mem_access"]),
        )
        for n in info["nodes"]
    ]
    arena: Optional[ArenaPlan] = None
    if info["arena"] is not None:
        a = info["arena"]
        arena = ArenaPlan(
            arena_bytes=int(a["arena_bytes"]),
            naive_bytes=int(a["naive_bytes"]),
            tensor_offsets={
                str(k): (int(off), int(size)) for k, off, size in a["tensor_offsets"]
            },
            verified=bool(a["verified"]),
        )
    return CostBounds(
        tensors=tensors,
        nodes=nodes,
        weight_bytes=int(info["weight_bytes"]),
        peak_live_bytes=_bound(info["peak_live_bytes"]),
        peak_activation_bytes=_bound(info["peak_activation_bytes"]),
        macs=_bound(info["macs"]),
        mem_access_bytes=_bound(info["mem_access_bytes"]),
        arena=arena,
        unbounded_tensors=list(info["unbounded_tensors"]),
        notes=list(info["notes"]),
        complete=bool(info["complete"]),
    )


# --------------------------------------------------------------------------
# Budget check
# --------------------------------------------------------------------------


def check_budget(
    model: Union[onnx.ModelProto, str],
    dim_ranges: Optional[Dict[str, Any]] = None,
    memory_bytes: Optional[int] = None,
    macs: Optional[int] = None,
    arena_bytes: Optional[int] = None,
    mem_access_bytes: Optional[int] = None,
    input_shapes: Optional[Dict[str, Sequence[Any]]] = None,
    input_ranges: Optional[Dict[str, Tuple]] = None,
) -> BudgetVerdict:
    """Does the model *provably* fit a deployment target, for every shape in range?

    ``memory_bytes`` limits ``peak_live_bytes`` (weights + live activations, ideal allocator),
    ``arena_bytes`` limits weights-excluded static arena (a real single-buffer allocation),
    ``macs`` the multiply-accumulates, ``mem_access_bytes`` the bytes moved. Each metric is
    ``proved`` when its upper bound is within the limit, ``exceeds`` when even its *lower*
    bound is over it (the model cannot fit), ``unknown`` otherwise (including unbounded).
    ``fits`` is ``True`` only if every given limit is proved, ``False`` if any provably
    exceeds, ``None`` otherwise.
    """
    cb = bounds(model, dim_ranges, input_shapes, input_ranges)
    checks: List[BudgetCheck] = []
    notes = list(cb.notes)

    def judge(metric: str, limit: Optional[int], b: Bound) -> None:
        if limit is None:
            return
        if b.hi is not None and b.hi <= limit:
            st = "proved"
        elif b.lo > limit:
            st = "exceeds"
        else:
            st = "unknown"
        checks.append(BudgetCheck(metric, int(limit), b, st))

    judge("peak_live_bytes", memory_bytes, cb.peak_live_bytes)
    if arena_bytes is not None:
        # Any single-buffer allocator, in-place aliasing or not, must at least hold the largest
        # activation, so that is the only lower bound used for "provably exceeds".
        biggest = max(
            (t.bytes.lo for t in cb.tensors.values() if t.kind != "weight"), default=0
        )
        if cb.arena is not None:
            ab = Bound(biggest, cb.arena.arena_bytes)
        else:
            ab = Bound(biggest, None)
            notes.append("no verified arena plan: the arena budget cannot be proved")
        judge("arena_bytes", arena_bytes, ab)
    judge("macs", macs, cb.macs)
    judge("mem_access_bytes", mem_access_bytes, cb.mem_access_bytes)
    if any(c.status == "exceeds" for c in checks):
        fits: Optional[bool] = False
    elif checks and all(c.status == "proved" for c in checks):
        fits = True
    else:
        fits = None
    return BudgetVerdict(checks, fits, notes)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_range(text: str) -> Tuple[str, Any]:
    name, _, rest = text.partition("=")
    if not name or not rest:
        raise argparse.ArgumentTypeError(f"expected NAME=LO:HI or NAME=N, got {text!r}")
    if ":" not in rest:
        return name, int(rest)
    lo, _, hi = rest.partition(":")
    return name, (int(lo) if lo else 0, int(hi) if hi else None)


def _parse_value_range(text: str) -> Tuple[str, Tuple[float, float]]:
    name, _, rest = text.partition("=")
    lo, _, hi = rest.partition(":")
    if not name or not hi:
        raise argparse.ArgumentTypeError(f"expected NAME=LO:HI, got {text!r}")
    return name, (float(lo), float(hi))


def _fmt(b: Bound) -> str:
    return str(b)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m onnxsim.shape_cost",
        description="Certified memory/compute bounds for dynamic or data-dependent shapes.",
    )
    ap.add_argument("model")
    ap.add_argument(
        "--dim", action="append", default=[], type=_parse_range, metavar="NAME=LO:HI"
    )
    ap.add_argument(
        "--input-range",
        action="append",
        default=[],
        type=_parse_value_range,
        metavar="NAME=LO:HI",
    )
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument(
        "--tensors", action="store_true", help="also list every tensor's bounds"
    )
    ap.add_argument("--budget-memory", type=int, help="limit for peak_live_bytes")
    ap.add_argument(
        "--budget-arena", type=int, help="limit for the static arena (weights excluded)"
    )
    ap.add_argument("--budget-macs", type=int)
    args = ap.parse_args(argv)
    dims = dict(args.dim)
    iranges = dict(args.input_range)
    cb = bounds(args.model, dims, input_ranges=iranges or None)
    verdict = None
    if args.budget_memory or args.budget_arena or args.budget_macs:
        verdict = check_budget(
            args.model, dims, memory_bytes=args.budget_memory, arena_bytes=args.budget_arena,
            macs=args.budget_macs, input_ranges=iranges or None,
        )  # fmt: skip
    if args.json:
        out = cb.summary()
        if args.tensors:
            out["tensors"] = {
                n: {
                    "kind": t.kind,
                    "shape": None if t.shape is None else _sr.shape_str(t.shape),
                    "bytes": {"lo": t.bytes.lo, "hi": t.bytes.hi},
                }
                for n, t in cb.tensors.items()
            }
        if verdict is not None:
            out["budget"] = {
                "fits": verdict.fits,
                "checks": [dataclasses.asdict(c) for c in verdict.checks],
            }
        json.dump(out, sys.stdout, indent=2)
        print()
    else:
        print(f"weights            : {cb.weight_bytes} B")
        print(
            f"peak live bytes    : {_fmt(cb.peak_live_bytes)}  (weights + live activations)"
        )
        print(f"peak activations   : {_fmt(cb.peak_activation_bytes)}")
        if cb.arena is not None:
            print(
                f"static arena       : {cb.arena.arena_bytes} B (verified, naive {cb.arena.naive_bytes} B)"
            )
        print(f"MACs               : {_fmt(cb.macs)}   FLOPs: {_fmt(cb.flops)}")
        print(f"memory access      : {_fmt(cb.mem_access_bytes)}")
        print(
            f"complete analysis  : {cb.complete};  unbounded tensors: {len(cb.unbounded_tensors)}"
        )
        for n in cb.notes:
            print(f"note: {n}")
        if args.tensors:
            for n, t in cb.tensors.items():
                print(
                    f"  {t.kind:10s} {n}: {'?' if t.shape is None else _sr.shape_str(t.shape)}  bytes {t.bytes}"
                )
        if verdict is not None:
            print(verdict)
    return 0 if verdict is None or verdict.fits is not False else 1


if __name__ == "__main__":
    sys.exit(main())
