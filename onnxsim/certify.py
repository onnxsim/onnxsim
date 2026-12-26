"""Translation validation of a simplified model against its original, with Z3.

``certify(orig, simplified)`` tries to *prove* the two models compute the same
outputs, instead of sampling random inputs the way ``onnxsim.model_checking``
does. It needs only the two models -- no rewrite log from the C++ passes -- and
works in four layers, cheapest first:

1. **Structural hashing.** Every tensor of both models gets a canonical id built
   from its op, attributes and input ids (initializers by exact bytes, graph
   inputs by name; a constant that is only transposed or reshaped is a constant, and
   an ``Identity`` has the id of its input). Machine-checked code confirms that two
   tensors with the same id are computed identically (``docs/proved-arith.md``), so
   everything onnxsim left alone is proved equal for free, whatever its size.
   A local function is expanded first. The k-th random draw of one model is matched
   with the k-th of the other: such a proof says the outputs have the same distribution.
2. **Congruence peeling.** If two differing tensors come from the same op with
   the same attributes, and their inputs are pairwise equal, so are they. Inputs that are only
   equal within the tolerance are enough for an op that picks or moves elements or takes the
   greatest or least of some (``Relu``, ``Clip``, ``MaxPool``, ``Concat``, ...): machine-checked
   for ``rtol <= 1``. Any other op can make the difference greater, and then this step proves
   nothing. It keeps nonlinear ops that onnxsim did not touch (``Relu`` after a fused
   ``Conv``) out of the solver.
   **Bounded difference.** Before that, machine-checked rules (``docs/proved-arith.md``) carry
   the range of each tensor and the greatest difference between the models from operator to
   operator: through ``Conv``, ``MatMul`` and ``Gemm`` with constants folded into the weights,
   ``Relu``, ``Clip``, sums, pooling and operators that only move elements. If the difference
   of an output is at most ``atol`` for every input in the range, the verdict is
   ``proved-bound``. The bound grows with each layer, and decides nothing when it is missed.
3. **SMT window.** What is left -- the region a pass actually rewrote -- is
   encoded over exact rationals (Z3 reals) between shared cut points, and Z3 is
   asked for an input where the two sides differ by more than ``atol + rtol*|b|``.
   ``unsat`` is a proof; ``sat`` is a counterexample you can replay.
4. **Spatial shrink** (only when a window is too large for step 3). If every op
   in the window is spatially local (2-D Conv, BatchNormalization, Add/Sub/Mul,
   Neg, Identity, Relu, Clip) and every constant meeting a spatial tensor is
   uniform over space, the window is re-encoded at a smaller spatial size that
   keeps all of its border behaviour, and the verdict is ``proved-reduced``.
   ``proved-reduced`` counts as proved (``CertifyReport.ok``) but is a distinct
   label because the proof rests on the argument below, not on the full-size
   encoding. The argument, in short: an output position depends on a bounded patch
   plus which borders it touches; all interior positions are the same function; a
   top position is fixed by its index and a bottom position by its offset from
   the end. A smaller extent with the same residue modulo the total stride, no
   position touching both borders, and at least one interior position therefore
   contains a twin of every full-size position, with an identical symbolic
   expression. Proving a pointwise tolerance for all of them proves it at full
   size. (Details and the exact conditions: ``_plan_reduction``.) What it does
   NOT cover: windows with any other op (MatMul, Gemm, Reshape, pooling, ...),
   positional constants, per-position input ranges, non-NCHW layouts -- those
   keep their ``skipped`` verdict, with the reason.

   A difference found at the reduced size is lifted to the original shape by
   embedding the violating position's patch (a bottom position is shifted by the
   amount removed) and, when onnxruntime is available, replayed on the two real
   models. ``refuted`` is only reported if the replay reproduces it (or cannot
   run, which the detail text says); a replay that disagrees downgrades to
   ``skipped``, because a false alarm is worse than a skip.

5. **Zonotope fallback** (only for an output that is still ``skipped`` after steps 1-4, and
   only when every graph input has a finite range). ``onnxsim.zonotope`` evaluates both
   models on the *same* input box as affine forms over shared noise symbols and bounds
   ``|orig - simplified|`` per output element; shared structure cancels exactly, which is
   what lets it handle a ``Relu``/``Sigmoid``/``Tanh`` between two rewritten layers that the
   Z3 encoding gives up on. If the certified bound satisfies
   ``bound <= atol + rtol * min|simplified|`` (``min|simplified|`` is a lower bound of
   ``|simplified|`` over the box, zero whenever the output can reach 0, so ``rtol`` only
   helps when it is justified) the verdict is ``proved-affine``; it counts as proved. A bound
   that is merely too large proves nothing: the output stays ``skipped`` with the bound in the
   detail. This step can never produce ``refuted``, because an over-approximation exceeding
   the tolerance does not show a real difference. It is bounded by a cost estimate made from
   shapes alone (the zonotope code is not interruptible), by the overall time budget, and it
   never raises.

   **Rounding alone.** For an output that is not proved, there may be more to say than "skipped".
   If the models are operator for operator the same, except that the constants of some float32
   layers (``Conv``, ``MatMul``, ``Gemm``, with what is folded into them) differ by a few
   roundings, the verdict is ``rounded``: ``CertifyReport.rounding`` has the greatest ratio, and
   machine-checked code confirms it for each layer. It needs no input range and holds at
   any depth, because it is a statement about each layer on its own input and not a bound on the
   difference of the outputs. So it does NOT count as proved (``CertifyReport.ok``).

6. **Certified fp32 tolerance** (opt-in: ``certify(..., atol="certified")``). Steps 1-5 prove
   closeness in *real* arithmetic against the fixed tolerance ``atol=1e-5, rtol=1e-4`` (the
   tolerances ``simplify(check_atol=, check_rtol=)`` uses). That is not a statement about the
   fp32 *executions*: for a Conv+BatchNorm fold ``onnxsim.fp_error.tolerance_for`` certifies
   about 3.9e-5, above the default 1e-5. With ``atol="certified"`` the real-arithmetic proof
   runs as before (default thresholds) and each proved output is then given the certified
   tolerance ``X = t + roundoff(orig) + roundoff(simplified)``, where ``t`` is the smaller of
   the zonotope bound on ``|orig - simplified|`` and the bound the proof itself established
   (``0`` for a structural proof, ``atol + rtol * max|simplified|`` for an SMT/shrink proof,
   the machine-checked bound of step 2 where there is one;
   a *congruence* proof is not used, see below), and the roundoff terms come from
   ``onnxsim.fp_error.roundoff_bound``. The verdict is ``proved-fp32``, which counts as
   proved; the real-arithmetic verdicts stay available as ``CertifyReport.real_outputs``.
   An output whose certified tolerance is infinite (unbounded input, an op ``fp_error`` has no
   rule for, a model too large for the zonotope code, the time budget) is reported
   ``skipped`` with the reason, never proved. Every assumption of ``fp_error`` applies (notably
   the library-function error model and execution-as-written), and ``fp_error`` is loose on
   deep networks: read ``X`` as a safe upper bound, not an estimate.

   A congruence proof is not used for ``t``: what it says about the outputs is relative to
   ``rtol * |simplified|``, for which there is no bound here.

What a proof means, so it is not over-read:

* It is a statement about *real* arithmetic over the float32/float64 constants
  as stored. It says the rewritten window cannot differ by more than the
  tolerance for any input in the declared range. It does not model fp32
  rounding of the *evaluation* (ONNX Runtime, reordered kernels). The tolerance
  is what absorbs the rounding of re-computed constants (a folded BatchNorm
  scale, for instance).
* Constants derived through ``sqrt`` (BatchNorm's ``scale / sqrt(var + eps)``)
  are computed in float64 and then taken exactly.
* The op semantics below are *our* encoding of ONNX and are part of the trusted
  base; they are checked against onnxruntime in ``tests/test_certify.py``.
* A window the encoder cannot handle (unsupported op, unknown or symbolic
  shape, too many multiply-adds) is reported ``skipped`` with the reason --
  never silently treated as proved.
* Leaves other than graph inputs (shared intermediate tensors) are left
  unconstrained, which is sound but can only make a proof harder.

z3-solver is an optional dependency (the ``verify`` extra).
"""

import dataclasses
import hashlib
import importlib.util
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import onnx
from onnx import numpy_helper

from onnxsim import proved_arith

# Statuses a window can end in. Everything but "proved-*" means certification
# of that output did not succeed.
NEEDS_RANGES_HINT = "no input_ranges given"
PROVED_STRUCTURAL = "proved-structural"
PROVED_CONGRUENCE = "proved-congruence"
PROVED_BOUND = "proved-bound"
PROVED_SMT = "proved-smt"
PROVED_REDUCED = "proved-reduced"
PROVED_AFFINE = "proved-affine"
PROVED_FP32 = "proved-fp32"
REFUTED = "refuted"
SKIPPED = "skipped"
# Not proved within the tolerance, but only constants differ, and only by a few roundings.
ROUNDED = "rounded"

# ``certify(atol=CERTIFIED)`` asks for a certified fp32 tolerance (step 6 of the module notes).
CERTIFIED = "certified"
_REAL_ATOL = 1e-5  # the real-arithmetic proof threshold used in certified mode

_NONDETERMINISTIC = {
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
    "Multinomial",
    "Bernoulli",
    "Dropout",
}


@dataclasses.dataclass
class Window:
    """One proof obligation: the original tensor ``orig`` against ``simplified``."""

    orig: str
    simplified: str
    status: str
    detail: str = ""
    counterexample: Optional[Dict[str, np.ndarray]] = None
    # Proved equal, and not only within the tolerance.
    exact: bool = dataclasses.field(default=False, repr=False, compare=False)
    # Sub-obligations a congruence proof rests on (not part of repr/eq).
    children: List["Window"] = dataclasses.field(
        default_factory=list, repr=False, compare=False
    )


@dataclasses.dataclass
class CertifiedTolerance:
    """Certified tolerance for comparing the *executions* of the two models (step 6)."""

    precision: str
    atol: Dict[str, float]  # per output: |run(orig) - run(simplified)| <= atol
    real_bound: Dict[str, float]  # real-arithmetic part ``t`` (see the module notes)
    roundoff_orig: Dict[str, float]
    roundoff_simplified: Dict[str, float]
    notes: List[str]

    @property
    def worst(self) -> float:
        return max(self.atol.values()) if self.atol else float("inf")


@dataclasses.dataclass
class CertifyReport:
    outputs: Dict[str, str]  # graph output name -> status
    windows: List[Window]
    # Only set by ``certify(atol="certified")``: the real-arithmetic verdicts (``outputs`` then
    # holds ``proved-fp32`` where a certified fp32 tolerance exists) and that tolerance.
    real_outputs: Optional[Dict[str, str]] = None
    tolerance: Optional[CertifiedTolerance] = None
    # Outputs that are not proved, but computed by the same operators with constants that are
    # off by at most this ratio in each layer (step 5, "Rounding alone"). A refuted output can be
    # here too: rounding alone can exceed the tolerance.
    rounding: Dict[str, float] = dataclasses.field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(s.startswith("proved") for s in self.outputs.values())

    def within(self, atol: float) -> bool:
        """Certified mode only: every output proved and its certified fp32 tolerance <= ``atol``."""
        return (
            self.ok
            and self.tolerance is not None
            and all(v <= atol for v in self.tolerance.atol.values())
        )

    def __str__(self) -> str:
        lines = [f"certify: {'OK' if self.ok else 'NOT PROVED'}"]
        lines += [f"  output {k}: {v}" for k, v in self.outputs.items()]
        for w in self.windows:
            if w.status != PROVED_STRUCTURAL:
                lines.append(
                    f"  window {w.orig} ~ {w.simplified}: {w.status} {w.detail}".rstrip()
                )
        if self.tolerance is not None:
            t = self.tolerance
            lines.append(
                f"  certified {t.precision} tolerance (worst over outputs): {t.worst:.3g}"
            )
        return "\n".join(lines)


_OUT_OF_TIME = "certify time budget exhausted"


class _Skip(Exception):
    pass


class _TooLarge(_Skip):
    """The window exceeds ``max_work`` -- the one skip a spatial shrink can cure."""


class _NoShrink(Exception):
    """The window cannot be soundly re-encoded at a smaller spatial size (reason in args[0])."""


def _z3():
    try:
        import z3
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "onnxsim.certify needs z3-solver (pip install z3-solver, the 'verify' extra)"
        ) from e
    return z3


# --------------------------------------------------------------------------
# Structural hashing of both models into one shared id space
# --------------------------------------------------------------------------


@dataclasses.dataclass
class _Def:
    kind: str  # "input" | "const" | "op"
    name: str = ""  # input name / op_type
    domain: str = ""
    attrs: Tuple = ()
    inputs: Tuple[int, ...] = ()
    out_index: int = 0
    value: Optional[np.ndarray] = None  # const
    node: Optional[onnx.NodeProto] = None


class _Space:
    def __init__(self):
        self.op_number: Dict[tuple, int] = {}
        self.key_to_id: Dict[Tuple[int, Tuple[int, ...]], int] = {}
        self.graphs: List[List[str]] = []
        self.defs: List[_Def] = []
        self.shape: Dict[int, Optional[Tuple[int, ...]]] = {}
        self.dims: Dict[int, _Dims] = {}
        self.dtype: Dict[int, Optional[int]] = {}

    def intern(self, op: int, args: Tuple[int, ...], make) -> int:
        key = (op, args)
        if key not in self.key_to_id:
            self.key_to_id[key] = len(self.defs)
            self.defs.append(make())
        return self.key_to_id[key]


def _attr_key(node: onnx.NodeProto) -> Tuple:
    return tuple(
        sorted(
            (a.name, a.SerializeToString(deterministic=True)) for a in node.attribute
        )
    )


def _captured(graph: onnx.GraphProto, seen: frozenset = frozenset()) -> set:
    """Names that a subgraph reads from the graphs around it."""
    known = set(seen)
    known.update(x.name for x in graph.input)
    known.update(t.name for t in graph.initializer)
    known.update(t.values.name for t in graph.sparse_initializer)
    out: set = set()
    for node in graph.node:
        out.update(x for x in node.input if x and x not in known)
        for g in _subgraphs(node):
            out |= _captured(g, frozenset(known))
        known.update(node.output)
    out.update(o.name for o in graph.output if o.name not in known)
    return out


def _subgraphs(node: onnx.NodeProto) -> List[onnx.GraphProto]:
    out = []
    for a in node.attribute:
        if a.type == onnx.AttributeProto.GRAPH:
            out.append(a.g)
        out.extend(a.graphs)
    return out


#: The sizes of a tensor, None for one that is not known; None when their number is not.
_Dims = Optional[Tuple[Optional[int], ...]]


def _known(dims: _Dims) -> Optional[Tuple[int, ...]]:
    known = tuple(d for d in dims or () if d is not None)
    return known if dims is not None and len(known) == len(dims) else None


def _shapes(model: onnx.ModelProto) -> Dict[str, Tuple[Optional[Tuple[int, ...]], int]]:
    return {name: (_known(dims), elem) for name, (dims, elem) in _dims(model).items()}


def _dims(model: onnx.ModelProto) -> Dict[str, Tuple[_Dims, int]]:
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    out: Dict[str, Tuple[_Dims, int]] = {}
    g = inferred.graph
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        tt = vi.type.tensor_type
        if not vi.type.HasField("tensor_type") or not tt.HasField("shape"):
            out[vi.name] = (None, tt.elem_type)
            continue
        dims = [d.dim_value if d.HasField("dim_value") else None for d in tt.shape.dim]
        out[vi.name] = (tuple(dims), tt.elem_type)
    for t in g.initializer:
        out[t.name] = (tuple(t.dims), t.data_type)
    return out


def _moved_constant(
    node: onnx.NodeProto, inputs: Tuple[int, ...], space: _Space
) -> Optional[np.ndarray]:
    """The value of a node that only moves the elements of a constant, which needs no
    arithmetic and so is exact; None for any other node."""
    if node.domain not in ("", "ai.onnx") or not inputs or min(inputs) < 0:
        return None
    values = [space.defs[i].value for i in inputs]
    if any(v is None for v in values):
        return None
    data = values[0]
    assert data is not None
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if node.op_type == "Transpose":
        return np.transpose(data, attrs.get("perm"))
    if node.op_type == "Reshape" and len(values) == 2 and not attrs.get("allowzero"):
        assert values[1] is not None
        shape = [int(d) for d in values[1]]
        try:
            return data.reshape(
                [data.shape[k] if d == 0 else d for k, d in enumerate(shape)]
            )
        except (IndexError, ValueError):  # an invalid model: not for this to report
            return None
    return None


def _inlined(model: onnx.ModelProto) -> onnx.ModelProto:
    """``model`` with its local functions expanded, as far as onnx can."""
    if not model.functions:
        return model
    try:
        from onnx import inliner

        return inliner.inline_local_functions(model)
    except Exception:  # onnx before 1.15, or an invalid function: see _Numbering
        return model


def _sorted(model: onnx.ModelProto) -> onnx.ModelProto:
    """``model`` with its nodes in topological order, which not every model has."""
    reads = []
    for node in model.graph.node:
        inner = [_captured(g) for g in _subgraphs(node)]
        reads.append({x for x in node.input if x}.union(*inner))
    pending = {x for node in model.graph.node for x in node.output if x}
    order: List[int] = []
    left = list(range(len(reads)))
    while left:
        later = []
        for i in left:
            if reads[i].isdisjoint(pending):
                order.append(i)
                pending.difference_update(model.graph.node[i].output)
            else:
                later.append(i)
        if len(later) == len(left):  # a cycle
            return model
        left = later
    if order == list(range(len(reads))):
        return model
    result = onnx.ModelProto()
    result.CopyFrom(model)
    del result.graph.node[:]
    result.graph.node.extend(model.graph.node[i] for i in order)
    return result


def _nodes_inside(node: onnx.NodeProto) -> List[onnx.NodeProto]:
    """``node`` and every node of its If/Loop/Scan bodies."""
    out = [node]
    for g in _subgraphs(node):
        for inner in g.node:
            out.extend(_nodes_inside(inner))
    return out


class _Numbering:
    """The values of one model, numbered in the order they are computed.

    An operator number stands for everything the result of a node depends on besides its inputs:
    the operator, the version of its definition, the attributes, which inputs are present, which
    output it is, and for a random node which draw of the model it is.
    """

    def __init__(self, space: _Space, model: onnx.ModelProto):
        self.space = space
        self.steps: List[str] = []  # see proved_arith.same_computation
        self.position: Dict[str, int] = {}
        self.tid: Dict[str, int] = {}
        self.opsets = {
            "" if o.domain == "ai.onnx" else o.domain: o.version
            for o in model.opset_import
        }
        self.functions = {(f.domain, f.name) for f in model.functions}
        self.draws: Dict[tuple, int] = {}

    def add(self, name: str, op: tuple, args: List[str], make) -> int:
        number = self.space.op_number.setdefault(op, len(self.space.op_number))
        i = self.space.intern(number, tuple(self.tid[a] for a in args), make)
        self._define(name, i, [str(number), *(str(self.position[a]) for a in args)])
        return i

    def constant(self, name: str, arr: np.ndarray) -> int:
        # onnxsim stores a moved weight as a new one, so a constant is its value, wherever it is from.
        arr = np.ascontiguousarray(arr)
        op = (
            "const",
            arr.dtype.str,
            arr.shape,
            hashlib.sha256(arr.tobytes()).hexdigest(),
        )
        return self.add(name, op, [], lambda: _Def("const", value=arr))

    def copy(self, name: str, source: str) -> int:
        self._define(name, self.tid[source], ["=", str(self.position[source])])
        return self.tid[source]

    def _define(self, name: str, i: int, step: List[str]) -> None:
        self.steps.append(" ".join([str(i), *step]))
        self.position[name] = len(self.steps) - 1
        self.tid[name] = i

    def _definition(self, node: onnx.NodeProto) -> tuple:
        """What the name of an operator means here."""
        domain = "" if node.domain == "ai.onnx" else node.domain
        if (node.domain, node.op_type) in self.functions:
            # A function that could not be expanded is not compared with anything.
            return (domain, node.op_type, "function", id(self))
        version = self.opsets.get(domain, 1)
        try:
            version = onnx.defs.get_schema(node.op_type, version, domain).since_version
        except Exception:  # not an operator onnx knows: any version may differ
            pass
        return (domain, node.op_type, version)

    def _is_random(self, node: onnx.NodeProto) -> bool:
        if node.op_type != "Dropout":
            return node.op_type in _NONDETERMINISTIC
        # Without a training_mode input it passes its input through.
        return self.opsets.get("", 1) < 7 or (
            len(node.input) > 2 and node.input[2] != ""
        )

    def operator(self, node: onnx.NodeProto) -> Tuple[tuple, List[str]]:
        """The operator number's content, and the inputs including what a body reads."""
        inside = _nodes_inside(node)
        # The attributes only hold the names of what an If/Loop/Scan body reads from this graph.
        captured = sorted(set().union(*(_captured(b) for b in _subgraphs(node))))
        known = [name for name in captured if name in self.tid]
        op: tuple = (
            tuple(self._definition(n) for n in inside),
            _attr_key(node),
            tuple(bool(x) for x in node.input),
            tuple((name, name in self.tid) for name in captured),
        )
        if any(self._is_random(n) for n in inside):
            # The k-th such draw of one model stands for the k-th of the other, and no two draws
            # of one model are the same.
            self.draws[op] = self.draws.get(op, 0) + 1
            op += (self.draws[op],)
        return op, [x for x in node.input if x] + known


def _input_type(vi: onnx.ValueInfoProto) -> Any:
    if vi.type.HasField("tensor_type"):
        return vi.type.tensor_type.elem_type
    return vi.type.SerializeToString(deterministic=True)


def _input_types(graph: onnx.GraphProto) -> Dict[str, Any]:
    inits = {t.name for t in graph.initializer}
    return {i.name: _input_type(i) for i in graph.input if i.name not in inits}


def _index(
    space: _Space, model: onnx.ModelProto, with_shapes: bool = True
) -> Dict[str, int]:
    """Map each tensor name of ``model`` to its id in ``space``. ``space.graphs`` keeps what
    :func:`_check_numbering` needs."""
    g = model.graph
    shapes = _shapes(model) if with_shapes else {}
    inits = {t.name for t in g.initializer}
    numbering = _Numbering(space, model)
    tid = numbering.tid

    def note(name, i):
        s = shapes.get(name)
        if s is not None:
            space.shape.setdefault(i, s[0])
            space.dtype.setdefault(i, s[1])

    for t in g.initializer:
        note(t.name, numbering.constant(t.name, numpy_helper.to_array(t)))
    for vi in g.input:
        if vi.name in inits:
            continue
        make = lambda vi=vi: _Def("input", name=vi.name)  # noqa: E731
        op = ("input", vi.name, _input_type(vi))
        note(vi.name, numbering.add(vi.name, op, [], make))
    for node in g.node:
        standard = node.domain in ("", "ai.onnx")
        if standard and node.op_type == "Constant":
            v = next((a for a in node.attribute if a.name == "value"), None)
            if v is not None:
                out = node.output[0]
                note(out, numbering.constant(out, numpy_helper.to_array(v.t)))
                continue
        if standard and node.op_type == "Identity":
            note(node.output[0], numbering.copy(node.output[0], node.input[0]))
            continue
        ins = tuple(tid[x] if x else -1 for x in node.input)
        moved = _moved_constant(node, ins, space)
        if moved is not None:
            note(node.output[0], numbering.constant(node.output[0], moved))
            continue
        op, args = numbering.operator(node)
        attrs = (op, tuple(tid[x] for x in args[sum(1 for x in node.input if x) :]))
        for o_idx, out in enumerate(node.output):
            if not out:
                continue
            i = numbering.add(
                out,
                ("op", op, o_idx),
                args,
                lambda node=node, ins=ins, o=o_idx, attrs=attrs: _Def(
                    "op", node.op_type, node.domain, attrs, ins, o, node=node
                ),
            )
            note(out, i)
    space.graphs.append(numbering.steps)
    return tid


def _check_numbering(space: _Space) -> None:
    """Has machine-checked code confirm that tensors of one id are computed the same way."""
    first, second = space.graphs
    classes = [" ".join(map(str, (op, *args))) for op, args in space.key_to_id]
    if not proved_arith.same_computation(classes, first, second):
        raise RuntimeError("certify numbered the tensors of the two models wrongly")


# --------------------------------------------------------------------------
# SMT encoding of ONNX ops over exact rationals
# --------------------------------------------------------------------------


class _Encoder:
    def __init__(
        self,
        space: _Space,
        input_ranges,
        max_work: int,
        deadline: Optional[float] = None,
    ):
        self.z3 = _z3()
        self.deadline = deadline
        self.space = space
        self.input_ranges = input_ranges or {}
        self.max_work = max_work
        self.work = 0
        self.memo: Dict[int, np.ndarray] = {}
        self.leaves: Dict[int, np.ndarray] = {}  # id -> array of z3 variables
        self.constraints: list = []
        self.cut: set = set()
        self.zero = self.z3.RealVal(0)
        self.has_bounds = False
        # id -> reduced leaf shape, set when a spatial shrink is in effect
        self.shape_override: Dict[int, Tuple[int, ...]] = {}
        self._real_cache: Dict[float, Any] = {}

    # -- helpers
    def real(self, v):
        from fractions import Fraction

        key = float(v)
        hit = self._real_cache.get(key)
        if hit is None:
            f = Fraction(key)
            hit = self._real_cache[key] = self.z3.RealVal(
                f"{f.numerator}/{f.denominator}"
            )
        return hit

    def lift(self, arr: np.ndarray) -> np.ndarray:
        if arr.dtype.kind not in "fiu":
            raise _Skip(f"constant of dtype {arr.dtype} is not numeric")
        out = np.empty(arr.shape, dtype=object)
        flat = out.reshape(-1)
        for k, v in enumerate(arr.reshape(-1)):
            if k % 4096 == 0:
                self.check_time()
            flat[k] = self.real(v)
        return out

    def check_time(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise _Skip(_OUT_OF_TIME)

    def spend(self, n: int):
        self.work += int(n)
        if self.work > self.max_work:
            raise _TooLarge(f"window too large (> {self.max_work} multiply-adds)")

    def concrete(self, i: int) -> np.ndarray:
        d = self.space.defs[i]
        if d.kind != "const":
            raise _Skip(
                f"{d.name or 'tensor'} operand must be a constant for this encoding"
            )
        return d.value

    def leaf(self, i: int) -> np.ndarray:
        if i in self.leaves:
            return self.leaves[i]
        shape = self.shape_override.get(i, self.space.shape.get(i))
        if shape is None:
            raise _Skip("unknown or symbolic shape at a cut point")
        if self.space.dtype.get(i) not in (
            onnx.TensorProto.FLOAT,
            onnx.TensorProto.DOUBLE,
        ):
            raise _Skip("non-float tensor at a cut point")
        n = int(np.prod(shape, dtype=np.int64))
        self.spend(n)
        z3 = self.z3
        vs = np.empty(n, dtype=object)
        d = self.space.defs[i]
        rng = self.input_ranges.get(d.name) if d.kind == "input" else None
        for k in range(n):
            vs[k] = z3.Real(f"v{i}_{k}")
        arr = vs.reshape(shape)
        if rng is not None:
            self.has_bounds = True
            lo, hi = (
                np.broadcast_to(np.asarray(b, dtype=np.float64), shape) for b in rng
            )
            for v, a, b in zip(arr.reshape(-1), lo.reshape(-1), hi.reshape(-1)):
                self.constraints += [v >= self.real(a), v <= self.real(b)]
        self.leaves[i] = arr
        return arr

    # -- evaluation
    def value(self, i: int) -> np.ndarray:
        if i in self.memo:
            return self.memo[i]
        self.check_time()
        d = self.space.defs[i]
        if d.kind == "const":
            r = self.lift(d.value)
        elif i in self.cut or d.kind == "input":
            r = self.leaf(i)
        else:
            r = self.op(d)
        self.memo[i] = r
        return r

    def op(self, d: _Def) -> np.ndarray:
        if d.domain not in ("", "ai.onnx"):
            raise _Skip(f"unsupported domain {d.domain!r}")
        fn = getattr(self, "op_" + d.name, None)
        if fn is None:
            raise _Skip(f"unsupported op {d.name}")
        if d.out_index != 0:
            raise _Skip(f"{d.name} output #{d.out_index}")
        return fn(d)

    def ins(self, d: _Def) -> List[np.ndarray]:
        return [self.value(i) for i in d.inputs if i >= 0]

    def attr(self, d: _Def, name, default=None):
        if d.node is None:
            return default
        for a in d.node.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return default

    def _bcast_work(self, *arrs):
        self.spend(max(a.size for a in arrs))

    def op_Add(self, d):
        a, b = self.ins(d)
        self._bcast_work(a, b)
        return a + b

    def op_Sub(self, d):
        a, b = self.ins(d)
        self._bcast_work(a, b)
        return a - b

    def op_Mul(self, d):
        a, b = self.ins(d)
        self._bcast_work(a, b)
        return a * b

    def op_Neg(self, d):
        (a,) = self.ins(d)
        return -a

    def op_Identity(self, d):
        (a,) = self.ins(d)
        return a

    def op_Relu(self, d):
        (a,) = self.ins(d)
        self.spend(a.size)
        z3, zero = self.z3, self.zero
        out = np.empty(a.shape, dtype=object)
        for k, e in enumerate(a.reshape(-1)):
            out.reshape(-1)[k] = z3.If(e > 0, e, zero)
        return out

    def op_Clip(self, d):
        a = self.value(d.inputs[0])
        lo = (
            self.concrete(d.inputs[1])
            if len(d.inputs) > 1 and d.inputs[1] >= 0
            else None
        )
        hi = (
            self.concrete(d.inputs[2])
            if len(d.inputs) > 2 and d.inputs[2] >= 0
            else None
        )
        if (lo is not None and lo.size != 1) or (hi is not None and hi.size != 1):
            raise _Skip("Clip with non-scalar bounds")
        self.spend(a.size)
        z3 = self.z3
        out = np.empty(a.shape, dtype=object)
        for k, e in enumerate(a.reshape(-1)):
            if lo is not None:
                e = z3.If(
                    e < self.real(lo.reshape(-1)[0]), self.real(lo.reshape(-1)[0]), e
                )
            if hi is not None:
                e = z3.If(
                    e > self.real(hi.reshape(-1)[0]), self.real(hi.reshape(-1)[0]), e
                )
            out.reshape(-1)[k] = e
        return out

    def op_Transpose(self, d):
        (a,) = self.ins(d)
        perm = self.attr(d, "perm")
        return np.transpose(a, perm) if perm else np.transpose(a)

    def op_Flatten(self, d):
        (a,) = self.ins(d)
        axis = self.attr(d, "axis", 1)
        axis = axis + a.ndim if axis < 0 else axis
        return a.reshape(int(np.prod(a.shape[:axis], dtype=np.int64)), -1)

    def op_Reshape(self, d):
        a = self.value(d.inputs[0])
        shape = [int(s) for s in self.concrete(d.inputs[1])]
        if self.attr(d, "allowzero", 0):
            raise _Skip("Reshape allowzero=1")
        shape = [a.shape[k] if s == 0 else s for k, s in enumerate(shape)]
        return a.reshape(shape)

    def _matmul(self, a, b):
        self.spend(a.size * (b.shape[-1] if b.ndim > 1 else 1))
        if a.ndim == 0 or b.ndim == 0:
            raise _Skip("MatMul with scalar")
        return np.matmul(a, b)

    def op_MatMul(self, d):
        a, b = self.ins(d)
        return self._matmul(a, b)

    def op_Gemm(self, d):
        ins = self.ins(d)
        a, b = ins[0], ins[1]
        if self.attr(d, "transA", 0):
            a = a.T
        if self.attr(d, "transB", 0):
            b = b.T
        y = self._matmul(a, b)
        alpha, beta = self.attr(d, "alpha", 1.0), self.attr(d, "beta", 1.0)
        if alpha != 1.0:
            y = y * self.real(alpha)
        if len(ins) > 2:
            c = ins[2] if beta == 1.0 else ins[2] * self.real(beta)
            y = y + c
        return y

    def op_BatchNormalization(self, d):
        if self.attr(d, "training_mode", 0):
            raise _Skip("BatchNormalization training_mode=1")
        if d.node is not None and len(d.node.output) > 1 and any(d.node.output[1:]):
            raise _Skip("BatchNormalization training outputs")
        x = self.value(d.inputs[0])
        scale, bias, mean, var = (
            self.concrete(i).astype(np.float64) for i in d.inputs[1:5]
        )
        eps = float(self.attr(d, "epsilon", 1e-5))
        s = scale / np.sqrt(var + eps)
        shape = [1, -1] + [1] * (x.ndim - 2)
        s_l, b_l, m_l = (self.lift(v.reshape(shape)) for v in (s, bias, mean))
        self.spend(x.size)
        return (x - m_l) * s_l + b_l

    def op_Conv(self, d):
        ins = self.ins(d)
        x, w = ins[0], ins[1]
        bias = ins[2] if len(ins) > 2 else None
        if self.attr(d, "auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            raise _Skip("Conv auto_pad")
        nd = x.ndim - 2
        strides = list(self.attr(d, "strides", [1] * nd))
        dil = list(self.attr(d, "dilations", [1] * nd))
        pads = list(self.attr(d, "pads", [0] * (2 * nd)))
        group = int(self.attr(d, "group", 1))
        if nd != 2:
            raise _Skip(f"Conv with {nd} spatial dims")
        n, c, h, wd = x.shape
        m, cg, kh, kw = w.shape
        xp = np.full(
            (n, c, h + pads[0] + pads[2], wd + pads[1] + pads[3]),
            self.zero,
            dtype=object,
        )
        xp[:, :, pads[0] : pads[0] + h, pads[1] : pads[1] + wd] = x
        oh = (xp.shape[2] - dil[0] * (kh - 1) - 1) // strides[0] + 1
        ow = (xp.shape[3] - dil[1] * (kw - 1) - 1) // strides[1] + 1
        self.spend(n * m * oh * ow * cg * kh * kw)
        z3 = self.z3
        out = np.empty((n, m, oh, ow), dtype=object)
        mg = m // group
        for b_ in range(n):
            for mo in range(m):
                g = mo // mg
                for i in range(oh):
                    for j in range(ow):
                        terms = []
                        for cc in range(cg):
                            for ki in range(kh):
                                for kj in range(kw):
                                    terms.append(
                                        w[mo, cc, ki, kj]
                                        * xp[
                                            b_,
                                            g * cg + cc,
                                            i * strides[0] + ki * dil[0],
                                            j * strides[1] + kj * dil[1],
                                        ]
                                    )
                        acc = z3.Sum(terms)
                        out[b_, mo, i, j] = acc + bias[mo] if bias is not None else acc
        return out


# --------------------------------------------------------------------------
# One layer with constants folded into it
# --------------------------------------------------------------------------

_LAYER_MAX_WEIGHTS = 4_000_000
_LAYER_CHUNK = 200_000
# Constants that differ by more than this many roundings are not called rounded.
_ROUNDINGS = 16
_FLOAT32_ROUNDING = 2.0**-24
_SECONDS_PER_WEIGHT = 8e-6  # to confirm them, a little more than measured
# How many weights the rules that bound the difference of the models may read in all.
_FACTS_MAX_WEIGHTS = 30_000_000
_REAL = (
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.DOUBLE,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.BFLOAT16,
)
_ZERO = proved_arith.Fact("0 0 0 0 0 0")  # a zero in both models
# Each element of the output is an element of the first input, the other inputs saying which.
_CHOOSE = {
    "DepthToSpace",
    "Expand",
    "Flatten",
    "Gather",
    "GatherElements",
    "GatherND",
    "Identity",
    "Reshape",
    "Slice",
    "SpaceToDepth",
    "Split",
    "Squeeze",
    "Tile",
    "Transpose",
    "Unsqueeze",
}  # weights in one call


# Functions that never make a difference greater, and the range of their outputs. This is
# known, not machine-checked.
_GENTLE = {
    "Sigmoid": (0.0, 1.0),
    "Softmax": (0.0, 1.0),
    "Tanh": (-1.0, 1.0),
    "Softsign": (-1.0, 1.0),
    "Sin": (-1.0, 1.0),
    "Cos": (-1.0, 1.0),
}


@dataclasses.dataclass
class _Layer:
    """``sum_k w[c, k] * x_k + bias[c]`` for each element of output channel ``c``, and then
    ``y * s[c] + t[c]`` for each of ``after``. Layers of one ``key`` read the same ``x_k`` when
    their ``data`` is the same."""

    key: tuple
    data: int  # the id of the tensor the x_k are elements of
    padded: bool  # an x_k can also be the 0 of a padding
    weights: np.ndarray
    bias: np.ndarray
    after: List[Tuple[np.ndarray, np.ndarray]]

    def rows(self, part: slice) -> proved_arith.Layer:
        return (
            self.weights[part],
            self.bias[part],
            [(s[part], t[part]) for s, t in self.after],
        )


def _same_operator(da: "_Def", db: "_Def") -> bool:
    return (da.domain, da.name, da.attrs, da.out_index, len(da.inputs)) == (
        db.domain,
        db.name,
        db.attrs,
        db.out_index,
        len(db.inputs),
    )


def _elementwise(space: _Space, i: int, after: List[tuple]) -> Optional[_Layer]:
    """``y * s + t`` for each of ``after``, the last first, on every element of tensor ``i``."""
    shape = space.dims.get(i)
    if not after or shape is None or i < 0:
        return None
    if space.defs[i].value is not None:
        return None
    pairs = []
    for s, t, along_1 in reversed(after):
        if along_1:
            if len(shape) < 2:
                return None
            s, t = (np.reshape(c, (-1,) + (1,) * (len(shape) - 2)) for c in (s, t))
        pairs.append((np.asarray(s), np.asarray(t)))
    try:
        wide = np.broadcast_shapes(*(c.shape for pair in pairs for c in pair))
    except ValueError:
        return None
    # The constants must not add elements: element k of the output is made of element k.
    if len(wide) > len(shape) or any(
        n != 1 and n != m for n, m in zip(wide[::-1], shape[::-1])
    ):
        return None
    size = int(np.prod(wide, dtype=np.int64))
    if size == 0 or size > _LAYER_MAX_WEIGHTS:
        return None
    while wide and wide[0] == 1:
        wide = wide[1:]
    rows = [
        tuple(
            np.broadcast_to(
                c,
                (1,) * (c.ndim - len(wide)) + wide
                if c.ndim <= len(wide)
                else c.shape[: c.ndim - len(wide)] + wide,
            ).reshape(-1)
            for c in pair
        )
        for pair in pairs
    ]
    return _Layer(
        ("elementwise", wide), i, False, np.ones((size, 1)), np.zeros(size), rows
    )


#: What a step makes of the facts about the inputs it lists.
_Step = Tuple[
    List[int], Callable[[List[proved_arith.Fact]], Optional[proved_arith.Fact]]
]


def _keeps_close(d: "_Def") -> set:
    """The inputs of an operator that may be equal within the tolerance only, for its output to
    be so too: each element of the output is one of theirs, or the greatest or least of some
    (``Close.lean`` in nfcxx). For any other operator the inputs must be equal."""
    if d.domain not in ("", "ai.onnx"):
        return set()
    if d.name in _CHOOSE:
        return {0}
    if d.out_index != 0:  # the indices of a MaxPool
        return set()
    if d.name in (
        "Relu",
        "Clip",
        "Neg",
        "MaxPool",
        "GlobalMaxPool",
        "ReduceMax",
        "ReduceMin",
    ):
        return {0}
    if d.name in ("Concat", "Max", "Min"):
        return set(range(len(d.inputs)))
    if d.name == "Where":
        return {1, 2}
    return set()


def _steps(space: _Space, d: "_Def") -> Optional[_Step]:
    """An operator whose inputs may differ between the models; those not listed may not."""
    attrs, ins = _node_attrs(d), d.inputs
    shape = space.dims.get(ins[0]) if ins and ins[0] >= 0 else None

    def number(k: int) -> Optional[float]:
        value = space.defs[ins[k]].value if k < len(ins) and ins[k] >= 0 else None
        if value is None or value.size != 1 or value.dtype.kind != "f":
            return None
        return float(value.reshape(-1)[0])

    def limits(lo: float, hi: float) -> Optional[_Step]:
        if np.isnan(lo) or np.isnan(hi):
            return None

        def run(facts):
            fact = facts[0]
            if np.isfinite(lo):
                fact = proved_arith.reach("max", fact, limit=lo)
            if np.isfinite(hi) and fact is not None:
                fact = proved_arith.reach("min", fact, limit=hi)
            return fact

        return [0], run

    if d.name == "Relu":
        return limits(0.0, np.inf)
    if d.name == "Clip":
        if len(ins) == 1:
            return limits(attrs.get("min", -np.inf), attrs.get("max", np.inf))
        lo = number(1) if ins[1] >= 0 else -np.inf
        hi = number(2) if len(ins) > 2 and ins[2] >= 0 else np.inf
        return None if lo is None or hi is None else limits(lo, hi)
    if d.name == "Neg":
        return [0], lambda facts: proved_arith.reach("negate", facts[0])
    if d.name in _GENTLE:
        ends = _GENTLE[d.name]
        return [0], lambda facts: proved_arith.reach_gentle(facts[0], *ends)
    if d.name in ("Add", "Sum"):
        return list(range(len(ins))), lambda facts: proved_arith.reach("add", *facts)
    if d.name == "Sub":

        def subtract(facts):
            other = proved_arith.reach("negate", facts[1])
            return other and proved_arith.reach("add", facts[0], other)

        return [0, 1], subtract
    if d.name in _CHOOSE:
        return [0], lambda facts: facts[0]
    if d.name == "Concat":
        every = list(range(len(ins)))
        return every, lambda facts: proved_arith.reach("join", *facts)
    if d.name == "Where":
        return [1, 2], lambda facts: proved_arith.reach("join", *facts)

    # The greatest element or the mean of a window, which must not be empty.
    if shape is None or 0 in shape or d.out_index != 0:
        return None
    if d.name in ("GlobalMaxPool", "ReduceMax", "GlobalAveragePool", "ReduceMean"):
        return [0], lambda facts: facts[0]
    if d.name in ("MaxPool", "AveragePool"):
        pads = attrs.get("pads", ())
        if attrs.get("ceil_mode", 0) or attrs.get("auto_pad", b"NOTSET") != b"NOTSET":
            return None
        if any(n != 1 for n in attrs.get("dilations", ())):
            return None
        if any(p >= n for p, n in zip(pads, tuple(attrs["kernel_shape"]) * 2)):
            return None
        if d.name == "AveragePool" and any(pads):  # the padding may count as zeros
            return [0], lambda facts: proved_arith.reach("join", facts[0], _ZERO)
        return [0], lambda facts: facts[0]
    return None


def _layer(space: _Space, i: int, whole: bool = True) -> Optional[_Layer]:
    """Tensor ``i`` as a Conv, MatMul or Gemm of constant weights followed by operators with
    constants of one value for each channel. Or else operators with constants alone, as a layer
    of one weight per element of the constants; only the last operator, if not ``whole``."""

    def const(k: int) -> Optional[np.ndarray]:
        value = space.defs[k].value if k >= 0 else None
        if value is None or value.dtype.kind != "f" or not np.all(np.isfinite(value)):
            return None
        return value.astype(np.float64)

    one, zero = np.float64(1), np.float64(0)
    after: List[tuple] = []  # of (s, t, whether they are per axis 1), the last first
    while True:
        d = space.defs[i]
        if d.kind != "op" or d.domain not in ("", "ai.onnx"):
            return _elementwise(space, i, after)
        attrs = _node_attrs(d)
        if after and not whole:
            return _elementwise(space, i, after)
        if d.name in ("Conv", "MatMul", "Gemm"):
            if len(d.inputs) > 1 and const(d.inputs[1]) is not None:
                break
            return _elementwise(space, i, after)
        # Before opset 7 broadcasting went by attributes, and training was the default.
        version = d.attrs[0][0][0][2]
        if not isinstance(version, int) or version < 7:
            return None
        values = [const(k) for k in d.inputs]
        if d.name == "Neg":
            after.append((-one, zero, False))
            i = d.inputs[0]
        elif d.name in ("Add", "Sub", "Mul") and len(values) == 2:
            at = 0 if values[0] is None else 1
            c = values[1 - at]
            if c is None or values[at] is not None:
                return _elementwise(space, i, after)
            if d.name == "Mul":
                after.append((c, zero, False))
            elif d.name == "Add":
                after.append((one, c, False))
            else:
                after.append((one, -c, False) if at == 0 else (-one, c, False))
            i = d.inputs[at]
        elif d.name == "BatchNormalization" and len(values) == 5:
            scale, shift, mean, var = values[1:]
            outputs = d.node.output if d.node is not None else []
            if scale is None or shift is None or mean is None or var is None:
                return None
            if attrs.get("training_mode", 0) or any(outputs[1:]):
                return None
            # As in the encoding above: computed in float64, then taken exactly.
            total = var + float(attrs.get("epsilon", 1e-5))
            if np.any(total <= 0):
                return None
            after.append((scale / np.sqrt(total), shift, True))
            after.append((one, -mean, True))
            i = d.inputs[0]
        else:
            return _elementwise(space, i, after)

    ins = d.inputs
    data, w = ins[0], const(ins[1]) if len(ins) > 1 else None
    if w is None or w.size == 0 or w.size > _LAYER_MAX_WEIGHTS:
        return None
    if data < 0 or space.defs[data].value is not None:
        return None
    extra = const(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
    if len(ins) > 2 and ins[2] >= 0 and extra is None:
        return None
    if d.name == "Conv":
        nd = w.ndim - 2
        if nd < 1:
            return None
        rank, axis, channels = w.ndim, 1, w.shape[0]
        key: tuple = (
            "Conv",
            w.shape,
            tuple(attrs.get("strides", [1] * nd)),
            tuple(attrs.get("dilations", [1] * nd)),
            tuple(attrs.get("pads", [0] * (2 * nd))),
            attrs.get("group", 1),
            attrs.get("auto_pad", b"NOTSET"),
        )
        weights = w.reshape(channels, -1)
        if extra is not None and extra.shape != (channels,):
            return None
        bias = extra if extra is not None else np.zeros(channels)
    else:
        if w.ndim != 2:
            return None
        if d.name == "Gemm":
            if attrs.get("transA", 0):
                return None
            rank = 2
            if attrs.get("transB", 0):
                w = w.T
            if extra is not None:
                if attrs.get("beta", 1.0) != 1.0:
                    return None
                after.append((one, extra, False))
            after.append((np.float64(attrs.get("alpha", 1.0)), zero, False))
        else:
            shape = space.dims.get(data)
            if shape is None or len(shape) < 2:
                return None
            rank = len(shape)
        axis, channels = rank - 1, w.shape[1]
        key = ("MatMul", w.shape, rank)
        weights, bias = w.T, np.zeros(channels)

    def per_channel(c: np.ndarray, along_1: bool) -> Optional[np.ndarray]:
        if c.ndim == 0 or c.size == 1 and c.ndim <= rank:
            return np.full(channels, c.reshape(-1)[0])
        if along_1:
            return c if axis == 1 and c.shape == (channels,) else None
        if c.ndim > rank:
            return None
        shape = [1] * (rank - c.ndim) + list(c.shape)
        if any(n != 1 for k, n in enumerate(shape) if k != axis):
            return None
        return c.reshape(-1) if shape[axis] == channels else None

    pairs = []
    for s, t, along_1 in reversed(after):
        s, t = per_channel(np.asarray(s), along_1), per_channel(np.asarray(t), along_1)
        if s is None or t is None:
            return None
        pairs.append((s, t))
    padded = d.name == "Conv" and (
        any(attrs.get("pads", ()))
        or attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"VALID")
    )
    return _Layer(key, data, padded, weights, bias, pairs)


# --------------------------------------------------------------------------
# Proof driver
# --------------------------------------------------------------------------


def _cone(space: _Space, root: int) -> set:
    seen, stack = set(), [root]
    while stack:
        i = stack.pop()
        if i in seen or i < 0:
            continue
        seen.add(i)
        stack.extend(space.defs[i].inputs)
    return seen


# --------------------------------------------------------------------------
# Spatial shrink of windows that are too large to encode at full size
# --------------------------------------------------------------------------
#
# Why this is sound. For a window built only from spatially local ops (below),
# one output position depends on a bounded *patch* of input pixels. Take the
# patch of output position ``p`` along one spatial axis, in input pixels:
# ``[p*S - lead, p*S + tail)`` with ``S`` the product of strides, ``lead`` the
# padding offset and ``tail`` the far extent. Three kinds of position exist:
#
# * top-affected    (``p*S - lead < 0``): the patch touches top padding;
# * bottom-affected (``p*S + tail > N``): the patch touches bottom padding;
# * interior        (neither): no padded cell is involved at any layer, so every
#                   interior position is the *same* function of its own, free,
#                   patch variables (one output step = ``S`` pixels).
#
# A top-affected position's function depends only on its index ``p`` (the top is
# anchored at 0). A bottom-affected position's function depends only on how far
# it is from the bottom, i.e. on its offset from the output length ``O``. So if
# a smaller extent ``N' = N - k*S`` (the same residue mod ``S``, which keeps the
# bottom pattern a rigid translation) has *no* position that is both top- and
# bottom-affected, and at least one interior position, then the set of distinct
# position functions at ``N'`` equals the set at ``N``, and each full-size
# position has a twin with an identical symbolic expression. The tolerance test
# ``|a - b| <= atol + rtol*|b|`` is pointwise, so proving it for every position
# at ``N'`` proves it for every position at ``N``. Batch is shrunk to 1 (every
# allowed op is independent across the batch); channels are untouched.
#
# What it requires, and refuses otherwise (``_NoShrink``): every op is Conv (2-D),
# BatchNormalization, Add/Sub/Mul, Neg, Identity, Relu or Clip; every constant
# that meets a spatial tensor is uniform over batch and space (so Conv weights
# and BN parameters, which are per-channel, are fine, a positional bias is not);
# every leaf has the same rank-4 spatial size; input ranges are uniform over
# batch and space. The argument is axis-separable, so H and W shrink independently.

_LOCAL_UNARY = {"Identity", "Relu", "Clip", "Neg"}
_LOCAL_BINARY = {"Add", "Sub", "Mul"}


@dataclasses.dataclass(frozen=True)
class _Axis:
    """Patch geometry along one spatial axis, in input pixels (see above)."""

    stride: int
    lead: int
    tail: int


@dataclasses.dataclass
class _Reduction:
    shapes: Dict[int, Tuple[int, ...]]  # leaf id -> reduced shape
    full_hw: Tuple[int, int]
    reduced_hw: Tuple[int, int]
    axes: Tuple[_Axis, _Axis]  # merged geometry of the two roots
    leaves: List[int]

    def describe(self) -> str:
        f, r = self.full_hw, self.reduced_hw
        return f"{f[0]}x{f[1]} -> {r[0]}x{r[1]} spatial"


@dataclasses.dataclass
class _Result:
    """Outcome of one solver run over a window (``status``: unsat / sat / skipped)."""

    status: str
    detail: str = ""
    cex: Optional[Dict[str, np.ndarray]] = None
    cex_by_id: Dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    only_inputs: bool = True  # the witness mentions graph inputs only
    too_large: bool = False  # skipped because of ``max_work``
    bad_index: Optional[Tuple[int, ...]] = (
        None  # output element that violates the tolerance
    )
    reduction: Optional[_Reduction] = None  # set when solved at a reduced spatial size


def _uniform_const(shape: Tuple[int, ...]) -> bool:
    if len(shape) > 4:
        return False
    padded = (1,) * (4 - len(shape)) + tuple(shape)
    return padded[0] == 1 and padded[2] == 1 and padded[3] == 1


def _node_attrs(d: "_Def") -> Dict[str, Any]:
    if d.node is None:
        return {}
    return {x.name: onnx.helper.get_attribute_value(x) for x in d.node.attribute}


def _plan_reduction(
    space: "_Space", a: int, b: int, cut: set, input_ranges
) -> _Reduction:
    """Find the smallest spatial extent that is provably equivalent (see above)."""
    defs = space.defs
    leaves: List[int] = []
    memo: Dict[int, Tuple[_Axis, _Axis]] = {}

    def is_const(i: int) -> bool:
        return defs[i].kind == "const"

    def geo(i: int) -> Tuple[_Axis, _Axis]:
        if i in memo:
            return memo[i]
        d = defs[i]
        if d.kind == "const":
            raise _NoShrink("a constant is used as a spatial tensor")
        ins = [x for x in d.inputs if x >= 0]
        if d.kind == "input" or i in cut:
            if i not in leaves:
                leaves.append(i)
            g = (_Axis(1, 0, 1), _Axis(1, 0, 1))
        elif d.domain not in ("", "ai.onnx") or d.out_index != 0:
            raise _NoShrink(f"{d.name} is not a spatially local op")
        elif d.name == "Conv":
            if (
                len(ins) < 2
                or is_const(ins[0])
                or not all(is_const(x) for x in ins[1:])
            ):
                raise _NoShrink("Conv with non-constant weights")
            w = defs[ins[1]].value
            if w is None or w.ndim != 4:
                raise _NoShrink("only 2-D Conv can be shrunk")
            at = _node_attrs(d)
            if at.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
                raise _NoShrink("Conv auto_pad")
            strides = list(at.get("strides", [1, 1]))
            dil = list(at.get("dilations", [1, 1]))
            pads = list(at.get("pads", [0, 0, 0, 0]))
            if min(pads) < 0:
                raise _NoShrink("negative Conv padding")
            gx = geo(ins[0])
            g = (
                _Axis(
                    gx[0].stride * strides[0],
                    gx[0].lead + pads[0] * gx[0].stride,
                    gx[0].tail + ((w.shape[2] - 1) * dil[0] - pads[0]) * gx[0].stride,
                ),
                _Axis(
                    gx[1].stride * strides[1],
                    gx[1].lead + pads[1] * gx[1].stride,
                    gx[1].tail + ((w.shape[3] - 1) * dil[1] - pads[1]) * gx[1].stride,
                ),
            )
        elif d.name == "BatchNormalization" or d.name in _LOCAL_UNARY:
            if is_const(ins[0]) or not all(is_const(x) for x in ins[1:]):
                raise _NoShrink(f"{d.name} with a non-constant extra operand")
            g = geo(ins[0])
        elif d.name in _LOCAL_BINARY:
            if len(ins) != 2:
                raise _NoShrink(f"{d.name} arity")
            live = [x for x in ins if not is_const(x)]
            if not live:
                raise _NoShrink(f"{d.name} of two constants")
            for x in ins:
                cval = defs[x].value
                if cval is not None:
                    shp = tuple(cval.shape)
                    if not _uniform_const(shp):
                        raise _NoShrink(
                            f"{d.name} constant of shape {shp} varies over space or batch"
                        )
            gs = [geo(x) for x in live]
            for ax in range(2):
                if len({gg[ax].stride for gg in gs}) > 1:
                    raise _NoShrink(f"{d.name} joins branches with different strides")
            g = (
                _Axis(
                    gs[0][0].stride,
                    max(gg[0].lead for gg in gs),
                    max(gg[0].tail for gg in gs),
                ),
                _Axis(
                    gs[0][1].stride,
                    max(gg[1].lead for gg in gs),
                    max(gg[1].tail for gg in gs),
                ),
            )
        else:
            raise _NoShrink(f"{d.name} is not a spatially local op")
        memo[i] = g
        return g

    def slen(i: int, n: int, ax: int, m: Dict[int, int]) -> int:
        """Spatial length of tensor ``i`` along ``ax`` when the leaves have extent ``n``."""
        if i in m:
            return m[i]
        d = defs[i]
        if d.kind == "input" or i in cut:
            r = n
        elif d.name == "Conv":
            ins = [x for x in d.inputs if x >= 0]
            at = _node_attrs(d)
            w = defs[ins[1]].value
            if w is None:
                raise _NoShrink("Conv with non-constant weights")
            st = list(at.get("strides", [1, 1]))[ax]
            dl = list(at.get("dilations", [1, 1]))[ax]
            pads = list(at.get("pads", [0, 0, 0, 0]))
            span = slen(ins[0], n, ax, m) + pads[ax] + pads[2 + ax]
            r = (span - dl * (w.shape[2 + ax] - 1) - 1) // st + 1
        else:
            lives = [slen(x, n, ax, m) for x in d.inputs if x >= 0 and not is_const(x)]
            if not lives or len(set(lives)) != 1:
                raise _NoShrink("operands of an elementwise op differ in spatial size")
            r = lives[0]
        m[i] = r
        return r

    ga, gb = geo(a), geo(b)
    axes: List[_Axis] = []
    for ax in range(2):
        if ga[ax].stride != gb[ax].stride:
            raise _NoShrink("the two sides have different total strides")
        axes.append(
            _Axis(
                ga[ax].stride,
                max(ga[ax].lead, gb[ax].lead),
                max(ga[ax].tail, gb[ax].tail),
            )
        )
    shapes = {i: space.shape.get(i) for i in leaves}
    if not leaves or any(sh is None or len(sh) != 4 for sh in shapes.values()):
        raise _NoShrink("leaves must be rank-4 NCHW tensors with known shapes")
    hw = {tuple(sh[2:]) for sh in shapes.values() if sh is not None}
    if len(hw) != 1:
        raise _NoShrink("leaves have different spatial sizes")
    full_hw = next(iter(hw))
    for i in leaves:
        d = defs[i]
        rng = input_ranges.get(d.name) if d.kind == "input" and input_ranges else None
        if rng is not None and not all(_uniform_const(tuple(np.shape(x))) for x in rng):
            raise _NoShrink(f"input range for {d.name!r} varies over space or batch")

    def classify(ax: int, n: int) -> Optional[Tuple[int, int, int]]:
        """``(output length, #top, #bottom)`` at extent ``n``, or ``None`` if not shrink-safe."""
        g = axes[ax]
        la, lb = slen(a, n, ax, {}), slen(b, n, ax, {})
        if la != lb or la < 1:
            return None
        top = bottom = interior = 0
        for p in range(la):
            t, bt = p * g.stride - g.lead < 0, p * g.stride + g.tail > n
            if t and bt:
                return None  # a position the full-size image would not have
            top += t
            bottom += bt
            interior += not (t or bt)
        return (la, top, bottom) if interior >= 1 else None

    reduced: List[int] = []
    for ax in range(2):
        n_full = full_hw[ax]
        full = classify(ax, n_full)
        if full is None:
            raise _NoShrink("the full-size window has no interior position to preserve")
        known = space.shape.get(a)
        if known is not None and len(known) == 4 and known[2 + ax] != full[0]:
            raise _NoShrink("output size disagrees with the shape-propagation formula")
        best = n_full
        for k in range(1, max(0, (n_full - 1) // axes[ax].stride) + 1):
            n_try = n_full - k * axes[ax].stride
            if n_try < 1:
                break
            c = classify(ax, n_try)
            if c is not None and c[1] == full[1] and c[2] == full[2]:
                best = n_try
        if best == n_full:
            raise _NoShrink("no smaller extent preserves the border structure")
        reduced.append(best)
    out_shapes: Dict[int, Tuple[int, ...]] = {}
    for i in leaves:
        sh = shapes[i]
        assert sh is not None
        out_shapes[i] = (1, sh[1], reduced[0], reduced[1])
    return _Reduction(
        out_shapes,
        (full_hw[0], full_hw[1]),
        (reduced[0], reduced[1]),
        (axes[0], axes[1]),
        leaves,
    )


class _Prover:
    def __init__(
        self,
        space,
        names,
        input_ranges,
        atol,
        rtol,
        max_work,
        timeout_ms,
        deadline=None,
        replay=None,
    ):
        self.space, self.names = space, names
        self.input_ranges, self.atol, self.rtol = input_ranges or {}, atol, rtol
        self.max_work, self.timeout_ms = max_work, timeout_ms
        self.deadline = deadline
        # ``replay(a, b, leaf_values) -> Optional[bool]``: re-run the window on the
        # original models at full size (see ``_make_replay``); ``None`` disables it.
        self.replay = replay
        self.memo: Dict[Tuple[int, int], Window] = {}
        self.facts: Dict[Tuple[int, int], Optional[proved_arith.Fact]] = {}
        self.weights_left = _FACTS_MAX_WEIGHTS
        # Leave the other steps half of the time.
        self.facts_deadline = (
            None if deadline is None else (time.monotonic() + deadline) / 2
        )
        self.windows: List[Window] = []

    def label(self, i):
        return self.names.get(i, f"#{i}")

    def prove(self, a: int, b: int) -> Window:
        if (a, b) in self.memo:
            return self.memo[(a, b)]
        w = self._prove(a, b)
        self.memo[(a, b)] = w
        return w

    def _prove(self, a: int, b: int) -> Window:
        def mk(status, detail="", cex=None):
            return Window(self.label(a), self.label(b), status, detail, cex)

        if a == b:
            w = mk(PROVED_STRUCTURAL)
            w.exact = True
            return w
        fact = self.fact(a, b)
        if fact is not None and proved_arith.within(fact, self.atol):
            w = mk(PROVED_BOUND, f"differs by at most {fact.difference:.3g}")
            w.exact = fact.equal
            return w
        da, db = self.space.defs[a], self.space.defs[b]
        if (
            da.kind == db.kind == "op"
            and (da.domain, da.name, da.attrs, da.out_index)
            == (db.domain, db.name, db.attrs, db.out_index)
            and da.name not in _NONDETERMINISTIC
            and len(da.inputs) == len(db.inputs)
        ):
            present = [
                k
                for k, (x, y) in enumerate(zip(da.inputs, db.inputs))
                if x >= 0 and y >= 0
            ]
            subs = [self.prove(da.inputs[k], db.inputs[k]) for k in present]
            if all(s.status.startswith("proved") for s in subs) and all(
                (x < 0) == (y < 0) for x, y in zip(da.inputs, db.inputs)
            ):
                near = {k for k, s in zip(present, subs) if not s.exact}
                if not near or (self.rtol <= 1 and near <= _keeps_close(da)):
                    equal = "equal" if not near else "equal within the tolerance"
                    w = mk(PROVED_CONGRUENCE, f"same {da.name}, inputs proved {equal}")
                    w.children, w.exact = subs, not near
                    return w
            if not any(x.status == REFUTED for x in subs):
                # Nothing refuted, nothing proved: the whole-window encoding
                # contains the failed sub-window, so retrying it only repeats it.
                bad = next((x for x in subs if not x.status.startswith("proved")), None)
                if bad is not None and all(
                    (x < 0) == (y < 0) for x, y in zip(da.inputs, db.inputs)
                ):
                    w = mk(
                        SKIPPED, f"input {bad.orig} ~ {bad.simplified}: {bad.detail}"
                    )
                    w.children = subs
                    return w
        return self._smt(a, b, mk)

    # -- how far apart the two models can be, from operator to operator --------

    def fact(self, a: int, b: int) -> Optional[proved_arith.Fact]:
        """How far apart the two tensors can be, and the range of the first, by machine-checked
        rules (``docs/proved-arith.md``). None proves nothing."""
        stack = [(a, b)]
        while stack:
            pair = stack[-1]
            if pair in self.facts:
                stack.pop()
                continue
            needs, result = self._rule(*pair)
            missing = [p for p in needs if p not in self.facts]
            if missing:
                stack.extend(missing)
                continue
            stack.pop()
            self.facts[pair] = result([self.facts[p] for p in needs])
        return self.facts[(a, b)]

    def _out_of_budget(self) -> bool:
        return self.weights_left <= 0 or (
            self.facts_deadline is not None and time.monotonic() > self.facts_deadline
        )

    def _rule(self, a: int, b: int) -> Tuple[List[Tuple[int, int]], Callable]:
        """The pairs of tensors whose facts are needed, and what gives the fact of this pair."""
        space = self.space
        da, db = space.defs[a], space.defs[b]
        same = proved_arith.same_tensor() if a == b else None
        # A tensor both models share only needs a range, which starts at the inputs.
        if same is not None and (not self.input_ranges or self._out_of_budget()):
            return [], lambda _: same
        real = space.dtype.get(a) in _REAL and space.dtype.get(b) in _REAL
        if same is not None and da.kind != "op":
            ends: Optional[Tuple] = None
            if da.kind == "input" and real:
                ends = self.input_ranges.get(da.name)
            elif da.value is not None and da.value.dtype.kind == "f" and da.value.size:
                ends = (da.value, da.value)
            if ends is None:
                return [], lambda _: same
            box = float(np.min(ends[0])), float(np.max(ends[1]))
            if not np.all(np.isfinite(box)):
                return [], lambda _: same
            return [], lambda _: proved_arith.same_tensor(box)
        if da.kind != "op" or db.kind != "op":
            return [], lambda _: same

        # Two layers of one kind, constants folded into the weights or not.
        if real and not self._out_of_budget():
            for whole in (True, False):
                la = _layer(space, a, whole)
                lb = la if a == b else la and _layer(space, b, whole)
                if la is not None and lb is not None and la.key == lb.key:
                    return [(la.data, lb.data)], lambda facts: self._layer_fact(
                        facts[0], a, b, whole
                    ) or same

        same_op = (
            (da.domain, da.name, da.attrs, da.out_index)
            == (db.domain, db.name, db.attrs, db.out_index)
            and len(da.inputs) == len(db.inputs)
            and all((x < 0) == (y < 0) for x, y in zip(da.inputs, db.inputs))
        )
        if not same_op:
            return [], lambda _: None
        pairs = list(zip(da.inputs, db.inputs))
        if real and da.domain in ("", "ai.onnx"):
            step = _steps(space, da)
            if step is not None and all(
                x == y for k, (x, y) in enumerate(pairs) if k not in step[0]
            ):
                # Without a fact about its inputs, a shared tensor is still shared.
                return [
                    pairs[k] for k in step[0]
                ], lambda facts: same if None in facts else step[1](facts) or same
        if same is not None:
            return [], lambda _: same
        if da.name in _NONDETERMINISTIC:
            return [], lambda _: None
        # Whatever the operator does, it does the same to equal inputs.
        return (
            [p for p in pairs if p[0] != p[1]],
            lambda facts: (
                proved_arith.same_tensor()
                if all(fact is not None and fact.equal for fact in facts)
                else None
            ),
        )

    def _layer_fact(
        self, fact: Optional[proved_arith.Fact], a: int, b: int, whole: bool
    ) -> Optional[proved_arith.Fact]:
        la = _layer(self.space, a, whole)
        lb = la if a == b else _layer(self.space, b, whole)
        if fact is None or la is None or lb is None:
            return None
        if la.padded:
            fact = proved_arith.reach("join", fact, _ZERO)
        rows = max(1, _LAYER_CHUNK // la.weights.shape[1])
        parts = []
        for at in range(0, len(la.weights), rows):
            if self._out_of_budget():
                return None
            part = slice(at, at + rows)
            self.weights_left -= la.weights[part].size
            assert fact is not None
            one = proved_arith.reach_layer(fact, la.rows(part), lb.rows(part))
            if one is None:
                return None
            parts.append(one)
        return proved_arith.reach("join", *parts)

    def _smt(self, a, b, mk) -> Window:
        if self.deadline is not None and time.monotonic() > self.deadline:
            return mk(SKIPPED, _OUT_OF_TIME)
        ca, cb = _cone(self.space, a), _cone(self.space, b)
        # Shared non-constant tensors are cut points: proven equal by hashing,
        # so they become one shared free variable instead of being re-encoded.
        # Proofs under cuts are sound (the variable over-approximates the real
        # tensor), but a *counterexample* under cuts may not be reachable from
        # any real input -- so a cut-level witness is re-checked uncut below.
        cut = {i for i in ca & cb if self.space.defs[i].kind == "op"}
        res = self._attempt(a, b, cut)
        if res.status == "sat" and not res.only_inputs:
            res = self._attempt(a, b, set())
            if res.status == "skipped":
                res.detail = (
                    "a difference exists at an intermediate tensor shared by both models, but it "
                    f"could not be confirmed at the graph inputs ({res.detail})"
                )
        if res.status == "unsat":
            if res.reduction is not None:
                return mk(
                    PROVED_REDUCED,
                    f"{res.detail}; encoded at a reduced shape ({res.reduction.describe()}), "
                    "all ops spatially local -- see the certify module notes on shrinking",
                )
            return mk(PROVED_SMT, res.detail)
        if res.status == "sat":
            if res.reduction is not None:
                return self._confirm_reduced(a, b, res, mk)
            return mk(REFUTED, res.detail, res.cex)
        return mk(SKIPPED, res.detail)

    def _estimate_work(self, a, b, cut) -> int:
        """Multiply-adds the encoder would spend, from shapes alone (never over-estimates).

        Mirrors ``_Encoder``'s own accounting for the ops it counts, and counts 0 for
        anything it cannot size, so ``estimate > max_work`` implies the full-size
        encoding would have been rejected too -- without paying to build it first.
        """
        space = self.space
        total = 0
        for i in _cone(space, a) | _cone(space, b):
            d = space.defs[i]
            shape = space.shape.get(i)
            if d.kind == "const" or shape is None:
                continue
            size = int(np.prod(shape, dtype=np.int64))
            if d.kind == "input" or i in cut:
                total += size
            elif d.name == "Conv":
                w = space.defs[d.inputs[1]].value if len(d.inputs) > 1 else None
                if w is not None and w.ndim == 4:
                    total += size * int(w.shape[1] * w.shape[2] * w.shape[3])
            elif d.name in ("Add", "Sub", "Mul", "Relu", "Clip", "BatchNormalization"):
                total += size
        return total

    def _attempt(self, a, b, cut) -> "_Result":
        """Solve at full size; if (only) the size is the obstacle, retry spatially shrunk."""
        if self._estimate_work(a, b, cut) > self.max_work:
            res = _Result(
                "skipped",
                f"window too large (> {self.max_work} multiply-adds)",
                too_large=True,
            )
        else:
            res = self._solve(a, b, cut)
        if not (res.status == "skipped" and res.too_large):
            return res
        try:
            reduction = _plan_reduction(self.space, a, b, cut, self.input_ranges)
        except _NoShrink as why:
            res.detail += f"; not shrinkable: {why}"
            return res
        shrunk = self._solve(a, b, cut, reduction)
        if shrunk.status == "skipped":
            shrunk.detail = (
                f"{shrunk.detail} (even after shrinking to {reduction.describe()})"
            )
        return shrunk

    def _lift(
        self, red: "_Reduction", res: "_Result"
    ) -> Optional[Dict[int, np.ndarray]]:
        """Embed a reduced-shape counterexample into the full shape (class-preserving).

        The violating output position keeps its border class: a bottom-affected
        position is moved down by ``N - N'``, others stay put (see the shrink notes).
        Only the position's patch is copied; the rest is filled with a value inside
        each input's range (0 where there is none), so the lifted input stays in the box.
        """
        if res.bad_index is None or len(res.bad_index) != 4:
            return None
        lifted: Dict[int, np.ndarray] = {}
        for i in red.leaves:
            small = res.cex_by_id.get(i)
            full_shape = self.space.shape.get(i)
            if small is None or full_shape is None:
                return None
            d = self.space.defs[i]
            fill = 0.0
            rng = self.input_ranges.get(d.name) if d.kind == "input" else None
            if rng is not None:
                lo = float(np.min(np.asarray(rng[0], dtype=np.float64)))
                hi = float(np.max(np.asarray(rng[1], dtype=np.float64)))
                fill = min(max(0.0, lo), hi)
            big = np.full(full_shape, fill, dtype=np.float64)
            spans = []
            for ax, p in enumerate(res.bad_index[2:]):
                g = red.axes[ax]
                n_small, n_full = red.reduced_hw[ax], red.full_hw[ax]
                lo_px = max(0, p * g.stride - g.lead)
                hi_px = min(n_small, p * g.stride + g.tail)
                shift = n_full - n_small if p * g.stride + g.tail > n_small else 0
                spans.append((lo_px, hi_px, shift))
            (h0, h1, hs), (w0, w1, ws) = spans
            big[0, :, h0 + hs : h1 + hs, w0 + ws : w1 + ws] = small[0, :, h0:h1, w0:w1]
            lifted[i] = big
        return lifted

    def _confirm_reduced(self, a, b, res: "_Result", mk) -> Window:
        """A difference found at a reduced shape: lift, replay on the real models, then report.

        The verdict does not depend on the replay (the shrink argument already says the
        full-size window has the same position functions), but a false "refuted" is a
        loud warning in ``simplify``, so a replay that *disagrees* downgrades to
        ``skipped`` instead of being ignored.
        """
        red = res.reduction
        assert red is not None
        lifted = self._lift(red, res)
        cex = res.cex
        where = f"found at a reduced shape ({red.describe()})"
        if lifted is None:
            return mk(
                REFUTED,
                f"{res.detail}; {where}, no full-size counterexample could be built",
                cex,
            )
        by_name = {
            (
                self.space.defs[i].name
                if self.space.defs[i].kind == "input"
                else f"tensor#{i}"
            ): v
            for i, v in lifted.items()
        }
        confirmed = None if self.replay is None else self.replay(a, b, lifted)
        if confirmed is True:
            return mk(
                REFUTED,
                f"{res.detail}; {where}, lifted to full size and confirmed on the original models",
                by_name,
            )
        if confirmed is False:
            return mk(
                SKIPPED,
                f"a difference was found at a reduced shape ({red.describe()}) but did not reproduce "
                "when replayed on the original models at full size (margin below float32 rounding?)",
            )
        return mk(
            REFUTED,
            f"{res.detail}; {where}, lifted to full size but not replayed (onnxruntime unavailable "
            "or the window could not be extracted)",
            by_name,
        )

    def _solve(self, a, b, cut, reduction: Optional[_Reduction] = None) -> "_Result":
        """Solve one window, optionally with its leaves shrunk to ``reduction.shapes``."""
        z3 = _z3()
        enc = _Encoder(self.space, self.input_ranges, self.max_work, self.deadline)
        enc.cut = cut
        if reduction is not None:
            enc.shape_override = dict(reduction.shapes)
        try:
            va, vb = enc.value(a), enc.value(b)
            if va.shape != vb.shape:
                return _Result("sat", f"output shapes differ: {va.shape} vs {vb.shape}")
            s = z3.Solver()
            s.add(*enc.constraints)
            atol, rtol = enc.real(self.atol), enc.real(self.rtol)
            # One query per output element, each with its own share of the
            # time budget: a single big Or over every element is far harder
            # for the solver than the same facts checked one at a time.
            n = va.size
            budget = self.timeout_ms
            if self.deadline is not None:
                budget = min(
                    budget, max(500, int((self.deadline - time.monotonic()) * 1000))
                )
            share = max(500, budget // max(1, min(n, 8)))
            s.set("timeout", share)
            r = z3.unsat
            bad_flat = -1
            within_tolerance_of_itself = self.atol >= 0 and self.rtol >= 0
            for k, (x, y) in enumerate(zip(va.reshape(-1), vb.reshape(-1))):
                # Z3 shares equal terms, so this is a cheap comparison. Windows
                # that only move data around have nothing else to prove.
                if within_tolerance_of_itself and x.eq(y):
                    continue
                if self.deadline is not None:
                    left = int((self.deadline - time.monotonic()) * 1000)
                    if left <= 0:
                        return _Result("skipped", _OUT_OF_TIME)
                    if left < share:
                        s.set("timeout", left)
                diff = x - y
                ady = z3.If(y >= 0, y, -y)
                s.push()
                s.add(z3.If(diff >= 0, diff, -diff) > atol + rtol * ady)
                r = s.check()
                if r != z3.unsat:
                    bad_flat = k
                    break
                s.pop()
        except _TooLarge as e:
            return _Result("skipped", str(e), too_large=True)
        except _Skip as e:
            return _Result("skipped", str(e))
        if r == z3.unsat:
            return _Result(
                "unsat",
                f"{va.size} elements, {enc.work} multiply-adds",
                reduction=reduction,
            )
        if r == z3.sat:
            m = s.model()
            cex: Dict[str, np.ndarray] = {}
            by_id: Dict[int, np.ndarray] = {}
            only_inputs = True
            for i, arr in enc.leaves.items():
                d = self.space.defs[i]
                only_inputs &= d.kind == "input"
                vals = np.array(
                    [
                        float(m.eval(v, model_completion=True).as_fraction())
                        for v in arr.reshape(-1)
                    ]
                ).reshape(arr.shape)
                cex[d.name if d.kind == "input" else f"tensor#{i}"] = vals
                by_id[i] = vals
            bad_index = (
                tuple(int(x) for x in np.unravel_index(bad_flat, va.shape))
                if bad_flat >= 0
                else None
            )
            big = max((float(np.abs(v).max()) for v in cex.values()), default=0.0)
            note = "solver found an input where the two sides differ"
            if not enc.has_bounds:
                note += (
                    f" (counterexample magnitude {big:.3g}; {NEEDS_RANGES_HINT}, so this may be"
                    " float rounding of re-computed constants amplified by a huge input -- give"
                    " input_ranges to certify over the realistic domain)"
                )
            return _Result(
                "sat",
                note,
                cex,
                by_id,
                only_inputs,
                bad_index=bad_index,
                reduction=reduction,
            )
        hint = (
            "" if enc.has_bounds else "; no input_ranges given, so inputs are unbounded"
        )
        return _Result("skipped", f"solver gave up ({s.reason_unknown()}){hint}")


def _make_replay(orig, simplified, ta, tb, space, atol, rtol):
    """Build ``replay(a, b, leaf_values)``: run the window on both real models at full size.

    Extracts each side's sub-graph (leaf tensors -> root tensor) with
    ``onnx.utils.Extractor`` and runs it in onnxruntime on the lifted leaf values.
    Returns ``True`` if the roots differ beyond the tolerance, ``False`` if they do
    not, and ``None`` when it cannot run (no onnxruntime, extraction failed, ...).
    """
    if importlib.util.find_spec("onnxruntime") is None:
        return None
    inv_a: Dict[int, str] = {}
    for n, i in ta.items():
        inv_a.setdefault(i, n)
    inv_b: Dict[int, str] = {}
    for n, i in tb.items():
        inv_b.setdefault(i, n)

    def replay(a: int, b: int, lifted: Dict[int, np.ndarray]) -> Optional[bool]:
        try:
            import onnx.utils
            import onnxruntime as ort

            outs = []
            for model, inv, root in ((orig, inv_a, a), (simplified, inv_b, b)):
                cone = _cone(space, root)
                ids = [i for i in lifted if i in cone]
                names = [inv[i] for i in ids]
                sub = onnx.utils.Extractor(model).extract_model(names, [inv[root]])
                sess = ort.InferenceSession(
                    sub.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                feeds = {}
                for i, n in zip(ids, names):
                    dt = (
                        np.float64
                        if space.dtype.get(i) == onnx.TensorProto.DOUBLE
                        else np.float32
                    )
                    feeds[n] = lifted[i].astype(dt)
                outs.append(np.asarray(sess.run(None, feeds)[0], dtype=np.float64))
            oa, ob = outs
            if oa.shape != ob.shape:
                return True
            return bool(np.any(np.abs(oa - ob) > atol + rtol * np.abs(ob)))
        except Exception:
            return None

    return replay


# Upper bound, in float64 elements, on what the zonotope fallback may allocate (256 MB estimated;
# measured peak is about 1.4x the estimate: 28.6M estimated -> ~330 MB extra RSS, 0.5 s). Zonotope
# generators are dense (symbols x tensor size) and the evaluator keeps every tensor, so memory,
# not time, is the limit. It only runs for outputs the SMT steps already gave up on.
_ZONOTOPE_MAX_ELEMENTS = 32_000_000
_ZONOTOPE_NONLINEAR = frozenset({"Relu", "Sigmoid", "Tanh"})


def _without_range_annotations(model: onnx.ModelProto) -> onnx.ModelProto:
    """``model`` minus its ``onnxsim.range.*`` annotations (a copy only if it has any).

    ``zonotope`` merges a model's own annotations over the ``input_ranges`` it is given, while
    ``certify``'s documented rule is "inputs not listed in ``input_ranges`` are unbounded".
    Stripping keeps the zonotope step from proving more than the Z3 steps were allowed to assume.
    """
    prefix = "onnxsim.range."
    if not any(p.key.startswith(prefix) for p in model.metadata_props):
        return model
    out = onnx.ModelProto()
    out.CopyFrom(model)
    keep = [
        (p.key, p.value) for p in out.metadata_props if not p.key.startswith(prefix)
    ]
    del out.metadata_props[:]
    for k, v in keep:
        entry = out.metadata_props.add()
        entry.key, entry.value = k, v
    return out


class _Rounding:
    """Whether two tensors are computed by the same operators, except for layers whose
    constants differ by a few float32 roundings."""

    def __init__(self, space: _Space):
        self.space = space
        # For a pair of tensors: the pairs it rests on and the layer that differs, if any.
        # None if the tensors are not related this way.
        self.found: Dict[Tuple[int, int], Optional[tuple]] = {}
        self.confirmed: Dict[Tuple[int, int], bool] = {}

    def _choices(self, a: int, b: int) -> List[tuple]:
        space = self.space
        da, db = space.defs[a], space.defs[b]
        if a == b:
            return [((), None)]
        if da.kind != "op" or db.kind != "op":
            return []
        choices: List[tuple] = []
        if (
            _same_operator(da, db)
            and da.name not in _NONDETERMINISTIC
            and all((x < 0) == (y < 0) for x, y in zip(da.inputs, db.inputs))
        ):
            pairs = [p for p in zip(da.inputs, db.inputs) if p[0] != p[1]]
            choices.append((tuple(pairs), None))
        float32 = onnx.TensorProto.FLOAT
        if space.dtype.get(a) == float32 and space.dtype.get(b) == float32:
            for whole in (True, False):
                la = _layer(space, a, whole)
                lb = la and _layer(space, b, whole)
                if la is None or lb is None or la.key != lb.key:
                    continue
                ratio = _rounding_ratio(la, lb)
                if ratio <= _ROUNDINGS * _FLOAT32_ROUNDING:
                    choices.append((((la.data, lb.data),), (whole, ratio)))
        return choices

    def related(self, a: int, b: int) -> bool:
        stack: List[tuple] = [((a, b), None)]
        while stack:
            pair, choices = stack.pop()
            if pair in self.found:
                continue
            if choices is None:
                choices = self._choices(*pair)
            while choices:
                needs = choices[0][0]
                if any(p in self.found and self.found[p] is None for p in needs):
                    choices = choices[1:]
                    continue
                missing = [p for p in needs if p not in self.found]
                if missing:
                    stack.append((pair, choices))
                    stack.append((missing[0], None))
                else:
                    self.found[pair] = choices[0]
                break
            else:
                self.found[pair] = None
        return self.found[(a, b)] is not None

    def layers(self, a: int, b: int) -> Dict[Tuple[int, int], tuple]:
        """The layers that differ below two related tensors."""
        seen, stack, layers = set(), [(a, b)], {}
        while stack:
            pair = stack.pop()
            if pair in seen:
                continue
            seen.add(pair)
            choice = self.found[pair]
            assert choice is not None
            if choice[1] is not None:
                layers[pair] = choice[1]
            stack.extend(choice[0])
        return layers

    def seconds(self, pairs: List[Tuple[int, int]]) -> float:
        """About how long it takes to confirm them."""
        layers = {k: v for a, b in pairs for k, v in self.layers(a, b).items()}
        found = (_layer(self.space, a, v[0]) for (a, _), v in layers.items())
        # Each channel also has two biases and what comes after them.
        sizes = (
            la.weights.size + len(la.weights) * (2 + 2 * len(la.after))
            for la in found
            if la
        )
        return sum(sizes) * _SECONDS_PER_WEIGHT

    def confirm(self, a: int, b: int, deadline: Optional[float]) -> Optional[float]:
        """The greatest ratio, if the machine-checked code confirms that of every layer."""
        worst = 0.0
        for pair, (whole, ratio) in self.layers(a, b).items():
            if pair not in self.confirmed:
                la, lb = (_layer(self.space, i, whole) for i in pair)
                assert la is not None and lb is not None
                rows = max(1, _LAYER_CHUNK // la.weights.shape[1])
                for at in range(0, len(la.weights), rows):
                    if deadline is not None and time.monotonic() > deadline:
                        return None
                    part = slice(at, at + rows)
                    if not proved_arith.only_rounded(
                        la.rows(part), lb.rows(part), ratio
                    ):
                        self.confirmed[pair] = False
                        break
                else:
                    self.confirmed[pair] = True
            if not self.confirmed[pair]:
                return None
            worst = max(worst, ratio)
        return worst


def _rounded_text(ratio: float) -> str:
    return (
        "the same operators, and constants off by at most "
        f"{max(ratio / _FLOAT32_ROUNDING, 0.01):.2g} float32 roundings in each layer"
    )


def _rounding_ratio(la: _Layer, lb: _Layer) -> float:
    """The least ratio for ``proved_arith.only_rounded``, a little more to be safe."""

    def composed(after, bias):
        s, t = np.ones_like(bias), bias
        for scale, shift in after:
            s, t = s * scale, t * scale + shift
        return s, t

    with np.errstate(all="ignore"):
        s, t = composed(la.after, la.bias)
        s_b, t_b = composed(lb.after, lb.bias)
        s_abs, t_abs = composed(
            [(np.abs(x), np.abs(y)) for x, y in la.after], np.abs(la.bias)
        )
        off = np.abs(la.weights * s[:, None] - lb.weights * s_b[:, None])
        size = np.abs(la.weights) * s_abs[:, None]
        off = np.append(off.reshape(-1), np.abs(t - t_b))
        size = np.append(size.reshape(-1), t_abs)
        ratio = np.where(off == 0, 0.0, off / size)
    worst = float(np.max(ratio)) if ratio.size else float("inf")
    return float("inf") if np.isnan(worst) else worst * (1 + 1e-6) + 1e-14


def _zonotope_cost(
    orig: onnx.ModelProto, simplified: onnx.ModelProto, n_in: int, cap: int
) -> int:
    """Rough float64-element count the zonotope evaluation would hold, from shapes alone.

    Walks both models in order: a tensor carries as many generators as were created upstream
    (the input symbols plus one fresh symbol per element of every earlier nonlinearity, in
    either model), capped as the evaluator caps them. Over-estimates rather than under.
    """
    running, total = n_in, 0
    for model in (orig, simplified):
        shapes = _shapes(model)
        for node in model.graph.node:
            for out in node.output:
                shape = shapes.get(out, (None, 0))[0] if out else None
                if shape is None:
                    continue
                size = int(np.prod(shape, dtype=np.int64)) if shape else 1
                if node.op_type in _ZONOTOPE_NONLINEAR:
                    running += size
                total += min(running, cap + size) * size
    return total


def _zonotope_check(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]],
    atol: float,
    rtol: float,
    outputs: List[str],
    deadline: Optional[float] = None,
) -> Dict[str, Tuple[bool, str]]:
    """Try to prove each of ``outputs`` equal with zonotopes: ``{output: (proved, detail)}``.

    Sound by construction (see the module notes, step 5) and never raises; every reason for not
    attempting or not proving is returned as text.
    """

    def none(why: str) -> Dict[str, Tuple[bool, str]]:
        return {o: (False, f"zonotope not used: {why}") for o in outputs}

    try:
        from . import zonotope as _zono

        # Same rule as the Z3 steps: only the explicit ``input_ranges`` bound the inputs
        # (a model's own annotations reach here via ``simplify``, which passes them in).
        boxes: Dict[str, Tuple] = dict(input_ranges or {})
        inits = {t.name for t in orig.graph.initializer}
        n_in = 0
        for vi in orig.graph.input:
            if vi.name in inits:
                continue
            if vi.name not in boxes:
                return none(f"input {vi.name!r} has no range")
            lo, hi = (np.asarray(b, dtype=np.float64) for b in boxes[vi.name])
            if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                return none(f"input {vi.name!r} has an unbounded range")
            dims = [
                d.dim_value if d.HasField("dim_value") else 0
                for d in vi.type.tensor_type.shape.dim
            ]
            if not dims or any(d <= 0 for d in dims):
                return none(f"input {vi.name!r} has no static shape")
            n_in += int(np.prod(dims, dtype=np.int64))
        cost = _zonotope_cost(orig, simplified, n_in, _zono.DEFAULT_MAX_SYMBOLS)
        if cost > _ZONOTOPE_MAX_ELEMENTS:
            return none(
                f"too large (about {cost / 1e6:.0f}M elements > {_ZONOTOPE_MAX_ELEMENTS / 1e6:.0f}M)"
            )
        if deadline is not None and time.monotonic() > deadline:
            return none(_OUT_OF_TIME)
        bound = _zono.bound_difference(
            _without_range_annotations(orig),
            _without_range_annotations(simplified),
            boxes,
        )
    except Exception as e:  # certification must never break its caller
        return none(f"failed ({type(e).__name__}: {e})")

    notes = "; ".join(bound.notes[:2])
    suffix = f" [{notes}]" if notes else ""
    verdicts: Dict[str, Tuple[bool, str]] = {}
    for o in outputs:
        d, ref = bound.max_abs.get(o), bound.ref_min_abs.get(o)
        if d is None or ref is None:
            verdicts[o] = (False, "zonotope not used: no bound for this output")
            continue
        if not np.all(np.isfinite(d)):
            verdicts[o] = (False, f"zonotope bound is unbounded{suffix}")
            continue
        worst = float(np.max(d)) if np.size(d) else 0.0
        proved = bool(np.all(d <= atol + rtol * ref))
        verdicts[o] = (
            proved,
            f"zonotope: max|orig-simplified| <= {worst:.3g} over the input box "
            f"(tolerance {atol:g} + {rtol:g}*min|simplified|){suffix}",
        )
    return verdicts


def certify(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    atol: Union[float, str] = 1e-5,
    rtol: float = 1e-4,
    max_work: int = 300_000,
    timeout_ms: int = 60_000,
    total_timeout_ms: Optional[int] = None,
    precision: str = "fp32",
) -> CertifyReport:
    """Try to prove ``simplified`` computes the same outputs as ``orig``.

    :param input_ranges: ``{input_name: (lo, hi)}`` boxes (scalars or arrays
        broadcastable to the input's shape). Inputs not listed are unbounded --
        the proof then holds for every real input.
    :param atol, rtol: the same tolerance meaning as ``simplify(check_atol=,
        check_rtol=)``: two outputs agree when ``|a - b| <= atol + rtol * |b|``.
        ``atol="certified"`` additionally certifies a tolerance for the fp32 *executions* (step 6
        of the module notes): the real-arithmetic proof runs with ``atol=1e-5`` and each proved
        output gets ``proved-fp32`` and ``CertifyReport.tolerance``; an output without a finite
        certified tolerance is ``skipped`` with the reason.
    :param precision: ``"fp32"`` (default), ``"fp16"`` or ``"bf16"``; only used by
        ``atol="certified"`` (the unit roundoff of the executions being certified).
    :param max_work: budget of multiply-adds / variables per SMT window; a
        bigger window is reported ``skipped``.
    :param timeout_ms: per-window solver timeout.
    :param total_timeout_ms: wall-clock budget for the whole call; windows reached after it
        is spent are reported ``skipped``. ``None`` means no overall limit.
    """
    certified = isinstance(atol, str)
    if isinstance(atol, str):
        if atol != CERTIFIED:
            raise ValueError(f"atol must be a number or {CERTIFIED!r}, got {atol!r}")
        atol = _REAL_ATOL
    space = _Space()
    deadline = (
        None
        if total_timeout_ms is None
        else time.monotonic() + total_timeout_ms / 1000.0
    )
    orig, simplified = _sorted(_inlined(orig)), _sorted(_inlined(simplified))
    in_a, in_b = _input_types(orig.graph), _input_types(simplified.graph)
    if set(in_a) != set(in_b):
        raise ValueError(f"graph inputs differ: {sorted(in_a)} vs {sorted(in_b)}")
    other = sorted(name for name in in_a if in_a[name] != in_b[name])
    if other:
        raise ValueError(f"graph inputs have other types: {other}")
    ta, tb = _index(space, orig, False), _index(space, simplified, False)
    _check_numbering(space)
    out_a = [o.name for o in orig.graph.output]
    out_b = [o.name for o in simplified.graph.output]
    if out_a != out_b:
        raise ValueError(f"graph outputs differ: {out_a} vs {out_b}")
    if any(ta[o] != tb[o] for o in out_a):
        # Something differs: only now pay for shape inference (needed by the SMT encoding).
        for model, tid in ((orig, ta), (simplified, tb)):
            for name, (dims, elem) in _dims(model).items():
                if name in tid:
                    space.shape.setdefault(tid[name], _known(dims))
                    if space.dims.get(tid[name]) is None:
                        space.dims[tid[name]] = dims
                    space.dtype.setdefault(tid[name], elem)
    names: Dict[int, str] = {}
    for name, i in list(tb.items()) + list(ta.items()):
        names.setdefault(i, name)
    # Whatever the tolerance decides, constants that are only rounded can be confirmed. Keep the
    # time for it, up to half of what there is.
    rounding = _Rounding(space)
    related = [o for o in out_a if ta[o] != tb[o] and rounding.related(ta[o], tb[o])]
    prover_deadline = deadline
    if deadline is not None and related:
        left = deadline - time.monotonic()
        need = rounding.seconds([(ta[o], tb[o]) for o in related])
        prover_deadline = deadline - max(0.0, min(need, left / 2))
    prover = _Prover(
        space,
        names,
        input_ranges,
        atol,
        rtol,
        max_work,
        timeout_ms,
        prover_deadline,
        replay=_make_replay(orig, simplified, ta, tb, space, atol, rtol),
    )
    outputs, windows, seen = {}, [], set()
    tops: Dict[str, Window] = {o: prover.prove(ta[o], tb[o]) for o in out_a}
    for o, w in tops.items():
        outputs[o] = w.status
    # Last resort for outputs still ``skipped`` (never for ``refuted``): zonotope bounds.
    skipped = [o for o in out_a if outputs[o] == SKIPPED]
    if skipped:
        for o, (proved, detail) in _zonotope_check(
            orig, simplified, input_ranges, atol, rtol, skipped, prover_deadline
        ).items():
            old = tops[o]
            if proved:
                tops[o] = Window(
                    o, o, PROVED_AFFINE, f"{detail} (SMT window: {old.detail})"
                )
                outputs[o] = PROVED_AFFINE
            else:
                old.detail = f"{old.detail}; {detail}" if old.detail else detail

    ratios: Dict[str, float] = {}
    for o in related:
        if outputs[o] in (SKIPPED, REFUTED):
            ratio = rounding.confirm(ta[o], tb[o], deadline)
            if ratio is None:
                continue
            ratios[o] = ratio
            if outputs[o] == SKIPPED:
                outputs[o] = ROUNDED
                tops[o] = dataclasses.replace(
                    tops[o],
                    status=ROUNDED,
                    detail=f"{_rounded_text(ratio)}; not proved: {tops[o].detail}",
                )

    def collect(w: Window):
        # Only obligations the final verdict actually rests on -- not sub-proofs
        # that failed inside a congruence attempt later settled by SMT.
        if id(w) in seen:
            return
        seen.add(id(w))
        if w.status != PROVED_STRUCTURAL:
            windows.append(w)
        for c in w.children:
            collect(c)

    for o in out_a:
        collect(tops[o])
    # The proved bound on the difference of each output, also where it misses the tolerance.
    bounds = {
        o: fact.difference
        for o in out_a
        if (fact := prover.facts.get((ta[o], tb[o]))) is not None
    }
    for o in out_a:
        if outputs[o] in (SKIPPED, ROUNDED) and o in bounds:
            tops[o].detail += f"; differs by at most {bounds[o]:.3g}"
    report = CertifyReport(outputs, windows, rounding=ratios)
    if certified:
        _apply_certified_tolerance(
            report,
            orig,
            simplified,
            input_ranges,
            atol,
            rtol,
            precision,
            deadline,
            bounds,
        )
    return report


def _input_boxes(
    model: onnx.ModelProto, input_ranges: Optional[Dict[str, Tuple]]
) -> Tuple[Dict[str, Tuple], int, str]:
    """``(boxes, number of input elements, reason)``; ``reason`` is non-empty if a finite static box is missing."""
    boxes: Dict[str, Tuple] = dict(input_ranges or {})
    inits = {t.name for t in model.graph.initializer}
    n_in = 0
    for vi in model.graph.input:
        if vi.name in inits:
            continue
        if vi.name not in boxes:
            return boxes, 0, f"input {vi.name!r} has no range"
        lo, hi = (np.asarray(b, dtype=np.float64) for b in boxes[vi.name])
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return boxes, 0, f"input {vi.name!r} has an unbounded range"
        dims = [
            d.dim_value if d.HasField("dim_value") else 0
            for d in vi.type.tensor_type.shape.dim
        ]
        if not dims or any(d <= 0 for d in dims):
            return boxes, 0, f"input {vi.name!r} has no static shape"
        n_in += int(np.prod(dims, dtype=np.int64))
    return boxes, n_in, ""


def _certified_tolerance(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]],
    atol: float,
    rtol: float,
    precision: str,
    real_status: Dict[str, str],
    deadline: Optional[float],
    bounds: Optional[Dict[str, float]] = None,
) -> Tuple[Optional[CertifiedTolerance], str]:
    """``(tolerance, "")`` or ``(None, reason)``; never raises. See step 6 of the module notes."""
    inf = float("inf")
    try:
        from . import fp_error as _fp
        from . import interval as _interval
        from . import zonotope as _zono

        boxes, n_in, why = _input_boxes(orig, input_ranges)
        if why:
            return None, f"{why}, so the fp32 roundoff is unbounded"
        cost = _zonotope_cost(orig, simplified, n_in, _zono.DEFAULT_MAX_SYMBOLS)
        if cost > _ZONOTOPE_MAX_ELEMENTS:
            return None, (
                f"model too large for the zonotope bound the tolerance needs "
                f"(about {cost / 1e6:.0f}M elements > {_ZONOTOPE_MAX_ELEMENTS / 1e6:.0f}M)"
            )
        if deadline is not None and time.monotonic() > deadline:
            return None, _OUT_OF_TIME
        a, b = _without_range_annotations(orig), _without_range_annotations(simplified)
        tol = _fp.tolerance_for(a, b, boxes, precision)
        hull = _interval.propagate(b, boxes)
    except Exception as e:  # certification must never break its caller
        return None, f"failed ({type(e).__name__}: {e})"

    out_atol: Dict[str, float] = {}
    real: Dict[str, float] = {}
    for o, status in real_status.items():
        d_zono = tol.real_difference.get(o, inf)
        # The bound the proof itself established, usable only where it is a tolerance-level
        # statement about the OUTPUT pair (not congruence: see the module notes).
        t_proof = inf
        if status == PROVED_STRUCTURAL:
            t_proof = 0.0
        elif status in (PROVED_SMT, PROVED_REDUCED):
            try:
                lo, hi = hull.hull(o)
                t_proof = atol + rtol * max(abs(lo), abs(hi))
            except Exception:
                t_proof = inf
        real[o] = min(d_zono, t_proof, (bounds or {}).get(o, inf))
        out_atol[o] = (
            real[o]
            + tol.roundoff_orig.get(o, inf)
            + tol.roundoff_simplified.get(o, inf)
        )
    return (
        CertifiedTolerance(
            precision,
            out_atol,
            real,
            dict(tol.roundoff_orig),
            dict(tol.roundoff_simplified),
            list(tol.notes),
        ),
        "",
    )


def _apply_certified_tolerance(
    report: CertifyReport,
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]],
    atol: float,
    rtol: float,
    precision: str,
    deadline: Optional[float],
    bounds: Dict[str, float],
) -> None:
    """Upgrade proved outputs to ``proved-fp32`` (or ``skipped`` with a reason), in place."""
    report.real_outputs = dict(report.outputs)
    proved = {o: s for o, s in report.outputs.items() if s.startswith("proved")}
    # A refuted output has a counterexample: no tolerance is reported for it. A skipped one
    # still gets the zonotope-based tolerance if it exists, for information only (its verdict
    # stays ``skipped``: the real-arithmetic proof at the default thresholds is missing, and a
    # certified bound X is a bound, not an equality -- a wrong rewrite also has a finite X).
    candidates = {o: s for o, s in report.outputs.items() if s != REFUTED}
    tol, why = (
        _certified_tolerance(
            orig,
            simplified,
            input_ranges,
            atol,
            rtol,
            precision,
            candidates,
            deadline,
            bounds,
        )
        if candidates
        else (None, "")
    )
    report.tolerance = tol
    for o, real_status in candidates.items():
        if real_status.startswith("proved"):
            continue
        x = tol.atol.get(o, float("inf")) if tol is not None else float("inf")
        if tol is not None and np.isfinite(x):
            report.windows.append(
                Window(
                    o,
                    o,
                    SKIPPED,
                    f"for information: every {precision} execution of the two models differs by "
                    f"at most {x:.3g} on this input box (real {tol.real_bound[o]:.3g} + roundoff "
                    f"{tol.roundoff_orig[o]:.3g} + {tol.roundoff_simplified[o]:.3g}); the "
                    f"real-arithmetic proof at atol={atol:g}, rtol={rtol:g} is not available",
                )
            )
    for o, real_status in proved.items():
        x = tol.atol.get(o, float("inf")) if tol is not None else float("inf")
        if tol is not None and np.isfinite(x):
            report.outputs[o] = PROVED_FP32
            report.windows.append(
                Window(
                    o,
                    o,
                    PROVED_FP32,
                    f"proved equal in real arithmetic ({real_status}); certified {precision} "
                    f"tolerance {x:.3g} = real {tol.real_bound[o]:.3g} + roundoff(orig) "
                    f"{tol.roundoff_orig[o]:.3g} + roundoff(simplified) "
                    f"{tol.roundoff_simplified[o]:.3g}",
                )
            )
            continue
        reason = why or "an infinite bound term"
        if tol is not None:
            if real_status == PROVED_CONGRUENCE and not np.isfinite(
                tol.real_bound.get(o, float("inf"))
            ):
                reason = (
                    "the real-arithmetic proof rests on congruence peeling, which is not a "
                    "tolerance-level bound, and the zonotope bound is unbounded"
                )
            elif tol.notes:
                reason = "; ".join(tol.notes[:2])
        report.outputs[o] = SKIPPED
        report.windows.append(
            Window(
                o,
                o,
                SKIPPED,
                f"proved equal in real arithmetic ({real_status}), but no certified {precision} "
                f"tolerance: {reason}",
            )
        )


def _concrete_eval(
    model: onnx.ModelProto, feeds: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Evaluate ``model`` through the SMT encoding on concrete inputs (test hook).

    Used by ``tests/test_certify.py`` to check the op encodings above against
    onnx's reference evaluator, since the encoding is part of what a proof trusts.
    """
    z3 = _z3()
    space = _Space()
    tid = _index(space, model)
    enc = _Encoder(space, None, 10**9)
    for name, arr in feeds.items():
        enc.leaves[tid[name]] = enc.lift(np.asarray(arr))
    out = {}
    for o in model.graph.output:
        v = enc.value(tid[o.name])
        flat = [float(z3.simplify(e).as_fraction()) for e in v.reshape(-1)]
        out[o.name] = np.array(flat).reshape(v.shape)
    return out
