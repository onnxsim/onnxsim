"""Range-driven simplification and safe dtype narrowing -- strictly opt-in, precondition-tracked.

``onnxsim.simplify`` rewrites a graph so that it computes the same function *for every input*.
A declared **input range** ("this is an image in [0, 1]", "these are token ids below 30522")
justifies more: a ``Relu`` whose operand is provably non-negative is an identity, a ``Clip`` whose
bounds the operand already satisfies is an identity, a ``Where`` with a decided condition is one
of its branches, an ``int64`` index tensor whose values fit in ``int32`` can be an ``int32`` tensor.
This module finds those rewrites with interval analysis (:mod:`onnxsim.interval`, optionally
tightened by :mod:`onnxsim.crown`) and applies them.

**Every range-dependent rewrite is valid only inside the declared box.** Therefore:

* :func:`apply` never runs without ranges and never runs by default anywhere: it is an explicit call.
* The returned model records the box it relied on under ``onnxsim.precondition.range.<input>``
  (model-level ``metadata_props``, same JSON as :mod:`onnxsim.ranges`) and a machine-readable log
  under ``onnxsim.range_opt.log``. Deployments can call :func:`check_precondition` to reject
  inputs outside the box.
* Each rewrite carries its proof (the proving interval). A rewrite that would also be valid with
  every input unbounded is marked ``unconditional`` and needs no precondition.
* Rewrites that change the model's *interface* (an ``int64`` graph input becoming ``int32``)
  additionally require ``allow_interface_change=True``.

Rules
-----
``dead_relu``, ``dead_abs`` (also ``Abs`` of a non-positive operand becomes ``Neg``), ``dead_clip``
(whole ``Clip`` removed, or only the redundant bound dropped), ``dead_minmax`` (``Min``/``Max``
against a constant or another tensor), ``decided_where`` and ``decided_if`` (the condition is a
comparison the intervals decide), ``cast_noop`` / ``cast_roundtrip`` (a ``Cast`` pair that provably
loses nothing), ``narrow_const_index`` (constant ``int64`` index tensors of ``Gather`` /
``GatherElements`` / ``Slice`` become ``int32``; ``Slice`` bounds beyond ``int32`` are clamped, which
``Slice`` semantics make equivalent), ``narrow_input`` (an ``int64`` graph input used only as
indices / cast source becomes ``int32``; interface change), ``softmax_no_max`` (a decomposed softmax
``Exp(x - ReduceMax(x)) / ReduceSum(...)`` loses the max subtraction when the logits are in a range
where ``exp`` cannot overflow or underflow in float32).

Report-only (never applied): ``fp16_risk`` (tensors, accumulators and ``Exp`` operands whose proven
range exceeds float16) and ``int64_fits_int32`` (computed ``int64`` tensors that would fit).

What a proof means
------------------
Intervals enclose the **real-number** function; float32 execution can differ by rounding, so a
rewrite justified at the edge of a range (``lo`` exactly ``0`` for a ``Relu``) can change a value by
float-rounding magnitude. ``margin`` demands a gap. Outside the declared box the rewritten model can
differ arbitrarily from the original -- that is the point of the precondition.

Implementation: the analysis and the rewriting are C++ (the ``range_opt_analyze``,
``range_opt_apply``, ``range_opt_edit`` and ``range_opt_stamp`` passes,
``onnxsim/ported_range_opt.{h,cpp}``, also reachable from the C API, Rust and WebAssembly through
the pass registry). This module packs the arguments and rebuilds :class:`Rewrite` objects; the
CROWN engine (:mod:`onnxsim.crown`, torch), the deployment guard and the CLI stay in Python.
"""

import argparse
import dataclasses
import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx

from . import interval as _interval
from . import ranges as _ranges
from .passes import run_pass

PRECONDITION_PREFIX = "onnxsim.precondition.range."
LOG_KEY = "onnxsim.range_opt.log"

INT32_MAX = 2**31 - 1
INT32_MIN = -(2**31)
FP16_MAX = 65504.0
# float32 exp(x) is finite for x <= 88.72 and a normal number for x >= -87.3; keep a margin.
_EXP_HI = 88.0
_EXP_LO = -80.0

ALL_RULES = (
    "dead_relu",
    "dead_abs",
    "dead_clip",
    "dead_minmax",
    "decided_where",
    "decided_if",
    "cast_noop",
    "cast_roundtrip",
    "narrow_const_index",
    "narrow_input",
    "softmax_no_max",
)
REPORT_RULES = ("fp16_risk", "int64_fits_int32")

Hull = Tuple[float, float]
HullFn = Callable[[str], Optional[Hull]]


class PreconditionViolation(ValueError):
    """Concrete inputs lie outside the box a rewritten model relies on."""


@dataclasses.dataclass
class Rewrite:
    """One proposed (or applied) rewrite with the proof that justifies it."""

    rule: str
    node: str
    op_type: str
    description: str
    proof: Dict[str, Any]
    applies: bool = True  # False: report only, never applied
    unconditional: bool = False  # also provable with every input unbounded
    interface_change: bool = False
    index: int = -1  # position in graph.node (-1 for model-level reports)
    action: Tuple[Any, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "node": self.node,
            "op_type": self.op_type,
            "description": self.description,
            "proof": self.proof,
            "applies": self.applies,
            "unconditional": self.unconditional,
            "interface_change": self.interface_change,
        }


# ------------------------------------------------------------------------------------------
# The C++ passes (range_opt_analyze / range_opt_apply / range_opt_edit / range_opt_stamp)
# ------------------------------------------------------------------------------------------

# proof keys holding floats (non-finite ones cross the pass boundary as "inf"/"-inf"/"nan")
_FLOAT_PROOF_KEYS = ("hull", "kept_hull", "other_hull", "clip")
_RISK_KEYS = ("tensor", "op", "max_abs", "why")


def _num(v: Any) -> Any:
    return float(v) if isinstance(v, str) else v


def _proof_from_json(pairs: List[Any]) -> Dict[str, Any]:
    proof: Dict[str, Any] = {}
    for k, v in pairs:
        if k in _FLOAT_PROOF_KEYS and isinstance(v, list):
            v = [_num(x) for x in v]
        elif k == "risk":
            v = [
                {rk: (_num(e[rk]) if rk == "max_abs" else e[rk]) for rk in _RISK_KEYS}
                for e in v
            ]
        proof[k] = v
    return proof


def _rewrite_from_json(d: Dict[str, Any]) -> Rewrite:
    return Rewrite(
        d["rule"],
        d["node"],
        d["op_type"],
        d["description"],
        _proof_from_json(d["proof"]),
        applies=d["applies"],
        unconditional=d["unconditional"],
        interface_change=d["interface_change"],
        index=d["index"],
        action=tuple(d["action"]),
    )


def _rewrite_to_json(rw: Rewrite) -> Dict[str, Any]:
    """What range_opt_edit / range_opt_stamp read (the proof stays in Python)."""
    return {
        "rule": rw.rule,
        "node": rw.node,
        "op_type": rw.op_type,
        "description": rw.description,
        "applies": rw.applies,
        "unconditional": rw.unconditional,
        "interface_change": rw.interface_change,
        "index": rw.index,
        "action": list(rw.action),
        "proof": [],
    }


def _ranges_json(input_ranges: Optional[Dict[str, Tuple]]) -> str:
    """Explicit ranges, in order, as ``[[name, lo, hi], ...]`` (non-finite values as strings)."""
    if not input_ranges:
        return ""
    return json.dumps(
        [
            [k, _interval._json_bound(lo), _interval._json_bound(hi)]
            for k, (lo, hi) in input_ranges.items()
        ]
    )


def _pass_options(
    input_ranges: Optional[Dict[str, Tuple]],
    rules: Optional[Sequence[str]],
    allow_interface_change: bool,
    margin: float,
    check_unconditional: bool,
    input_shapes: Optional[Dict[str, Sequence[Any]]],
) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "input_ranges": _ranges_json(input_ranges),
        "allow_interface_change": bool(allow_interface_change),
        "margin": float(margin),
        "check_unconditional": bool(check_unconditional),
    }
    if rules is not None:
        opts["rules"] = list(rules)
    if input_shapes:
        opts["input_shapes"] = json.dumps(
            {k: [_interval._spec_json(s) for s in v] for k, v in input_shapes.items()}
        )
    return opts


def _check_rules(rules: Optional[Sequence[str]]) -> None:
    want = set(rules) if rules is not None else set(ALL_RULES) | set(REPORT_RULES)
    unknown = want - set(ALL_RULES) - set(REPORT_RULES)
    if unknown:
        raise ValueError(f"unknown rule(s): {sorted(unknown)}")


def _result_hulls(res: "_interval.IntervalResult") -> str:
    """``analyze(result=...)``: the hull of every tensor of a precomputed result."""
    out: Dict[str, Any] = {}
    for name in list(res.intervals) + list(res.ranged):
        try:
            lo, hi = res.hull(name)
        except Exception:
            out[name] = None
            continue
        if math.isnan(lo) or math.isnan(hi):
            out[name] = None
        else:
            out[name] = [
                _interval._json_number(lo),
                _interval._json_number(hi),
                name in res.intervals and name not in res.ranged,
            ]
    return json.dumps(out)


def _merged_ranges(
    model: onnx.ModelProto, input_ranges: Optional[Dict[str, Tuple]]
) -> Dict[str, Tuple[Any, Any]]:
    merged: Dict[str, Tuple[Any, Any]] = dict(_ranges.get_ranges(model))
    for k, (lo, hi) in (input_ranges or {}).items():
        merged[k] = (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
    inputs = {i.name for i in model.graph.input}
    return {k: v for k, v in merged.items() if k in inputs}


def _tight_hulls(
    model: onnx.ModelProto,
    ranges: Dict[str, Tuple[Any, Any]],
    names: Sequence[str],
    max_nodes: int,
) -> Dict[str, Hull]:
    """CROWN hulls for ``names`` (small models only); empty on any failure."""
    if not names or len(model.graph.node) > max_nodes:
        return {}
    try:
        from . import crown as _crown

        b = _crown.bounds(model, ranges, output=list(names), method="crown")
        return {
            n: (float(np.min(t.lo)), float(np.max(t.hi)))
            for n, t in b.items()
            if np.all(np.isfinite(t.lo)) and np.all(np.isfinite(t.hi))
        }
    except Exception:
        return {}


def analyze(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    rules: Optional[Sequence[str]] = None,
    engine: str = "interval",
    allow_interface_change: bool = False,
    margin: float = 0.0,
    max_crown_nodes: int = 80,
    result: Optional["_interval.IntervalResult"] = None,
    check_unconditional: bool = True,
    input_shapes: Optional[Dict[str, Sequence[Any]]] = None,
    max_crown_elements: int = 4096,
) -> List[Rewrite]:
    """Find the rewrites the declared ranges justify, each with its proof. Changes nothing.

    :param input_ranges: ``{input: (lo, hi)}``, merged over the model's ``onnxsim.range.*``
        annotations. Inputs without a range stay unbounded (so only unconditional rewrites can
        be proved through them).
    :param rules: subset of :data:`ALL_RULES` (default: all) plus the report-only
        :data:`REPORT_RULES`.
    :param engine: ``"interval"`` or ``"crown"``. ``"crown"`` re-tries the rules the intervals could
        not decide with CROWN bounds of the operands (models of at most ``max_crown_nodes`` nodes).
    :param allow_interface_change: allow ``narrow_input`` to be marked applicable.
    :param margin: demand this absolute gap between a proven bound and the threshold it must clear
        (guards against float32 rounding at the edge of a range).
    :param check_unconditional: also analyse with every input unbounded to mark rewrites that need no
        precondition (doubles the analysis cost; without it nothing is marked unconditional except the
        constant-index narrowing).
    :param input_shapes: ``{input: [dim, ...]}`` forwarded to :func:`onnxsim.interval.propagate`; pin a
        dynamic batch dimension (``{"x": [1, 3, 224, 224]}``) to get per-element intervals instead of
        a value hull.
    :param max_crown_elements: ``engine="crown"`` only asks CROWN about operands with at most this
        many elements (its coefficient matrices are dense).

    The analysis is the C++ ``range_opt_analyze`` pass (``onnxsim/ported_range_opt.cpp``); CROWN
    (``engine="crown"``, :mod:`onnxsim.crown`) runs here and hands its hulls back to the pass.
    """
    if engine not in ("interval", "crown"):
        raise ValueError('engine must be "interval" or "crown"')
    _check_rules(rules)
    opts = _pass_options(
        input_ranges,
        rules,
        allow_interface_change,
        margin,
        check_unconditional,
        input_shapes,
    )
    opts["max_crown_elements"] = int(max_crown_elements)
    if result is not None:
        opts["hulls"] = _result_hulls(result)
    info = run_pass("range_opt_analyze", model, **opts).info
    if engine == "crown":
        tight = _tight_hulls(
            model,
            _merged_ranges(model, input_ranges),
            info["crown_operands"],
            max_crown_nodes,
        )
        if tight:
            opts["tight_hulls"] = json.dumps(
                {
                    n: [_interval._json_number(lo), _interval._json_number(hi)]
                    for n, (lo, hi) in tight.items()
                }
            )
            info = run_pass("range_opt_analyze", model, **opts).info
    return [_rewrite_from_json(r) for r in info["rewrites"]]


def _log_entry(rw: Rewrite, applied: bool, pass_no: Optional[int]) -> Dict[str, Any]:
    if applied:
        return dict(rw.as_dict(), applied=True, pass_no=pass_no)
    return dict(rw.as_dict(), applied=False)


def apply(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    rules: Optional[Sequence[str]] = None,
    engine: str = "interval",
    allow_interface_change: bool = False,
    margin: float = 0.0,
    max_passes: int = 4,
    input_shapes: Optional[Dict[str, Sequence[Any]]] = None,
    check_unconditional: bool = True,
) -> Tuple[onnx.ModelProto, List[Dict[str, Any]]]:
    """Apply the rewrites the declared ranges justify and return ``(new_model, log)``.

    Explicit opt-in: raises ``ValueError`` when neither ``input_ranges`` nor the model's
    ``onnxsim.range.*`` annotations give any range. The new model's ``metadata_props`` carry the
    box it relies on (``onnxsim.precondition.range.<input>``) and the log (``onnxsim.range_opt.log``);
    ``log`` lists the applied rewrites with their proofs. Report-only findings (``fp16_risk``,
    ``int64_fits_int32``) appear in the log with ``applied: false``. See :func:`analyze` for arguments.

    The rewriting is the C++ ``range_opt_apply`` pass; with ``engine="crown"`` this function drives
    the passes (``range_opt_analyze`` with CROWN hulls, ``range_opt_edit``, ``range_opt_stamp``).
    """
    if engine not in ("interval", "crown"):
        raise ValueError('engine must be "interval" or "crown"')
    _check_rules(rules)
    if engine == "interval":
        opts = _pass_options(
            input_ranges,
            rules,
            allow_interface_change,
            margin,
            check_unconditional,
            input_shapes,
        )
        res = run_pass("range_opt_apply", model, max_passes=int(max_passes), **opts)
        assert res.model is not None
        log = []
        for d in res.info["log"]:
            rw = _rewrite_from_json(d)
            log.append(_log_entry(rw, d["applied"], d.get("pass_no")))
        return res.model, log
    merged = _merged_ranges(model, input_ranges)
    if not merged:
        raise ValueError(
            "range_opt.apply needs at least one input range (input_ranges=... or an onnxsim.range.* "
            "annotation): every rewrite it makes is valid only inside a declared box"
        )
    current = model
    log = []
    reports: List[Dict[str, Any]] = []
    for pass_no in range(max_passes):
        props = analyze(
            current,
            merged,
            rules=rules,
            engine=engine,
            allow_interface_change=allow_interface_change,
            margin=margin,
            input_shapes=input_shapes,
            check_unconditional=check_unconditional,
        )
        if pass_no == 0:
            reports = [_log_entry(r, False, None) for r in props if not r.applies]
        todo = [r for r in props if r.applies and r.action]
        if not todo:
            break
        res = run_pass(
            "range_opt_edit",
            current,
            rewrites=json.dumps([_rewrite_to_json(r) for r in todo]),
        )
        assert res.model is not None
        done = [todo[k] for k in res.info["done"]]
        for rw in done:
            log.append(_log_entry(rw, True, pass_no))
        current = res.model
        if not done:
            break
    stamped = run_pass(
        "range_opt_stamp",
        current,
        input_ranges=_ranges_json(merged),
        log=json.dumps(
            [
                {
                    k: entry[k]
                    for k in (
                        "rule",
                        "node",
                        "op_type",
                        "description",
                        "unconditional",
                        "interface_change",
                    )
                }
                for entry in log
            ]
        ),
    ).model
    assert stamped is not None
    return stamped, log + reports


# ------------------------------------------------------------------------------------------
# Deployment guard
# ------------------------------------------------------------------------------------------


def preconditions(model: onnx.ModelProto) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """The input boxes a model produced by :func:`apply` relies on (empty if it needs none)."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for p in model.metadata_props:
        if p.key.startswith(PRECONDITION_PREFIX):
            d = json.loads(p.value)
            lo = -math.inf if d.get("min") is None else d["min"]
            hi = math.inf if d.get("max") is None else d["max"]
            out[p.key[len(PRECONDITION_PREFIX) :]] = (
                np.asarray(lo, dtype=np.float64),
                np.asarray(hi, dtype=np.float64),
            )
    return out


def check_precondition(
    model: onnx.ModelProto,
    inputs: Dict[str, np.ndarray],
    raise_on_violation: bool = True,
) -> List[str]:
    """Check concrete ``inputs`` against the box ``model`` relies on.

    Returns one message per violated input; raises :class:`PreconditionViolation` instead if
    ``raise_on_violation``. A model that relies on no box (every rewrite unconditional) never violates.
    """
    problems = []
    for name, (lo, hi) in preconditions(model).items():
        if name not in inputs:
            continue
        v = np.asarray(inputs[name], dtype=np.float64)
        below = v < np.broadcast_to(lo, v.shape)
        above = v > np.broadcast_to(hi, v.shape)
        if below.any() or above.any():
            problems.append(
                f"input {name!r}: observed [{np.nanmin(v):.6g}, {np.nanmax(v):.6g}] leaves the declared "
                f"box [{np.min(lo):.6g}, {np.max(hi):.6g}] the rewrites rely on "
                f"({int(below.sum() + above.sum())} of {v.size} elements)"
            )
    if problems and raise_on_violation:
        raise PreconditionViolation("; ".join(problems))
    return problems


# ------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------


def _parse_range(spec: str) -> Tuple[str, Optional[float], Optional[float]]:
    name, _, rest = spec.rpartition("=")
    if not name or "," not in rest:
        raise argparse.ArgumentTypeError(f"expected NAME=LO,HI, got {spec!r}")
    lo, hi = rest.split(",", 1)
    cv = lambda s: None if s.strip().lower() in ("none", "") else float(s)  # noqa: E731
    return name, cv(lo), cv(hi)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m onnxsim.range_opt",
        description="Range-driven simplification: analyze (default) or --apply. Opt-in; every rewrite "
        "is valid only inside the declared --range box, which is recorded in the output model.",
    )
    ap.add_argument("model")
    ap.add_argument(
        "--range", action="append", default=[], type=_parse_range, metavar="NAME=LO,HI"
    )
    ap.add_argument(
        "--apply", action="store_true", help="write the rewritten model (needs -o)"
    )
    ap.add_argument("-o", "--output")
    ap.add_argument("--rules", help="comma-separated rule names")
    ap.add_argument("--engine", choices=("interval", "crown"), default="interval")
    ap.add_argument("--allow-interface-change", action="store_true")
    ap.add_argument("--margin", type=float, default=0.0)
    args = ap.parse_args(argv)
    model = onnx.load(args.model)
    rng = {
        n: (-math.inf if lo is None else lo, math.inf if hi is None else hi)
        for n, lo, hi in args.range
    }
    rules = args.rules.split(",") if args.rules else None
    if args.apply:
        if not args.output:
            ap.error("--apply needs -o/--output")
        new, log = apply(
            model,
            rng,
            rules=rules,
            engine=args.engine,
            allow_interface_change=args.allow_interface_change,
            margin=args.margin,
        )
        onnx.save(new, args.output)
        for entry in log:
            flag = "applied" if entry["applied"] else "report "
            cond = (
                "informational"
                if not entry["applied"]
                else ("unconditional" if entry["unconditional"] else "needs box")
            )
            print(
                f"[{flag}] {entry['rule']:<20} {entry['node']}: {entry['description']} ({cond})"
            )
        print(
            f"wrote {args.output}: {sum(1 for entry in log if entry['applied'])} rewrite(s)"
        )
        return 0
    for rw in analyze(
        model,
        rng,
        rules=rules,
        engine=args.engine,
        allow_interface_change=args.allow_interface_change,
        margin=args.margin,
    ):
        flag = "apply " if rw.applies else "report"
        cond = (
            "informational"
            if not rw.applies
            else ("unconditional" if rw.unconditional else "needs box")
        )
        print(f"[{flag}] {rw.rule:<20} {rw.node}: {rw.description} ({cond})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
