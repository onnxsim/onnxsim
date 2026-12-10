"""Zonotope (affine-arithmetic) analysis of ONNX models, and certified bounds on
``original(x) - simplified(x)``.

Why this exists. ``onnxsim.interval`` and CROWN-style bound propagation treat the two
branches of a product graph ``orig(x) - simplified(x)`` independently, so the
relaxation of a ``Relu`` in one branch cannot cancel against the same ``Relu`` in the
other: Conv -> BatchNorm -> Relu came out at 23.6 and MatMul -> Add -> Relu -> MatMul
-> Add at 51.4 for rewrites that are exact. A *zonotope* keeps every value as an affine
form over shared noise symbols,

    x_i = c_i + sum_j G[j, i] * eps_j,      eps_j in [-1, 1],

so structure the two models share cancels exactly (``x - x`` is the zero form, two
identical branches stay identical) and only genuinely different structure costs
precision. This is the abstract domain of DeepZ (Singh et al., "Fast and Effective
Robustness Certification", NeurIPS 2018).

Soundness argument (what each piece guarantees, and where it is not rigorous):

* Affine ops (Gemm / MatMul / Conv / BatchNormalization / Add / Sub / Mul by a
  constant / shape ops / averaging) map a zonotope to the exact image zonotope: the
  generator matrix goes through the same linear map as the centre, so no precision is
  lost and no new symbols are needed.
* ``Relu``: with concretised bounds ``[l, u]`` of a neuron, ``l >= 0`` and ``u <= 0``
  are exact. For ``l < 0 < u`` the DeepZ parallelogram is used:
  ``lam*x <= relu(x) <= lam*x - lam*l`` with ``lam = u/(u-l)``, so
  ``relu(x) = lam*x + mu + mu*eps_new`` with ``mu = -lam*l/2`` and a fresh symbol.
* ``Sigmoid`` / ``Tanh``: the derivative is unimodal and peaks at 0, so its minimum on
  ``[l, u]`` is at an endpoint. With ``lam = min(f'(l), f'(u))`` the function
  ``f(x) - lam*x`` is non-decreasing on ``[l, u]``, hence lies in
  ``[f(l) - lam*l, f(u) - lam*u]``; that band is covered by a fresh symbol.
* An op with no rule here is enclosed by an *interval* box from ``onnxsim.interval``
  (fresh symbol per element: sound, but all correlation through that op is lost and a
  ``precision lost at <op>`` note is recorded). If even that is unbounded, the tensor is
  ``Top`` (unbounded) and so is everything computed from it -- never a wrong bound.
* Symbol-count guard: once a tensor has more than ``max_symbols`` generators, the
  smallest ones are replaced by one fresh *diagonal* symbol per element whose coefficient
  is ``sum |g_j|`` over the dropped generators. ``sum g_j eps_j`` lies in
  ``[-sum|g_j|, sum|g_j|]`` elementwise, so the replacement encloses it; it only loses
  correlation with other tensors.
* Arithmetic is float64 with a small relative widening in :meth:`Zonotope.bounds`
  (default ``1e-9``). That is not directed rounding; it is several orders of magnitude
  above the float64 rounding of networks of this size. The bounds describe the
  *real-number* function; evaluating the model in float32 can exceed them by float32
  rounding (about 1e-6 relative per op), which callers should budget for (the default
  ``slack`` in the test-suite soundness check is ``1e-4``).

* Box part (opt-in, ``box_inputs`` / ``box_fresh``): a tensor may carry, besides its dense
  generators, a per-element radius ``r``:

      x_i = c_i + sum_j G[j, i] * eps_j + e_i,      |e_i| <= r_i, every e_i independent.

  This is a *superset* of the zonotope the same noise would generate as one symbol per element
  (a box contains it), so it is sound; it costs ``O(tensor size)`` instead of
  ``O(k * tensor size)``. Linear maps push ``r`` through ``|W|`` (``|a*e| <= |a|*r``; sums of
  independent boxes add radii, including a box added to itself, which is looser but sound),
  and the ``lam >= 0`` slope of a ``Relu`` / ``Sigmoid`` / ``Tanh`` relaxation scales it by
  ``lam``. What a box gives up: *cancellation*. Two paths carrying the same box noise to one
  element are treated as independent (residual ``Add``), and a box that two models both
  contain does not cancel in their difference. So only noise that exists in ONE model --
  quantizer rounding noise, the relaxation error of the second model's paired nonlinearities --
  should be boxed; anything shared between the models must stay a dense symbol.
  A *single* symbol shared across the elements of a channel or tensor would be UNSOUND for
  independent per-element errors, and is not offered.

Scope: generators are stored densely per tensor (``k x tensor size``), so this targets
small windows and models; the box part is what lets conv windows grow beyond that (see
``docs/zonotope-box-noise.md`` for measured scaling and the remaining bottleneck). Integrating this into
``onnxsim.certify`` for nonlinear windows is planned; it is deliberately standalone for
now.

Implementation: the propagation runs in C++ (``onnxsim/ported_zonotope.cpp``, the
``zonotope_propagate`` / ``zonotope_bound_difference`` passes of :func:`onnxsim.run_pass`),
so every binding (C API, Rust, WebAssembly) reaches it. :func:`propagate` returns each
zonotope tensor concretised (:class:`ZonotopeBounds`: centre and radius); the small numpy
algebra below (:class:`Zonotope`, ``_add``, ``_scale``, ``_relu``, ...) is kept for callers
that build zonotopes by hand.
"""

import dataclasses
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
from onnx import numpy_helper

from . import ranges as _ranges
from .interval import _json_bound
from .passes import run_pass

DEFAULT_MAX_SYMBOLS = 16384
_REL_SLACK = 1e-9


class _Space:
    """Allocator of globally unique noise-symbol ids, shared by every model in a run."""

    def __init__(self) -> None:
        self.next = 0

    def fresh(self, n: int) -> np.ndarray:
        ids = np.arange(self.next, self.next + n, dtype=np.int64)
        self.next += n
        return ids


class Zonotope:
    """Affine form ``c + sum_j G[j] * eps_j + e`` per tensor element.

    ``eps_j in [-1, 1]``; ``c`` has the tensor's shape; ``G`` has shape ``(k,) + c.shape`` and
    ``ids`` (sorted, length ``k``) names the global symbol of each generator row. ``r`` is the
    optional *box part* (see the module docstring): ``None`` (no box) or a non-negative array
    of the tensor's shape with ``|e_i| <= r_i``, the ``e_i`` independent of everything else.
    """

    __slots__ = ("c", "ids", "G", "r")

    def __init__(
        self,
        c: np.ndarray,
        ids: np.ndarray,
        G: np.ndarray,
        r: Optional[np.ndarray] = None,
    ) -> None:
        self.c = np.asarray(c, dtype=np.float64)
        self.ids = np.asarray(ids, dtype=np.int64)
        self.G = np.asarray(G, dtype=np.float64).reshape(
            (len(self.ids),) + self.c.shape
        )
        if r is not None:
            r = np.broadcast_to(np.asarray(r, dtype=np.float64), self.c.shape)
            if not np.any(r > 0):
                r = None  # an all-zero box is no box: keeps results identical to the dense path
            elif np.any(r < 0) or np.any(np.isnan(r)):
                raise ValueError("box radius must be non-negative")
        self.r = r

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.c.shape

    @property
    def size(self) -> int:
        return int(self.c.size)

    @classmethod
    def constant(cls, c: np.ndarray) -> "Zonotope":
        c = np.asarray(c, dtype=np.float64)
        return cls(c, np.zeros(0, np.int64), np.zeros((0,) + c.shape))

    def box(self) -> np.ndarray:
        """The box radius as an array (zeros when there is none)."""
        return np.zeros(self.c.shape) if self.r is None else self.r

    def radius(self) -> np.ndarray:
        rad = (
            np.zeros_like(self.c) if len(self.ids) == 0 else np.abs(self.G).sum(axis=0)
        )
        return rad if self.r is None else rad + self.r

    def bounds(self, rel_slack: float = _REL_SLACK) -> Tuple[np.ndarray, np.ndarray]:
        """Concretise to an elementwise box ``(lo, hi)`` (widened by ``rel_slack``)."""
        r = self.radius()
        pad = rel_slack * (np.abs(self.c) + r)
        return self.c - r - pad, self.c + r + pad


class ZonotopeBounds:
    """A propagated tensor's zonotope, concretised: centre ``c`` and radius ``rad``.

    ``rad`` is :meth:`Zonotope.radius` of the tensor's zonotope (``sum_j |G[j]|`` plus the box
    part), so :meth:`bounds` is exactly :meth:`Zonotope.bounds` for any ``rel_slack``.
    ``num_symbols`` is its generator count and ``box`` whether it has a box part. This is what
    :func:`propagate` returns for a zonotope tensor: the generators themselves stay in C++.
    """

    __slots__ = ("c", "rad", "num_symbols", "box")

    def __init__(
        self, c: np.ndarray, rad: np.ndarray, num_symbols: int = 0, box: bool = False
    ) -> None:
        self.c = np.asarray(c, dtype=np.float64)
        self.rad = np.asarray(rad, dtype=np.float64)
        self.num_symbols = int(num_symbols)
        self.box = bool(box)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.c.shape

    @property
    def size(self) -> int:
        return int(self.c.size)

    def radius(self) -> np.ndarray:
        return self.rad

    def bounds(self, rel_slack: float = _REL_SLACK) -> Tuple[np.ndarray, np.ndarray]:
        """Elementwise box ``(lo, hi)`` (widened by ``rel_slack``), as :meth:`Zonotope.bounds`."""
        pad = rel_slack * (np.abs(self.c) + self.rad)
        return self.c - self.rad - pad, self.c + self.rad + pad


class _Top:
    """An unbounded tensor (shape may be unknown). Anything computed from it is Top."""

    def __init__(self, shape: Optional[Tuple[int, ...]] = None) -> None:
        self.shape = shape


Value = Union[np.ndarray, Zonotope, ZonotopeBounds, _Top]


# --------------------------------------------------------------------------
# Zonotope algebra
# --------------------------------------------------------------------------


def _lift(g: np.ndarray, ndim: int) -> np.ndarray:
    """Give generators ``(k, *S)`` the rank of an ``ndim``-dimensional tensor (broadcast-ready)."""
    return g.reshape((g.shape[0],) + (1,) * (ndim - (g.ndim - 1)) + g.shape[1:])


def _union(a: Zonotope, b: Zonotope) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.union1d(a.ids, b.ids)

    def place(z: Zonotope) -> np.ndarray:
        out = np.zeros((len(ids),) + z.c.shape)
        if len(z.ids):
            out[np.searchsorted(ids, z.ids)] = z.G
        return out

    return ids, place(a), place(b)


def _add(a: Zonotope, b: Zonotope, sign: float = 1.0) -> Zonotope:
    ids, ga, gb = _union(a, b)
    nd = max(a.c.ndim, b.c.ndim)
    c = a.c + sign * b.c
    g = _lift(ga, nd) + sign * _lift(gb, nd)
    r = None
    if a.r is not None or b.r is not None:
        # independent boxes add, whatever the sign: |e_a +- e_b| <= r_a + r_b
        r = np.broadcast_to(a.box(), c.shape) + np.broadcast_to(b.box(), c.shape)
    return Zonotope(c, ids, np.broadcast_to(g, (len(ids),) + c.shape), r)


def _scale(z: Zonotope, k: np.ndarray) -> Zonotope:
    """Elementwise multiply by a constant array ``k`` (broadcasting)."""
    k = np.asarray(k, dtype=np.float64)
    c = z.c * k
    g = _lift(z.G, c.ndim) * k
    r = None if z.r is None else z.r * np.abs(k)
    return Zonotope(c, z.ids, np.broadcast_to(g, (len(z.ids),) + c.shape), r)


def _new_symbols(space: _Space, radius: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fresh diagonal symbols, one per element with a positive ``radius``."""
    flat = radius.reshape(-1)
    idx = np.flatnonzero(flat > 0)
    ids = space.fresh(len(idx))
    g = np.zeros((len(idx), flat.size))
    g[np.arange(len(idx)), idx] = flat[idx]
    return ids, g.reshape((len(idx),) + radius.shape)


def _with_new(
    z: Zonotope,
    c: np.ndarray,
    g: np.ndarray,
    new_radius: np.ndarray,
    space: _Space,
    r: Optional[np.ndarray] = None,
    box: bool = False,
) -> Zonotope:
    """``z``'s symbols plus an independent per-element error of radius ``new_radius``.

    Dense (default): one fresh diagonal symbol per element, ``k x size`` floats. ``box=True``:
    the error is added to the box part instead, ``O(size)``. Sound either way (the box contains
    the symbols' zonotope); the box only gives up cancellation with other tensors that would
    contain the *same* new symbol, which is why only errors that live in one model use it.
    ``r`` is the box part carried over from the operand.
    """
    if box:
        extra = np.asarray(new_radius, dtype=np.float64)
        return Zonotope(c, z.ids, g, extra if r is None else r + extra)
    ids_n, g_n = _new_symbols(space, new_radius)
    return Zonotope(c, np.concatenate([z.ids, ids_n]), np.concatenate([g, g_n]), r)


def _relu(z: Zonotope, space: _Space, box: bool = False) -> Zonotope:
    lo, hi = z.bounds()
    pos, neg = lo >= 0, hi <= 0
    unstable = ~(pos | neg)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(pos, 1.0, np.where(neg, 0.0, hi / (hi - lo)))
    mu = np.where(unstable, -lam * lo / 2.0, 0.0)
    # lam in [0, 1]: the operand's box part scales by lam
    r = None if z.r is None else lam * z.r
    return _with_new(z, lam * z.c + mu, _lift(z.G, z.c.ndim) * lam, mu, space, r, box)


def _box_zonotope(
    lo: np.ndarray, hi: np.ndarray, space: _Space, box: bool = False
) -> Zonotope:
    """The interval ``[lo, hi]`` as a zonotope: dense diagonal symbols, or (``box``) a box part."""
    c, r = (lo + hi) / 2.0, (hi - lo) / 2.0
    if box:
        return Zonotope(c, np.zeros(0, np.int64), np.zeros((0,) + c.shape), r)
    ids, g = _new_symbols(space, r)
    return Zonotope(c, ids, g)


# --------------------------------------------------------------------------
# Public API (the C++ passes)
# --------------------------------------------------------------------------


def _with_ranges(
    model: onnx.ModelProto, input_ranges: Optional[Dict[str, Tuple]]
) -> onnx.ModelProto:
    """``model`` with explicit ``input_ranges`` appended as range annotations.

    The C++ passes read the model's ``onnxsim.range.*`` annotations (the last one of a name
    wins, as in :func:`onnxsim.ranges.get_ranges`), so explicit ranges -- arrays included --
    travel as annotations after the model's own.
    """
    if not input_ranges:
        return model
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for k, (lo, hi) in input_ranges.items():
        entry = m.metadata_props.add()
        entry.key = _ranges.KEY_PREFIX + k
        entry.value = json.dumps({"min": _json_bound(lo), "max": _json_bound(hi)})
    return m


def _options(
    max_symbols: int,
    box_inputs: Optional[Sequence[str]],
    box_fresh: Optional[bool],
) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "max_symbols": int(max_symbols),
        "box_inputs": [str(p) for p in (box_inputs or ())],
    }
    if box_fresh is not None:
        opts["box_fresh"] = bool(box_fresh)
    return opts


@dataclasses.dataclass
class ZonotopeResult:
    """Per-tensor abstract values of one model (see :func:`propagate`)."""

    tensors: Dict[str, Value]
    notes: List[str]
    # largest symbol count / dense generator size / box part seen (cost diagnostics)
    stats: Dict[str, int] = dataclasses.field(default_factory=dict)

    def bounds(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Elementwise ``(lo, hi)`` enclosing ``name`` for every input in the box."""
        v = self.tensors[name]
        if isinstance(v, (Zonotope, ZonotopeBounds)):
            return v.bounds()
        if isinstance(v, _Top):
            shape = v.shape if v.shape is not None else ()
            return np.full(shape, -np.inf), np.full(shape, np.inf)
        a = np.asarray(v, dtype=np.float64)
        return a, a


def propagate(
    model: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    max_symbols: int = DEFAULT_MAX_SYMBOLS,
    box_inputs: Optional[Sequence[str]] = None,
    box_fresh: Optional[bool] = None,
) -> ZonotopeResult:
    """Propagate the input box through ``model`` as zonotopes.

    :param input_ranges: ``{input: (lo, hi)}`` (scalars or arrays broadcastable to the input
        shape), merged over the model's own ``onnxsim.range.*`` annotations. Every graph input
        needs a finite, static-shape range, else ``ValueError``.
    :param max_symbols: generator cap per tensor before the sound consolidation step.
    :param box_inputs: graph-input names, or ``fnmatch`` patterns such as ``"__qnoise_*"``,
        whose elements are carried as independent per-element radii (the *box part*) instead
        of one dense noise symbol each. Sound; loses cancellation between paths that carry the
        same element's noise, so use it for noise that exists once (see the module docstring).
    :param box_fresh: put the error of every Relu / Sigmoid / Tanh relaxation and interval
        fallback into the box part too, instead of one dense fresh symbol per element.
        ``None`` (default) means ``bool(box_inputs)``.
    """
    res = run_pass(
        "zonotope_propagate",
        _with_ranges(model, input_ranges),
        **_options(max_symbols, box_inputs, box_fresh),
    )
    assert res.model is not None
    packed = {t.name: t for t in res.model.graph.initializer}
    inits = {t.name: t for t in model.graph.initializer}
    tensors: Dict[str, Value] = {}
    for name, kind, meta in res.info["tensors"]:
        if kind == "zono":
            tensors[name] = ZonotopeBounds(
                numpy_helper.to_array(packed["c:" + name]),
                numpy_helper.to_array(packed["rad:" + name]),
                meta["symbols"],
                meta["box"],
            )
        elif kind == "top":
            tensors[name] = _Top(None if meta is None else tuple(meta))
        elif kind == "init":
            tensors[name] = numpy_helper.to_array(inits[name])
        else:
            tensors[name] = numpy_helper.to_array(packed["pt:" + name])
    return ZonotopeResult(tensors, list(res.info["notes"]), dict(res.info["stats"]))


@dataclasses.dataclass
class DifferenceBound:
    """Certified bound on ``|orig - simplified|`` over the input box, per output."""

    max_abs: Dict[str, np.ndarray]  # elementwise upper bound on |orig - simplified|
    ref_min_abs: Dict[str, np.ndarray]  # elementwise lower bound on |simplified|
    notes: List[str]
    # cost diagnostics of the run (per model: ``orig`` / ``simplified`` -> counters)
    stats: Dict[str, Dict[str, int]] = dataclasses.field(default_factory=dict)

    @property
    def worst(self) -> float:
        """Largest per-element bound over all outputs (``inf`` if any is unbounded)."""
        if not self.max_abs:
            return 0.0
        return float(
            max(np.max(v) if np.size(v) else 0.0 for v in self.max_abs.values())
        )

    @property
    def bounded(self) -> bool:
        return bool(np.isfinite(self.worst))

    def within(self, atol: float = 1e-5, rtol: float = 1e-4) -> bool:
        """Sound check that ``|orig - simplified| <= atol + rtol * |simplified|`` everywhere.

        Sufficient condition used: ``max|diff| <= atol + rtol * min|simplified|`` where
        ``min|simplified|`` is a lower bound of ``|simplified|`` over the box (zero whenever the
        output's range contains 0). Conservative: it can say ``False`` for an equivalent pair,
        never ``True`` for a pair that differs by more than the tolerance.
        """
        for name, d in self.max_abs.items():
            if not np.all(np.isfinite(d)):
                return False
            if not np.all(d <= atol + rtol * self.ref_min_abs[name]):
                return False
        return True


def _bound_difference(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    max_symbols: int = DEFAULT_MAX_SYMBOLS,
    box_inputs: Optional[Sequence[str]] = None,
    box_fresh: Optional[bool] = None,
    pair: bool = True,
    box_fresh_orig: bool = False,
) -> DifferenceBound:
    """:func:`bound_difference` with two analysis knobs.

    ``pair=False`` relaxes the second model's nonlinearities independently instead of pairing
    them with the first model's (what the pairing buys, measured); ``box_fresh_orig=True`` also
    boxes the FIRST model's fresh symbols (an experiment: it gives up the cancellation the
    pairing relies on).
    """
    in_a = {i.name for i in orig.graph.input} - {t.name for t in orig.graph.initializer}
    in_b = {i.name for i in simplified.graph.input} - {
        t.name for t in simplified.graph.initializer
    }
    if in_a != in_b:
        raise ValueError(f"graph inputs differ: {sorted(in_a)} vs {sorted(in_b)}")
    if [o.name for o in orig.graph.output] != [o.name for o in simplified.graph.output]:
        raise ValueError("graph outputs differ")
    res = run_pass(
        "zonotope_bound_difference",
        _with_ranges(orig, input_ranges),
        simplified,
        pair=bool(pair),
        box_fresh_orig=bool(box_fresh_orig),
        **_options(max_symbols, box_inputs, box_fresh),
    )
    assert res.model is not None
    packed = {t.name: t for t in res.model.graph.initializer}
    max_abs: Dict[str, np.ndarray] = {}
    ref_min: Dict[str, np.ndarray] = {}
    for o in res.info["outputs"]:
        max_abs[o] = numpy_helper.to_array(packed["max_abs:" + o])
        ref_min[o] = numpy_helper.to_array(packed["ref_min:" + o])
    stats = res.info.get("stats") or {}
    return DifferenceBound(
        max_abs,
        ref_min,
        list(res.info["notes"]),
        {k: dict(v) for k, v in stats.items()},
    )


def bound_difference(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    max_symbols: int = DEFAULT_MAX_SYMBOLS,
    box_inputs: Optional[Sequence[str]] = None,
    box_fresh: Optional[bool] = None,
) -> DifferenceBound:
    """Certified per-output bound on ``|orig(x) - simplified(x)|`` for ``x`` in the input box.

    Both models are evaluated on the *same* input zonotope (shared noise symbols) and their
    outputs subtracted, so everything the two share cancels. An unbounded or unsupported
    situation yields ``inf`` for the affected outputs and a note -- never a NaN or a bound that
    is too small. Inputs and outputs must have the same names in both models.

    ``box_inputs`` / ``box_fresh`` switch on the cheaper *box part* (module docstring):

    * ``box_inputs``: graph inputs (names or ``fnmatch`` patterns) carried as per-element radii
      rather than dense symbols. Use for noise that only ONE model reads (quantizer rounding
      noise): a box that both models contain does not cancel in the difference, so a real
      input read by both should NOT be listed (sound, but you lose the cancellation).
    * ``box_fresh`` (default ``bool(box_inputs)``): applies to the SECOND model only -- its
      relaxation errors and fallbacks go into the box part. The first model's fresh symbols
      stay dense on purpose: the second model's values are built from them
      (``out_b = out_a - ...``), and the difference cancels them only if they are tracked.
    """
    return _bound_difference(
        orig, simplified, input_ranges, max_symbols, box_inputs, box_fresh
    )


def proves_equal(
    orig: onnx.ModelProto,
    simplified: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    max_symbols: int = DEFAULT_MAX_SYMBOLS,
    box_inputs: Optional[Sequence[str]] = None,
    box_fresh: Optional[bool] = None,
) -> bool:
    """True only if ``|orig - simplified| <= atol + rtol*|simplified|`` is *proved* over the box.

    See :meth:`DifferenceBound.within` for exactly what is checked. ``False`` means "not proved",
    not "different".
    """
    return bound_difference(
        orig, simplified, input_ranges, max_symbols, box_inputs, box_fresh
    ).within(atol, rtol)
