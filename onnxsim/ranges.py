"""Expected value ranges for a model's tensors, stored in the model itself.

A range is a promise about *real use*: "this input is an image in [0, 1]",
"this output is a probability". Having it on the model means the same promise
drives the random inputs ``simplify(check_n=...)`` generates, the warning when an
output leaves its range, the input box ``onnxsim.certify`` proves rewrites over,
and the interval analysis in ``onnxsim.interval``.

Storage is **model-level** ``metadata_props``, one entry per tensor::

    onnxsim.range.<tensor name> = {"min": <number | nested list | null>,
                                   "max": <number | nested list | null>}

not per-input/per-output ``ValueInfoProto.metadata_props``: ``simplify`` drops
those (checked), while model-level entries survive. ``null`` means unbounded on
that side. Lists must broadcast to the tensor's shape, so a per-channel range for
an NCHW image is written ``[[[[0.0]], [[0.0]], [[0.0]]]]`` (shape ``[1, 3, 1, 1]``),
which :func:`set_range` builds for you from any numpy array.

Only tensors whose names survive simplification can keep an annotation in
practice -- graph inputs and outputs. Annotating an intermediate tensor works
for the model as written, but ``simplify`` may rename or remove it.

CLI: ``python -m onnxsim.ranges model.onnx --show`` or
``python -m onnxsim.ranges model.onnx --set image=0,1 --set prob=0,1 -o out.onnx``.
"""

import argparse
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import numpy_helper

from .passes import run_pass

KEY_PREFIX = "onnxsim.range."

Bound = Optional[object]  # number, array-like, or None for unbounded
Range = Tuple[np.ndarray, np.ndarray]

# The annotation logic (decoding, validation, the JSON payload) is the C++ ``ranges_*`` passes
# of :func:`onnxsim.run_pass` (onnxsim/ported_numeric_analysis.cpp). Only the model's
# ``metadata_props`` cross the boundary: a carrier model holding nothing else.


def _json_number(v: float) -> Any:
    """A float for JSON; non-finite values as the strings the C++ side parses back."""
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


def _carrier(model: onnx.ModelProto) -> onnx.ModelProto:
    m = onnx.ModelProto()
    m.metadata_props.extend(model.metadata_props)
    return m


def _has_ranges(model: onnx.ModelProto) -> bool:
    return any(p.key.startswith(KEY_PREFIX) for p in model.metadata_props)


def _replace_metadata(model: onnx.ModelProto, res: Any) -> None:
    assert res.model is not None
    del model.metadata_props[:]
    model.metadata_props.extend(res.model.metadata_props)


def set_range(model: onnx.ModelProto, name: str, lo: Bound, hi: Bound) -> None:
    """Annotate tensor ``name`` with ``[lo, hi]`` (``None`` = unbounded), in place."""
    res = run_pass(
        "ranges_set",
        _carrier(model),
        tensor=name,
        min="null" if lo is None else json.dumps(_json_bound(lo)),
        max="null" if hi is None else json.dumps(_json_bound(hi)),
    )
    _replace_metadata(model, res)


def clear_range(model: onnx.ModelProto, name: Optional[str] = None) -> None:
    """Remove the annotation for ``name``, or every range annotation when ``None``."""
    if not _has_ranges(model):
        return
    options: Dict[str, Any] = {} if name is None else {"tensor": name}
    _replace_metadata(model, run_pass("ranges_clear", _carrier(model), **options))


def get_ranges(model: onnx.ModelProto) -> Dict[str, Range]:
    """All annotated ranges as ``{name: (lo, hi)}`` float64 arrays; unbounded sides are +-inf."""
    if not _has_ranges(model):
        return {}
    res = run_pass("ranges_get", _carrier(model))
    assert res.model is not None
    packed = {t.name: t for t in res.model.graph.initializer}
    return {
        name: (
            numpy_helper.to_array(packed["lo:" + name]),
            numpy_helper.to_array(packed["hi:" + name]),
        )
        for name in res.info["names"]
    }


def sample(
    rng_: Range, shape, dtype=np.float32, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Uniform random tensor of ``shape`` inside ``rng_``.

    A side that is infinite is replaced by one unit past the finite side (or
    ``[-1, 1]`` when both are infinite), so the sample is always finite.
    """
    rng = rng or np.random.default_rng()
    lo, hi = (np.broadcast_to(b, shape).astype(np.float64) for b in rng_)
    lo, hi = (
        np.where(np.isfinite(lo), lo, np.where(np.isfinite(hi), hi - 1.0, -1.0)),
        np.where(np.isfinite(hi), hi, np.where(np.isfinite(lo), lo + 1.0, 1.0)),
    )
    return (lo + (hi - lo) * rng.random(shape)).astype(dtype)


def check_outputs(
    ranges: Dict[str, Range],
    outputs: Dict[str, np.ndarray],
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> List[str]:
    """Describe every annotated tensor in ``outputs`` that leaves its range."""
    checked = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in outputs.items()
        if name in ranges and np.issubdtype(np.asarray(value).dtype, np.floating)
    }
    if not checked:
        return []
    annotated = onnx.ModelProto()
    for name in checked:
        lo, hi = ranges[name]
        entry = annotated.metadata_props.add()
        entry.key = KEY_PREFIX + name
        entry.value = json.dumps({"min": _json_bound(lo), "max": _json_bound(hi)})
    values = onnx.ModelProto()
    values.graph.initializer.extend(
        numpy_helper.from_array(v, name) for name, v in checked.items()
    )
    res = run_pass(
        "ranges_check_outputs",
        annotated,
        values,
        rtol=float(rtol),
        atol=float(atol),
    )
    return list(res.info["problems"])


def _parse_set(spec: str):
    name, _, rest = spec.rpartition("=")
    if not name or "," not in rest:
        raise argparse.ArgumentTypeError(
            f"expected NAME=LO,HI (use 'none' for unbounded), got {spec!r}"
        )
    lo, hi = rest.split(",", 1)
    conv = lambda s: None if s.strip().lower() in ("none", "") else float(s)  # noqa: E731
    return name, conv(lo), conv(hi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m onnxsim.ranges", description=__doc__.split("\n\n")[0]
    )
    ap.add_argument("model")
    ap.add_argument("--show", action="store_true", help="print the annotated ranges")
    ap.add_argument(
        "--set", action="append", default=[], type=_parse_set, metavar="NAME=LO,HI"
    )
    ap.add_argument(
        "--clear", action="store_true", help="remove every range annotation first"
    )
    ap.add_argument(
        "-o", "--output", help="write the annotated model here (default: in place)"
    )
    args = ap.parse_args(argv)
    m = onnx.load(args.model)
    if args.clear:
        clear_range(m)
    for name, lo, hi in args.set:
        set_range(m, name, lo, hi)
    if args.set or args.clear:
        onnx.save(m, args.output or args.model)
    if args.show or not (args.set or args.clear):
        for name, (lo, hi) in get_ranges(m).items():
            print(
                f"{name}: [{np.min(lo):g}, {np.max(hi):g}]"
                + ("" if lo.ndim == 0 else " (per-element)")
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
