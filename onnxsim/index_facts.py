"""Index-in-range facts for Gather, GatherElements and Slice.

Each fact is a claim about one node, proved over the input box given to
:func:`onnxsim.interval.propagate`:

* ``in_range``: every index the node can see lies in ``[-n, n-1]`` for the axis it
  indexes, so the node is valid for every input in the box.
* ``out_of_range``: every index lies outside that window, so every input in the box
  makes the node invalid. Only claimed for a fixed axis size, since a dynamic size may
  make the index valid.
* ``unknown``: neither holds. The index enclosure straddles the window, the index or
  the axis has no interval, or the index is unbounded.

For a dynamic axis size the lower bound is used: an index inside ``[-lo, lo-1]`` is
valid for every size at least ``lo``.

ONNX clamps Slice's starts and ends, so a Slice fact says whether each start is a valid
index. ``out_of_range`` then means the slice is empty, not that it fails. Only ``starts``
is checked; ``ends`` carries no fact. ``GatherND`` is not covered.

The facts are computed by the C++ ``index_facts`` pass (``onnxsim/ported_shape_cost.cpp``),
reachable from every binding through the pass registry; this module rebuilds its dataclasses.
"""

import dataclasses
import json
from typing import Any, Dict, List, Optional, Tuple

import onnx

from onnxsim import interval as _interval
from onnxsim import shape_ranges as _sr
from onnxsim.passes import run_pass

IN_RANGE = "in_range"
OUT_OF_RANGE = "out_of_range"
UNKNOWN = "unknown"


@dataclasses.dataclass(frozen=True)
class IndexFact:
    node: str  # the node's first output, which names it
    op_type: str
    axis: int
    verdict: str  # IN_RANGE, OUT_OF_RANGE or UNKNOWN
    index_hull: Optional[Tuple[float, float]]
    size: Optional[_sr.Dim]
    detail: str


@dataclasses.dataclass
class IndexFactsReport:
    facts: List[IndexFact]

    @property
    def proved(self) -> bool:
        """Every covered index is in range for every input in the box."""
        return all(f.verdict == IN_RANGE for f in self.facts)


def index_facts(
    model: onnx.ModelProto, input_ranges: Optional[dict] = None
) -> IndexFactsReport:
    """Index facts for every Gather, GatherElements and Slice of ``model``.

    ``input_ranges`` (``{input: (lo, hi)}``, scalars or arrays) are merged over the
    model's own ``onnxsim.range.*`` annotations, as in :func:`onnxsim.interval.propagate`.
    Runs the C++ ``index_facts`` pass (``onnxsim/ported_shape_cost.cpp``).
    """
    options: Dict[str, Any] = {}
    if input_ranges:
        options["input_ranges"] = json.dumps(
            {
                k: {"min": _interval._json_bound(lo), "max": _interval._json_bound(hi)}
                for k, (lo, hi) in input_ranges.items()
            }
        )
    info = run_pass("index_facts", model, **options).info
    return IndexFactsReport([_fact_from_json(f) for f in info["facts"]])


def _fact_from_json(f: Dict[str, Any]) -> IndexFact:
    hull = f["index_hull"]
    size = f["size"]
    return IndexFact(
        node=f["node"],
        op_type=f["op_type"],
        axis=int(f["axis"]),
        verdict=f["verdict"],
        index_hull=None if hull is None else (float(hull[0]), float(hull[1])),
        size=None if size is None else _sr.Dim(int(size[0]), size[1], size[2]),
        detail=f["detail"],
    )
