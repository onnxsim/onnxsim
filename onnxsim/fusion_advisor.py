# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Advisory layer: which fusions are worth doing, judged by memory traffic.

The fusion passes under ``onnxsim/passes`` fire on structural pattern match
alone. This module asks the per-kernel traffic model (``onnxsim.model_info``)
whether a candidate fusion would remove any memory traffic at all. It is
advisory: nothing here changes a pass or the default simplification, and no
pass calls it yet.

Each candidate reports ``bytes_saved``: the bytes of intermediate tensors that
the fused kernel would neither write nor re-read. A tensor that is written once
and read once by its consumer saves ``size * 2``. When the tensor must still be
materialized for another consumer (or is a graph output) only the re-read is
avoided, so the saving is ``size``.

The analysis is the ``fusion_candidates`` C++ pass of the pass registry
(``onnxsim/ported_fusion.cpp``, a port of this module and of the default-flag
kernel traffic model); this module rebuilds its dataclasses.
"""

import dataclasses
import json
from typing import Any, Dict, List, Optional, Tuple

import onnx

from onnxsim.model_info import Macs, _is_symbolic, _poly_to_metric
from onnxsim.passes import PassResult

__all__ = ["FusionCandidate", "fusion_candidates", "should_fuse"]


@dataclasses.dataclass(frozen=True)
class FusionCandidate:
    """One fusion the kernel model could apply.

    ``kind`` is ``"elementwise_chain"``, ``"residual_add_norm"``,
    ``"masked_softmax"`` or ``"gridsample_fusion"`` (a GridSample's saving over
     its decomposition, see :func:`fusion_candidates`). ``node_names`` and
    ``op_types`` list the member nodes in graph order (names may be empty for unnamed nodes). ``tensors`` are the
    tensors whose traffic the fusion removes. ``bytes_saved`` is an ``int``, a
    symbolic ``sympy`` expression when a dimension is a ``dim_param``, or
    ``None`` when a shape or element size is unknown.
    """

    kind: str
    node_names: Tuple[str, ...]
    op_types: Tuple[str, ...]
    tensors: Tuple[str, ...]
    bytes_saved: Optional[Macs]


def _run_pass(name: str, model: onnx.ModelProto, **options: Any) -> PassResult:
    """:func:`onnxsim.run_pass` with the process's model executor attached.

    The ``gridsample_fusion`` saving decomposes a GridSample with
    ``onnxsim.simplify``, whose constant folding runs through the executor.
    """
    from onnxsim import onnxsim_cpp2py_export as C
    from onnxsim.onnx_simplifier import _get_model_executor

    model_bytes, info_json = C._run_pass(
        name,
        [model.SerializeToString()],
        json.dumps(options),
        None,
        _get_model_executor(),
    )
    out = onnx.load_from_string(model_bytes) if model_bytes is not None else None
    return PassResult(model=out, info=json.loads(info_json))


def _candidate(entry: Dict[str, Any]) -> FusionCandidate:
    saved = entry["bytes_saved"]
    return FusionCandidate(
        kind=entry["kind"],
        node_names=tuple(entry["node_names"]),
        op_types=tuple(entry["op_types"]),
        tensors=tuple(entry["tensors"]),
        bytes_saved=None if saved is None else _poly_to_metric(saved),
    )


def fusion_candidates(
    model: onnx.ModelProto, attention_tiled: bool = True
) -> List[FusionCandidate]:
    """Fusion candidates in ``model``, with the bytes each one would save.

    The graph is shape-inferred exactly as the kernel model infers it, so sizes
    agree with ``kernel_traffic_breakdown``. ``attention_tiled`` is accepted for
    signature parity with that function; the three candidate kinds never touch
    an attention score matrix, so it does not change any result.

    A ``gridsample_fusion`` saving is what keeping the fused op avoids moving:
    the traffic of the node decomposed on its own (in a one-node model with
    the same static float32 shapes, by ``onnxsim.simplify`` with
    ``rewrite_gridsample_to_gather``) minus the GridSample's own. It is not
    reported when a shape or dtype is unknown or symbolic, or when the pass
    declines to decompose the node.

    Runs the ``fusion_candidates`` C++ pass (``onnxsim.run_pass``).
    """
    res = _run_pass("fusion_candidates", model, attention_tiled=bool(attention_tiled))
    return [_candidate(c) for c in res.info["candidates"]]


def should_fuse(
    candidate: FusionCandidate, min_bytes_saved: int = 4096
) -> Optional[bool]:
    """Whether fusing ``candidate`` saves enough traffic to be worth doing.

    Returns True when ``bytes_saved >= min_bytes_saved``, False below it, and
    None (undecided) when the saving is symbolic or unknown: a formula in a
    ``dim_param`` has no single value to compare, and guessing one would make
    the gate look more precise than it is.

    Why a floor at all: a kernel has a fixed launch and scheduling cost, a few
    microseconds on a GPU, that does not shrink with its data. Moving 4 KiB at
    about 1 TB/s takes about 4 ns, so removing a few KiB of traffic is lost in
    that floor. Bandwidth only sets the kernel time once the tensors are large.
    The 4096-byte default is a conservative starting point, not a measured
    crossover, and should be tuned per target. The gate counts traffic only; a
    fusion also removes a launch, which this gate does not credit.
    """
    value = candidate.bytes_saved
    if value is None or _is_symbolic(value):
        return None
    return int(value) >= min_bytes_saved
