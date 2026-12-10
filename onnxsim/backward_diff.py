"""Backward (CROWN-style) certified bound on ``|orig(x) - converted(x)|`` over an input box.

Why this exists. ``onnxsim.zonotope.bound_difference`` is tight but carries a dense
``(symbols x tensor size)`` generator array through every layer; the symbol count grows with
``C*H*W`` (one per input element, one per rounding site element, one per unstable Relu), so
memory and conv work grow with the *square* of the image area (a 3-layer 8-channel conv net:
1 s at 8x8, 10 s at 16x16, 110 s and 7 GB at 32x32). A *backward* pass costs about
``(#outputs x graph size)`` and never carries thousands of symbols through the layers, which
is why CROWN scales to real networks; a classifier head has 10-1000 outputs.

The construction (every step is exact algebra or a sound enclosure):

1. **The difference network.** For two graphs that share their real inputs, track for every pair
   of aligned tensors ``(a, b)`` the *difference tensor* ``D = a - b`` explicitly:

   * linear layer with constants ``W_A, W_B`` and biases:
     ``D_out = W_B D_in + (W_A - W_B) a_in + (b_A - b_B)``  (exact; the shared part cancels
     structurally, a layer whose constants are identical contributes nothing);
   * a rounding-noise site ``b_out = b_in + e``: ``D_out = D_in - e``;
   * add / sub / shape ops / average pooling: the same op on the ``D`` inputs;
   * a paired nonlinearity ``f`` (Relu, Clip, Sigmoid, Tanh): by the mean value theorem
     ``f(a) - f(b) = m (a - b)`` with ``m`` inside the range ``[m_lo, m_hi]`` of ``f'`` over the
     union of the two pre-activation ranges, so
     ``D_out = m_mid D_pre + e'``, ``|e'| <= (m_hi - m_lo)/2 * max|D_pre|`` -- *not* two
     independent relaxations. Independent relaxation is what makes a plain product graph
     ``orig - converted`` degenerate to interval-style numbers (23.6 / 51.4 on exact rewrites);
   * anything without a rule (an aligned node of another op type): ``D_out`` is a box from the
     two *independent* intervals of the outputs, ``[lo_A - hi_B, hi_A - lo_B]`` (sound, loses
     correlation, noted).

2. **One CROWN pass.** The float model's own graph (it supplies the activations ``a_in`` the
   ``(W_A - W_B)`` terms read) plus the difference chain form one ONNX graph whose outputs are
   the ``D`` of the model outputs. ``crown.bounds`` bounds them backward; coefficients on shared
   tensors accumulate, so cancellation is automatic and the nonlinearities of the float graph
   only ever see the tiny ``(W_A - W_B)`` coefficients.

Soundness, so the numbers are not over-read:

* Alignment (which tensor of ``converted`` corresponds to which of ``orig``) affects *tightness
  only*. Each identity above holds for any two tensors that really are the inputs of nodes with
  the stated op and constants, and the intervals used for slope ranges and ``max|D_pre|`` are
  enclosures of the actual tensors. A wrong pairing makes ``D`` large, never the bound wrong.
* ``max|D_pre|`` for each pair comes from forward interval propagation *of the difference
  chain* (cheap, structure-aware, and for the first layer exact), intersected with what the two
  independent intervals imply.
* Float64 arithmetic with a small relative widening of every ``e'`` radius (``1e-9``); that is not
  directed rounding. The bounds describe the real-number functions; float32 execution can exceed
  them by float32 rounding (the tests budget ``1e-4`` relative).
* Outputs that cannot be aligned get a sound interval-difference bound and a note.

What it is not: it is *looser* than the zonotope engine where correlation through several layers
matters (backward CROWN relaxes the float graph's own Relu once per neuron), and its cost for a
tensor with ``n`` output elements is ``n`` rows, so a model whose output is a large feature map
costs as much as the zonotope. It is meant for models with few outputs.

Implementation: everything up to the CROWN pass -- the alignment, the difference chain and its
forward intervals, the graph handed to CROWN -- runs in C++ (``onnxsim/ported_zonotope.cpp``,
the ``backward_diff_graph`` pass of :func:`onnxsim.run_pass`); the CROWN pass itself is
:func:`onnxsim.crown.bounds` (numpy, or torch via :mod:`onnxsim._device`).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
from onnx import numpy_helper

from . import crown as _crown
from . import ranges as _ranges
from .passes import run_pass
from .zonotope import DifferenceBound, _with_ranges

_SLACK = 1e-9  # relative widening of every box radius (float64, not directed rounding)
_AUX = "__bd__/"  # prefix of the pass's side-band initializers


def bound_difference(
    orig: onnx.ModelProto,
    converted: onnx.ModelProto,
    input_ranges: Optional[Dict[str, Tuple]] = None,
    outputs: Optional[Union[str, Sequence[str]]] = None,
    method: str = "crown",
    refine: Union[bool, str] = False,
    max_refine_elements: int = 4096,
    device: Optional[str] = None,
    precision: Optional[str] = None,
) -> DifferenceBound:
    """Certified per-output bound on ``|orig(x) - converted(x)|`` by backward propagation.

    Same contract and result type as :func:`onnxsim.zonotope.bound_difference` (``max_abs``,
    ``ref_min_abs``, ``notes``), so it can stand in for it. ``orig`` and ``converted`` must share
    their real inputs and output names; extra inputs of either model (the rounding noise inputs
    ``quant_verify`` adds) need ranges in ``input_ranges``, like every real input.

    :param outputs: restrict to these output names (default: all). The cost grows with the number
        of output *elements*; pass the logits, not a feature map.
    :param method: ``crown`` (default), ``ibp``, or ``alpha`` (needs torch) for the final pass.
    :param refine: tighten intermediate boxes with CROWN first (``True``), never (``False``, the
        default), or ``"auto"`` (only when no tensor of the analysed graph has more than
        ``max_refine_elements``). Default off because it bought almost nothing here: on 3-, 5- and
        8-layer conv classifiers it changed the certified bound by under 1.1% (5.703 vs 5.761,
        239.3 vs 240.6, 3.643e4 vs 3.645e4) and cost 50-80x the time (4.4 s vs 0.08 s, 28.6 s vs 0.37 s).
    :param device: where the backward CROWN pass runs: ``None`` / ``"cpu"`` (numpy float64, the
        default), ``"cuda"`` / ``"cuda:N"`` (a torch accelerator, CUDA or ROCm), ``"torch-cpu"`` or
        ``"auto"``. See :mod:`onnxsim._device`; a requested device that is missing raises.
    :param precision: ``"float64"`` (default) or ``"float32"``. float32 is sound (the rounding error
        of the pass is tracked and added to the bound, :mod:`onnxsim._rigorous_f32`) and a few
        percent looser at most on the nets measured in ``docs/gpu-backend.md``.
    """
    names = [o.name for o in orig.graph.output]
    if names != [o.name for o in converted.graph.output]:
        raise ValueError("graph outputs differ")
    if isinstance(outputs, str):
        outputs = [outputs]
    ranges: Dict[str, Tuple] = dict(_ranges.get_ranges(orig))
    ranges.update(input_ranges or {})
    options: Dict[str, Any] = (
        {} if outputs is None else {"outputs": [str(o) for o in outputs]}
    )
    res = run_pass(
        "backward_diff_graph", _with_ranges(orig, input_ranges), converted, **options
    )
    assert res.model is not None
    model = res.model
    aux: Dict[str, np.ndarray] = {}
    keep: List[onnx.TensorProto] = []
    for t in model.graph.initializer:
        if t.name.startswith(_AUX):
            aux[t.name[len(_AUX) :]] = numpy_helper.to_array(t)
        else:
            keep.append(t)
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    info = res.info
    analysed: List[str] = list(info["outputs"])
    aligned = [(o, ch) for o, ch in info["aligned"]]
    chain_of = dict(aligned)
    # same insertion order as the original: decided outputs first, then the CROWN ones
    max_abs: Dict[str, np.ndarray] = {
        o: aux["max_abs/" + o] for o in analysed if o not in chain_of
    }
    ref_min: Dict[str, np.ndarray] = {o: aux["ref_min/" + o] for o in analysed}
    notes: List[str] = list(info["notes"])
    if info["has_graph"]:
        in_ranges: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        graph_inputs = {i.name for i in model.graph.input}
        for n, r in ranges.items():
            if n in graph_inputs:
                in_ranges[n] = (
                    np.asarray(r[0], dtype=np.float64),
                    np.asarray(r[1], dtype=np.float64),
                )
        for n in info["extra_inputs"]:
            in_ranges[n] = (aux["lo/" + n], aux["hi/" + n])
        do_refine = refine is True
        if refine == "auto":
            do_refine = int(info["max_interval_elements"]) <= max_refine_elements
        res_c = _crown.bounds(
            model,
            in_ranges,
            output=[ch for _, ch in aligned],
            method=method,
            refine=do_refine,
            device=device,
            precision=precision,
        )
        for o, ch in aligned:
            tb = res_c[ch]
            # never looser than the chain's own forward interval
            lo = np.maximum(tb.lo, aux["chain_lo/" + o])
            hi = np.minimum(tb.hi, aux["chain_hi/" + o])
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            max_abs[o] = np.maximum(np.abs(lo), np.abs(hi))
    return DifferenceBound(max_abs, ref_min, notes)
