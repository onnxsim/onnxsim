"""Encodes a simplified ONNX graph as ONNX-Net's ``chain_slim`` text format.

ONNX-Net (Qin et al., arXiv:2510.04938, https://github.com/shiwenqin/ONNX-Net)
turns an ONNX graph into a compact text encoding fed to an LLM-based
architecture-performance predictor. Its own preprocessing runs a model
through onnxsim first (see ``tests/test_onnxnet_integration.py``, which
pins the two structural properties -- no dead scaffolding nodes, and
MatMul+bias-Add collapsed into Gemm -- that make the *simplified* graph a
plain, unbranching chain) before their own encoder ever sees it.

This module is a faithful, line-for-line port of that encoder's two
simplest modes -- ``chain_slim`` (the mode used throughout the paper) and
``chain_slim_base`` (their own ablation baseline) -- from
``src/onnxnet/process/utils.py``'s ``ONNXConverter.get_onnx_infos_chain_slim``
/ ``get_onnx_infos_chain_slim_base`` (fetched from the ``main`` branch,
2026-09-14; there is no tagged release to pin to). The five other modes
that file defines (``chain_slim_param``/``_outshape``/``_input``, the
non-chain ``full``/``slim``/``oponly`` family, and the "template" op-class
abstraction) are not ported -- they follow the same walk with different
fields included, and can be added the same way if a caller needs one.
**Not ported at all**: their ``get_onnx_str`` wrapper's token-counting
(needs a HuggingFace tokenizer) and accuracy lookup (needs an
ONNX-Bench-style accuracy value baked into ``model.metadata_props``) --
both are ONNX-Net's own benchmarking concerns, not part of the text
encoding itself, and pulling in a tokenizer dependency for them would be
out of place here (see the repo's own stance on optional heavy
dependencies).

**Two upstream behaviors preserved deliberately, not "fixed"**, because
the entire point of a port is producing byte-identical output to the
original for whatever downstream (their own predictor, or a compatible
one) expects it:

- Upstream's attribute-to-string helper reads a scalar attribute's value
  off the wrong protobuf field (``AttributeProto.floats``/``.ints``, the
  *list* fields, instead of ``.f``/``.i``, the scalar ones). A scalar
  ``FLOAT``/``INT`` attribute's list field is always empty, so its string
  form is always ``"[]"`` -- which every mode then filters out as "no
  attribute to show". Net effect: a node's *scalar* attributes (Gemm's
  ``alpha``/``beta``/``transA``/``transB``, for instance) never appear in
  the text, no matter their value; only *list*-valued attributes (Conv's
  ``kernel_shape``, say) do. :func:`_attribute_to_str` reproduces this
  exactly, via the same field access.
- ``chain_slim_base`` names every chain-breaking intermediate value the
  literal string ``"Value"`` (no index), while ``chain_slim`` numbers them
  ``Value1``, ``Value2``, ... -- not an oversight to reconcile between the
  two modes, just how the original distinguishes its ablation baseline
  from its main encoding.

The encoder itself (shape inference included) lives in C++
(``onnxsim/ported_graph_misc.cpp``, registered as the ``onnxnet_chain_slim``
pass so every binding reaches it); :func:`chain_slim`/:func:`chain_slim_base`
delegate to it. :func:`_attribute_to_str`/:func:`_format_attrs` stay here as
the readable reference for the attribute rendering it reproduces. As
upstream, a symbolic (``dim_param``) dimension reads as ``"0"`` in a shape
string. One deliberate deviation: where upstream indexes a branch point's
output shape unguarded, a tensor shape inference could not resolve renders as
an empty shape here rather than raising.

See ``tests/test_onnxnet_encoder.py`` for golden-string tests against the
same simplified MLP fixture ``test_onnxnet_integration.py`` builds.
"""

from __future__ import annotations

import onnx

from onnxsim.passes import run_pass


def _attribute_to_str(attr: onnx.AttributeProto) -> str:
    """Upstream's ``attrtype_to_str`` closure, verbatim -- see this module's
    own docstring for why a scalar ``FLOAT``/``INT`` attribute always comes
    out as ``"[]"`` here (reading ``.floats``/``.ints`` instead of
    ``.f``/``.i`` is upstream's own choice, reproduced rather than corrected).
    """
    t = onnx.AttributeProto
    if attr.type == t.FLOAT:
        return str(attr.floats)
    if attr.type == t.FLOATS:
        return str(list(attr.floats)).replace(" ", "")
    if attr.type == t.INT:
        return str(attr.ints)
    if attr.type == t.INTS:
        ints = list(attr.ints)
        # "all entries equal" collapses to that one value, e.g. a symmetric
        # kernel_shape/strides/pads reads as a single int rather than a list.
        if len(set(ints)) == 1:
            return str(ints[0])
        return str(ints).replace(" ", "")
    if attr.type == t.STRING:
        return str(attr.strings)
    if attr.type == t.STRINGS:
        return str(list(attr.strings)).replace(" ", "")
    if attr.type in (t.TENSOR, t.GRAPH, t.SPARSE_TENSOR):
        return "<BLOB>"
    if attr.type in (t.TENSORS, t.GRAPHS, t.SPARSE_TENSORS):
        return "<BLOB,...>"
    if attr.type == t.TYPE_PROTO:
        return "<TYPE>"
    if attr.type == t.TYPE_PROTOS:
        return "<TYPE,...>"
    if attr.type == t.UNDEFINED:
        return "undefined"
    raise ValueError(f"Unknown attribute type: {attr.type}")


def _format_attrs(node: onnx.NodeProto) -> str:
    """``",".join(name=value)`` over every attribute whose string form isn't
    the empty-list sentinel ``"[]"`` -- see this module's own docstring for
    which attributes that filters out.
    """
    return ",".join(
        f"{a.name}={_attribute_to_str(a)}"
        for a in node.attribute
        if _attribute_to_str(a) != "[]"
    )


def chain_slim(model: onnx.ModelProto) -> str:
    """ONNX-Net's primary text encoding -- the one the paper's own predictor
    is trained on. A faithful port of
    ``ONNXConverter.get_onnx_infos_chain_slim``; see this module's own
    docstring for exactly what that means and doesn't mean.

    Best fed a model that has already been through :func:`onnxsim.simplify`:
    a run of dead scaffolding (``Identity``) and un-fused patterns
    (``MatMul``+bias ``Add``) reads as clutter here just as it would to
    ONNX-Net's own preprocessing, which expects the same (see
    ``tests/test_onnxnet_integration.py``). Every node with exactly one
    node-produced input and one output chains onto the previous one as
    ``Op1(...) --> Op2(...) --> ...``; a node that branches (more than one
    node-produced input, e.g. a residual ``Add``, or more than one output)
    ends the current chain and is printed with its own inputs named
    explicitly instead.
    """
    return _encode(model, "chain_slim")


def chain_slim_base(model: onnx.ModelProto) -> str:
    """ONNX-Net's bare-bones ablation baseline: the same chain walk as
    :func:`chain_slim`, but with every attribute, shape and parameter
    reference dropped -- just the sequence of op-type names. A faithful
    port of ``ONNXConverter.get_onnx_infos_chain_slim_base``; see this
    module's own docstring for why every chain-breaking intermediate value
    is named the literal ``"Value"`` here (no index), unlike
    :func:`chain_slim`'s numbered ``Value1``, ``Value2``, ....
    """
    return _encode(model, "chain_slim_base")


def _encode(model: onnx.ModelProto, mode: str) -> str:
    return str(run_pass("onnxnet_chain_slim", model, mode=mode).info["text"])
