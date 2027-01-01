"""Make an onnxsim model loadable by tinygrad's ONNX frontend.

tinygrad's ``OnnxRunner`` maps every ``opset_import`` domain onto its own
``Domain`` enum while parsing the model, before any node is looked at. A
domain outside that enum (``ai.onnxsim``, ``com.amd.quark``, a private
exporter's domain, ...) therefore fails the whole load with
``ValueError: 'ai.onnxsim' is not a valid Domain``, even when no node uses it.
The same holds for tinygrad 0.14 and 0.15.

Two things make such a model loadable, and neither changes what it computes:

* local functions are inlined, so their bodies (plain ``ai.onnx`` ops in the
  usual case) take the place of the call nodes, and
* ``opset_import`` entries for domains tinygrad does not know are dropped once
  no node uses them.

A custom-domain node with no inlined body is left alone: tinygrad still
rejects it, with the domain in the message.
"""

from typing import Iterable, Optional

import onnx
from onnx import helper, inliner

# Used when tinygrad is not importable. Matches tinygrad 0.15's ``Domain`` enum.
_FALLBACK_KNOWN_DOMAINS = frozenset(
    {
        "",
        "ai.onnx",
        "ai.onnx.ml",
        "ai.onnx.training",
        "ai.onnx.preview.training",
        "com.microsoft",
        "com.microsoft.nchwc",
        "com.microsoft.experimental",
        "org.pytorch.aten",
        "org.tinygrad",
    }
)


def tinygrad_known_domains() -> frozenset:
    """The ``opset_import`` domains tinygrad's ONNX frontend accepts.

    Read from the installed tinygrad's own ``Domain`` enum, so it follows the
    tinygrad version actually in use; falls back to a fixed set when tinygrad or
    its ONNX frontend is not importable.
    """
    try:
        from tinygrad.nn.onnx import Domain
    except ImportError:
        return _FALLBACK_KNOWN_DOMAINS
    # The empty domain is not an enum member: tinygrad maps it to ai.onnx (``Domain.from_onnx``).
    return frozenset({""} | {domain.value for domain in Domain})


def _graph_domains(graph: onnx.GraphProto) -> set:
    """Every node domain in ``graph``, including those in subgraph attributes."""
    domains = set()
    for node in graph.node:
        domains.add(node.domain)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                domains |= _graph_domains(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    domains |= _graph_domains(sub)
    return domains


def tinygrad_loadable_model(
    model: onnx.ModelProto, known_domains: Optional[Iterable[str]] = None
) -> onnx.ModelProto:
    """Return ``model`` itself when tinygrad can already parse it, else a rewritten copy.

    The rewritten copy has its local functions inlined and the ``opset_import``
    entries for unknown, unused domains removed. ``model`` is not modified.
    ``known_domains`` defaults to :func:`tinygrad_known_domains`.
    """
    known = (
        frozenset(known_domains)
        if known_domains is not None
        else tinygrad_known_domains()
    )
    if all(o.domain in known for o in model.opset_import) and not model.functions:
        return model

    # A function may be written against a newer version of a domain than the graph
    # declares. Once inlined, its body runs under the graph's version, and tinygrad
    # picks each versioned op implementation from that number, so raise it to the
    # highest version any function imports.
    required: dict[str, int] = {}
    for fn in model.functions:
        for o in fn.opset_import:
            required[o.domain] = max(required.get(o.domain, 0), o.version)

    rewritten = onnx.ModelProto()
    rewritten.CopyFrom(model)
    # Raise the versions before inlining: the inliner won't inline a function whose
    # opset disagrees with the model's.
    versions = {o.domain: o.version for o in rewritten.opset_import}
    for domain, version in required.items():
        versions[domain] = max(versions.get(domain, 0), version)
    del rewritten.opset_import[:]
    rewritten.opset_import.extend(
        helper.make_opsetid(domain, version) for domain, version in versions.items()
    )
    if rewritten.functions:
        rewritten = inliner.inline_local_functions(rewritten)
        del rewritten.functions[:]
    used = _graph_domains(rewritten.graph)
    kept = [
        o
        for o in rewritten.opset_import
        if o.domain in known or o.domain == "" or o.domain in used
    ]
    del rewritten.opset_import[:]
    rewritten.opset_import.extend(kept)
    return rewritten
