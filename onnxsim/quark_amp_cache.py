"""The sensitivity-cache key of AMD Quark's AutoMixprecision, reproduced.

Quark (``quark.onnx.algorithm.mprecision.sensitivity_analyzer``) writes its
sensitivity ranking as JSON ``{"version", "cache_key", "results"}`` and reads
it back only when ``cache_key`` equals the SHA-256 of

* every node of its *quantized baseline model* -- ``name|op_type|inputs|outputs``,
  sorted by ``(name, op_type)``,
* the candidate op types (sorted),
* the target ``QLayerConfig`` (s) as ``to_dict()`` JSON,
* ``include_layers`` and ``exclude_layers`` (sorted).

To read a cache Quark wrote -- or write one Quark reads -- onnxsim has to
compute that digest for *its* baseline, so :func:`quark_named_nodes` renames
the tensors and nodes of an onnxsim integer-QDQ baseline the way Quark's
quantizer names them (``<t>_QuantizeLinear`` / ``<t>_DequantizeLinear`` pairs
around the original tensor names, ``<w>_quantized`` ... for folded constants,
the scale / zero point initializers named after the tensor that owns them).
Baselines built by :mod:`onnxsim.quark_fakequant_graph` already use Quark's
names. Graph shapes outside what the probes covered may still rename
differently; a key that does not match is then treated as a stale cache, which
is the safe direction.

The renaming and the digest run in C++ (the ``quark_amp_named_nodes`` and
``quark_amp_cache_key`` passes of ``onnxsim/ported_quark_calib.cpp``; the key
is the same SHA-256 over the same UTF-8 text); the ``QLayerConfig.to_dict``
rendering of ``quark_compat`` objects stays here.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import onnx

from onnxsim.passes import run_pass

#: onnxsim dtype -> the ``data_type`` Quark's ``QTensorConfig.to_dict`` shows
_DATA_TYPE = {
    "int8": "Int8",
    "uint8": "UInt8",
    "int16": "Int16",
    "uint16": "UInt16",
    "int32": "Int32",
    "uint32": "UInt32",
    "float16": "Float16",
    "bfloat16": "BFloat16",
    "bfp16": "BFP16",
    "mx4": "MX4",
    "mx6": "MX6",
    "mx9": "MX9",
    "mxfp4_e2m1": "MXFP4E2M1",
    "mxfp6_e3m2": "MXFP6E3M2",
    "mxfp6_e2m3": "MXFP6E2M3",
    "mxfp8_e5m2": "MXFP8E5M2",
    "mxfp8_e4m3": "MXFP8E4M3",
    "mxint8": "MXInt8",
}
_CALIB = {
    "minmax": "MinMax",
    "minmax_mean": "MinMax",
    "percentile": "Percentile",
    "quark_percentile": "Percentile",
    "entropy": "Entropy",
    "quark_entropy": "Entropy",
    "distribution": "Distribution",
    "quark_distribution": "Distribution",
    "layerwise_percentile": "LayerwisePercentile",
    "quark_layerwise_percentile": "LayerwisePercentile",
    "minmse_pof2": "MinMSE",
}


def spec_dict(spec: Any) -> Dict[str, Any]:
    """Quark's ``QTensorConfig.to_dict()`` for a ``quark_compat`` spec."""
    calib = str(spec.calibration_method).split(":")[0]
    return {
        "symmetric": bool(spec.symmetric),
        "scale_type": "ScaleType.PowerOf2" if spec.pof2 else "ScaleType.Float32",
        "calibration_method": "CalibMethod." + _CALIB.get(calib, "MinMax"),
        "quant_granularity": "QuantGranularity.Tensor",
        "data_type": _DATA_TYPE[spec.dtype],
    }


def layer_config_dict(cfg: Any) -> Dict[str, Any]:
    """Quark's ``QLayerConfig.to_dict()`` (set fields only, under the names
    the config was spelled with)."""
    out: Dict[str, Any] = {}
    spelled_activation = getattr(cfg, "_activation_spelled", True)
    for field, spec in (
        ("input_tensors", None if spelled_activation else cfg.input_tensors),
        ("activation", cfg.activation if spelled_activation else None),
        ("weight", cfg.weight),
        ("bias", cfg.bias),
        ("output_tensors", cfg.output_tensors),
    ):
        if spec is not None:
            out[field] = spec_dict(spec)
    return out


def target_config_repr(target: Any) -> str:
    """The ``target_layer_config`` part of Quark's key: a ``QLayerConfig``, a
    list of them, or ``{QLayerConfig: [node names]}``."""
    if isinstance(target, list):
        return json.dumps([layer_config_dict(c) for c in target], sort_keys=True)
    if isinstance(target, dict):
        return json.dumps(
            {
                json.dumps(layer_config_dict(k), sort_keys=True): v
                for k, v in target.items()
            },
            sort_keys=True,
        )
    return json.dumps(layer_config_dict(target), sort_keys=True)


def cache_key(
    nodes: Iterable[Tuple[str, str, Sequence[str], Sequence[str]]],
    target_op_types: Sequence[str],
    config_repr: str,
    include_layers: Sequence[str] = (),
    exclude_layers: Sequence[str] = (),
) -> str:
    """Quark's ``compute_cache_key`` over ``(name, op_type, inputs, outputs)``
    node tuples."""
    nodes_json = json.dumps(
        [[name, op, list(ins), list(outs)] for name, op, ins, outs in nodes]
    )
    return run_pass(
        "quark_amp_cache_key",
        nodes_json=nodes_json,
        target_op_types=list(target_op_types),
        target_config_repr=config_repr,
        include_layers=list(include_layers),
        exclude_layers=list(exclude_layers),
    ).info["key"]


def _nodes(info: Dict[str, Any]) -> List[Tuple[str, str, List[str], List[str]]]:
    return [(n, op, list(ins), list(outs)) for n, op, ins, outs in info["nodes"]]


def quark_named_nodes(
    model: onnx.ModelProto,
) -> List[Tuple[str, str, List[str], List[str]]]:
    """``(name, op_type, inputs, outputs)`` of every node of ``model`` with
    Quark's quantizer naming (see the module docstring). A model that is
    already Quark-named (float / block baselines) comes back unchanged."""
    return _nodes(run_pass("quark_amp_named_nodes", model).info)


def quark_cache_key(
    model: onnx.ModelProto,
    target: Any,
    target_op_types: Sequence[str],
    include_layers: Sequence[str] = (),
    exclude_layers: Sequence[str] = (),
) -> str:
    """Quark's cache key of ``model`` (an onnxsim baseline) for a
    ``target_layer_config`` of ``quark_compat`` objects."""
    return run_pass(
        "quark_amp_named_nodes",
        model,
        target_config_repr=target_config_repr(target),
        target_op_types=list(target_op_types),
        include_layers=list(include_layers),
        exclude_layers=list(exclude_layers),
    ).info["key"]


__all__: Any = [
    "cache_key",
    "layer_config_dict",
    "quark_cache_key",
    "quark_named_nodes",
    "spec_dict",
    "target_config_repr",
]
