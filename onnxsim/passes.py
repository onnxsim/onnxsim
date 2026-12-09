"""Name-addressed access to every model transform and analysis in onnxsim's C++ core.

The C++ core keeps one registry of its passes (``onnxsim/pass_registry.h``):
quantization (GPTQ, AWQ, SmoothQuant, the GGUF formats, ...), pruning (Wanda,
SparseGPT, ...), legalization rewrites and analyses. Each pass declares the
models it consumes, whether it needs calibration data, and a typed option
schema with defaults. The C ABI (``onnxsim_run_pass``), the Rust crate
(``onnxsim::run_pass``) and the WebAssembly module (``onnxsim_run_pass``) all
expose the same registry, so a pass name and an options dict written here run
unchanged from any of those bindings.

Most passes also have a dedicated Python function (e.g.
:func:`onnxsim.apply_gptq`) with Python-friendly arguments; this module is the
generic, discoverable route::

    import onnxsim

    for p in onnxsim.list_passes():
        print(p["name"], [o["name"] for o in p["options"]])

    pruned = onnxsim.run_pass("prune_magnitude", model, sparsity=0.5).model
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx

import onnxsim.onnxsim_cpp2py_export as C

__all__ = ["PassResult", "list_passes", "run_pass"]


@dataclass
class PassResult:
    """What :func:`run_pass` returns.

    ``model`` is the transformed model, or ``None`` for an analysis-only pass
    (``returns_model`` false in :func:`list_passes`). ``info`` holds any extra
    structured output, e.g. ``{"changed": True}`` or ``{"names": [...]}``.
    """

    model: Optional[onnx.ModelProto]
    info: Dict[str, Any] = field(default_factory=dict)


def list_passes() -> List[Dict[str, Any]]:
    """The pass catalogue, one dict per pass.

    Keys: ``name``, ``description``, ``category``, ``model_inputs`` (names of
    the models the pass takes, in order), ``needs_calibration``,
    ``needs_executor``, ``returns_model`` and ``options`` -- a list of
    ``{"name", "type", "required", "default", "doc"}`` where ``type`` is one
    of ``bool``, ``int``, ``uint``, ``float``, ``string``, ``string_list``,
    ``int_list``, ``float_list``, ``string_pair_list`` or ``range_map``.
    """
    return json.loads(C._list_passes())


def _jsonable(value: Any) -> Any:
    """Options as plain JSON types: numpy scalars/arrays, tuples, nested."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def run_pass(
    name: str,
    *models: Union[onnx.ModelProto, str],
    calibration_data: Optional[Sequence[Dict[str, np.ndarray]]] = None,
    providers: Optional[Sequence[Any]] = None,
    **options: Any,
) -> PassResult:
    """Run the registered pass ``name``.

    :param models: the pass's input models, in the order of its
        ``model_inputs`` (most passes take one; calibration-guided weight
        adjustment passes such as ``apply_gptq`` take the float model and its
        quantized counterpart). A ``str`` is loaded as a path.
    :param calibration_data: for passes with ``needs_calibration``: samples
        as ``{graph_input_name: array}`` dicts.
    :param providers: ONNX Runtime execution providers for the executor that
        calibration passes run probe sub-models through.
    :param options: the pass's options (see :func:`list_passes`); omitted
        ones take their defaults. Unknown names and type mismatches raise
        ``ValueError``.
    """
    loaded = [
        onnx.load(m, load_external_data=False) if isinstance(m, str) else m
        for m in models
    ]
    calibration_pb = None
    if calibration_data is not None:
        calibration_pb = [
            {
                k: onnx.numpy_helper.from_array(np.asarray(v), k)
                for k, v in batch.items()
            }
            for batch in calibration_data
        ]
    executor = None
    if calibration_pb:
        # Imported lazily: onnx_simplifier imports modules that import this one.
        from onnxsim.onnx_simplifier import _get_model_executor

        executor = _get_model_executor(providers)
    model_bytes, info_json = C._run_pass(
        name,
        [m.SerializeToString() for m in loaded],
        json.dumps(_jsonable(options)),
        calibration_pb,
        executor,
    )
    model = onnx.load_from_string(model_bytes) if model_bytes is not None else None
    return PassResult(model=model, info=json.loads(info_json))


def run_model_pass(
    name: str, *models: Union[onnx.ModelProto, str], **options: Any
) -> Tuple[onnx.ModelProto, Dict[str, Any]]:
    """:func:`run_pass` for a pass that returns a model: ``(model, info)``.

    Raises ``ValueError`` for an analysis-only pass, which returns none."""
    result = run_pass(name, *models, **options)
    if result.model is None:
        raise ValueError(f"pass {name!r} returns no model")
    return result.model, result.info
