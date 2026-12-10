"""Builds a runnable ONNX graph *and* its weights directly from a
HuggingFace Transformers checkpoint directory (``config.json`` +
``*.safetensors``), for the same Llama-family block shape
:mod:`onnxsim.gguf_reconstruct` supports -- RMSNorm, rotary position
embeddings, grouped-query attention, a SwiGLU FFN -- plus Qwen3's per-head
QK-RMSNorm, confirmed against the real ``transformers`` source
(``modeling_qwen3.py``, fetched from the ``huggingface/transformers`` repo
at the time this was written): ``query_states = self.q_norm(self.q_proj(
hidden_states).view(hidden_shape)).transpose(1, 2)`` -- i.e. project, reshape
to per-head vectors, RMSNorm *each head's own* ``head_dim`` slice (not the
whole hidden state), *then* transpose and apply RoPE. Same for
``key_states``/``k_norm``. Qwen3 also decouples ``head_dim`` from
``hidden_size // num_attention_heads`` -- confirmed for real against a
`Qwen/Qwen3-0.6B` checkpoint (``hidden_size=1024``,
``num_attention_heads=16`` would imply 64, but the checkpoint's own
``config.json`` sets ``head_dim=128``) -- so ``head_dim`` is read from the
config with that fallback, never computed unconditionally.

Complements :mod:`onnxsim.gguf_reconstruct`: same graph-building approach
(construct the topology from declared hyperparameters, then attach the
checkpoint's own tensors as initializers), applied to the source format
most LLM checkpoints actually ship as -- a raw HuggingFace directory --
rather than requiring a GGUF conversion first. Uses the same op-building
scheme as that module's helpers (``_Builder``, ``_linear``, ``_rmsnorm``,
``_apply_rope``, ...), so both builders produce structurally identical
graphs for the same architecture family.

The graph construction itself lives in C++ (``onnxsim/ported_reconstruct.cpp``,
registered as the ``reconstruct_hf_llama_family`` pass, so the C API, Rust and
WASM bindings reach it too): this module reads ``config.json`` and indexes the
safetensors files, hands the pass the config plus a data-less manifest of the
checkpoint's tensors, and then reads exactly the tensors the built graph
declares into its initializers.

Supported ``config.json`` ``"model_type"``: ``"llama"``, ``"mistral"``,
``"qwen2"``, ``"qwen3"``. Same "known architecture template, fail clearly
otherwise" philosophy as :mod:`onnxsim.gguf_reconstruct` -- see that
module's docstring for why. No MoE support (unlike that module's Mixtral
path): HF's per-expert tensor layout (``mlp.experts.{i}.gate_proj.weight``,
one initializer per expert) differs from GGUF's fused-expert tensors
``_moe_ffn`` expects (one tensor stacking every expert), and adapting that
function to the HF layout hasn't been done here -- ``num_local_experts``/
``num_experts`` present in the config raises :class:`UnsupportedArchitectureError`.

Reads ``*.safetensors`` with a small self-contained parser (the format: an
8-byte little-endian header-length prefix, a JSON header describing each
tensor's dtype/shape/byte-offset, then the raw tensor data) -- no
``safetensors`` package dependency, matching how
:mod:`onnxsim.gguf_reconstruct` parses GGUF's own binary format directly
rather than depending on a ``gguf`` package. Handles both a single
``model.safetensors`` and a sharded checkpoint (``model.safetensors.index.
json`` + ``model-NNNNN-of-MMMMM.safetensors``), reading only the bytes for
tensors this graph actually declares, not the whole checkpoint into memory
at once.

Scope note on shapes, same as :mod:`onnxsim.gguf_reconstruct`:
``batch_size``/``seq_len`` are concrete, caller-chosen static dimensions,
not dynamic axes, and there is no KV-cache-aware incremental-decode graph
here -- a single-shape prefill-style forward pass only.

Precision note, confirmed for real against `Qwen/Qwen3-0.6B` (stored as
BF16 end to end, ~1.5GB) and `HuggingFaceTB/SmolLM2-135M` (BF16, real
30-layer/49152-vocab checkpoint): **BF16 weights are upcast to FLOAT32 in
the stored initializer bytes themselves**, not via a graph-level ``Cast``
node. This went through three iterations, in order, each ruled out by a
real, confirmed failure -- not a style preference:

1. Upcast the *stored initializer bytes* (BF16 -> FLOAT32) on read, no
   extra graph node. Necessary at all: the op-building helpers reused from
   ``gguf_reconstruct`` (``_rmsnorm``, ``_apply_rope``, the causal
   mask/``inv_sqrt_d`` constants, ...) build every constant as FLOAT32, so
   a *preserved*-BF16 weight reaching one of those ops is a mixed-dtype
   node onnxruntime rejects outright (``Type Error: ... (Add) bound to
   different types (tensor(bfloat16) and tensor(float))``).
2. But upcasting the stored bytes roughly doubles the model's total size --
   confirmed to matter: `Qwen/Qwen3-0.6B`'s real ~1.5GB BF16 checkpoint
   upcasts to ~3.0GB, over protobuf's ~2.1GB (``2**31 - 1``)
   single-message serialization limit, and ``onnx.checker.check_model``/
   ``model.SerializeToString()`` failed outright (``EncodeError: Failed to
   serialize proto``). So this was switched to keeping the initializer at
   the checkpoint's own compact BF16 size and inserting a graph-level
   ``Cast`` node to FLOAT32 at first use instead -- same fix for the
   mixed-dtype problem, none of the size blowup.
3. **That Cast-node approach was never actually exercised against a real
   `pulsar2 build` until `build_from_hf_checkpoint()` existed to do so --
   and it turns out to be fundamentally broken there, at any size**:
   confirmed by isolating a bare ``Cast<to=FLOAT>`` on a BFLOAT16
   initializer down to a standalone 4-element graph -- a real
   `pulsar2 build` still crashes during its own frontend constant-folding
   pass (``Exception: op name: ..., Cast, pyrun failed.``), regardless of
   tensor size (bisected 4 through 49152 rows, all fail identically). So
   the initializer-byte upcast from step 1 is back, accepting the size
   cost -- confirmed safe in practice for real small/edge-sized checkpoints
   (`SmolLM2-135M`'s ~269MB BF16 upcasts to ~538MB, well under the
   protobuf limit); a checkpoint large enough that upcasting alone would
   still exceed ~2.1GB (there is no longer a smaller alternative -- the
   Cast-node path is not an option) needs external-data ONNX storage
   (``onnx.save(..., save_as_external_data=True)``) from the caller, not
   handled inside this module.
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnx.numpy_helper

from onnxsim.gguf_reconstruct import UnsupportedArchitectureError
from onnxsim.passes import run_pass

_SAFETENSORS_DTYPE_TO_ONNX: Dict[str, Tuple[int, np.dtype]] = {
    "F64": (onnx.TensorProto.DOUBLE, np.dtype("<f8")),
    "F32": (onnx.TensorProto.FLOAT, np.dtype("<f4")),
    "F16": (onnx.TensorProto.FLOAT16, np.dtype("<f2")),
    "I64": (onnx.TensorProto.INT64, np.dtype("<i8")),
    "I32": (onnx.TensorProto.INT32, np.dtype("<i4")),
    "I16": (onnx.TensorProto.INT16, np.dtype("<i2")),
    "I8": (onnx.TensorProto.INT8, np.dtype("i1")),
    "U8": (onnx.TensorProto.UINT8, np.dtype("u1")),
    "BOOL": (onnx.TensorProto.BOOL, np.dtype("?")),
    # BF16 has no native numpy dtype, and (confirmed real, see this
    # module's docstring) a graph-level Cast from BF16 crashes real
    # pulsar2 build regardless of tensor size -- so it's upcast to
    # FLOAT32 directly in the stored bytes on read instead. See
    # _read_tensor.
}

_SUPPORTED_MODEL_TYPES = frozenset({"llama", "mistral", "qwen2", "qwen3"})


class _SafetensorsEntry:
    __slots__ = ("file_path", "dtype", "shape", "start", "end")

    def __init__(
        self, file_path: str, dtype: str, shape: List[int], start: int, end: int
    ):
        self.file_path = file_path
        self.dtype = dtype
        self.shape = shape
        self.start = start
        self.end = end


def _read_safetensors_header(path: str) -> Dict[str, dict]:
    """The JSON header of one ``.safetensors`` file: ``{tensor_name: {"dtype":
    str, "shape": [int, ...], "data_offsets": [start, end]}}`` (plus a
    ``"__metadata__"`` entry this ignores) -- no tensor byte data read."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header


def _index_safetensors_checkpoint(hf_dir: str) -> Dict[str, _SafetensorsEntry]:
    """Map every tensor name in `hf_dir` to the file/byte-range holding it,
    across either a single ``model.safetensors`` or a sharded checkpoint
    (``model.safetensors.index.json`` + ``model-NNNNN-of-MMMMM.safetensors``).
    Data offsets in a safetensors header are relative to the *end of the
    header itself* within that file, so each entry's ``start``/``end`` here
    are already adjusted to be absolute file offsets.
    """
    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        file_names = sorted(set(weight_map.values()))
    else:
        single = os.path.join(hf_dir, "model.safetensors")
        if not os.path.exists(single):
            raise FileNotFoundError(
                f"no model.safetensors or model.safetensors.index.json under {hf_dir!r}"
            )
        file_names = ["model.safetensors"]
        weight_map = None

    entries: Dict[str, _SafetensorsEntry] = {}
    for file_name in file_names:
        file_path = os.path.join(hf_dir, file_name)
        with open(file_path, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
        header_end = 8 + header_len
        header = _read_safetensors_header(file_path)
        for name, info in header.items():
            if weight_map is not None and weight_map.get(name) != file_name:
                continue
            start, end = info["data_offsets"]
            entries[name] = _SafetensorsEntry(
                file_path,
                info["dtype"],
                info["shape"],
                header_end + start,
                header_end + end,
            )
    return entries


def _read_tensor(entry: _SafetensorsEntry, name: str) -> onnx.TensorProto:
    """Read one tensor's raw bytes and wrap them as an ONNX initializer.

    BF16 is upcast to FLOAT32 directly in the returned initializer's bytes
    (not preserved at its native size with a graph-level Cast) -- see this
    module's docstring for why: a real `pulsar2 build` cannot execute a
    BF16->FLOAT32 Cast at all, confirmed regardless of tensor size, so
    there is no smaller alternative left for that consumer. Every other
    supported dtype keeps its own size (already FLOAT32, or a dtype
    ``declare()`` casts via a normal graph node that real hardware
    compiles fine).
    """
    with open(entry.file_path, "rb") as f:
        f.seek(entry.start)
        raw = f.read(entry.end - entry.start)
    if entry.dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(entry.shape)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
        return onnx.numpy_helper.from_array(arr, name=name)
    if entry.dtype not in _SAFETENSORS_DTYPE_TO_ONNX:
        raise UnsupportedArchitectureError(
            f"tensor {name!r} has safetensors dtype {entry.dtype!r}, which "
            "this reconstructor cannot decode (supported: F64/F32/F16/BF16/"
            "I64/I32/I16/I8/U8/BOOL)"
        )
    onnx_dtype, np_dtype = _SAFETENSORS_DTYPE_TO_ONNX[entry.dtype]
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(entry.shape)
    # safetensors is always little-endian on disk, so np_dtype above is
    # explicitly "<..." regardless of host order -- correct for *decoding*
    # `raw` (frombuffer reinterprets those bytes as little-endian
    # regardless of host order), but on a big-endian host the resulting
    # array's own dtype object stays tagged "<..." too, and
    # onnx.numpy_helper.from_array's dtype->TensorProto lookup only
    # recognizes a *native*-order dtype (np.dtype("f4") is "<f4" on a
    # little-endian host, so this was never visible there) -- confirmed via
    # this module's own big-endian CI. astype() to the platform's native
    # byte order both fixes that lookup and -- unlike a bare view/reinterpret
    # -- correctly byte-swaps the underlying bytes so the decoded values
    # themselves are unchanged (a single-byte dtype like I8/U8/BOOL has no
    # byte order to normalize, so this is a harmless no-op copy for those).
    arr = arr.astype(arr.dtype.newbyteorder("="))
    return onnx.numpy_helper.from_array(arr, name=name)


def read_hf_config(hf_dir: str) -> dict:
    """``config.json`` from a HuggingFace checkpoint directory, as a plain
    dict -- no ``transformers`` dependency, this is just JSON."""
    with open(os.path.join(hf_dir, "config.json")) as f:
        return json.load(f)


def _weights_manifest(entries: Dict[str, _SafetensorsEntry]) -> onnx.ModelProto:
    """The checkpoint's tensors as data-less initializers (name, dims and the
    dtype :func:`_read_tensor` decodes to) of an otherwise empty model -- the
    ``weights`` input of the C++ reconstruct passes, which only need each
    tensor's presence, shape and dtype to build the graph. A dtype
    :func:`_read_tensor` cannot decode is marked ``UNDEFINED`` with the
    safetensors dtype in ``doc_string``, so the pass raises the same error
    if (and only if) the graph needs that tensor."""
    model = onnx.ModelProto()
    graph = model.graph
    for name, entry in entries.items():
        t = graph.initializer.add()
        t.name = name
        t.dims.extend(int(d) for d in entry.shape)
        if entry.dtype == "BF16":
            t.data_type = onnx.TensorProto.FLOAT
        elif entry.dtype in _SAFETENSORS_DTYPE_TO_ONNX:
            t.data_type = _SAFETENSORS_DTYPE_TO_ONNX[entry.dtype][0]
        else:
            t.data_type = onnx.TensorProto.UNDEFINED
            t.doc_string = entry.dtype
    return model


def _run_reconstruct_pass(
    pass_name: str,
    config: dict,
    entries: Dict[str, _SafetensorsEntry],
    **options: Any,
) -> onnx.ModelProto:
    """Run one of the C++ reconstruct passes (onnxsim/ported_reconstruct.cpp)
    on the manifest of `entries`, then hydrate the weights the built graph
    declared (the pass's ``info["weights"]``) from the checkpoint -- reading
    only those tensors' bytes, as the original pure-Python builders did."""
    try:
        result = run_pass(
            pass_name, _weights_manifest(entries), config=json.dumps(config), **options
        )
    except RuntimeError as e:
        # The C++ side throws onnxsim::UnsupportedArchitectureError (a
        # std::runtime_error) for exactly the cases this family raises
        # UnsupportedArchitectureError for.
        raise UnsupportedArchitectureError(str(e)) from None
    model = result.model
    assert model is not None
    by_name = {t.name: t for t in model.graph.initializer}
    for name in result.info["weights"]:
        by_name[name].CopyFrom(_read_tensor(entries[name], name))
    return model


def _reconstruct_llama_family_hf(
    config: dict, entries: Dict[str, _SafetensorsEntry], batch_size: int, seq_len: int
) -> onnx.GraphProto:
    """The Llama-family graph for `config`, hydrated from `entries` --
    built by the C++ ``reconstruct_hf_llama_family`` pass."""
    return _run_reconstruct_pass(
        "reconstruct_hf_llama_family",
        config,
        entries,
        batch_size=batch_size,
        seq_len=seq_len,
    ).graph


def reconstruct_hf_graph(
    hf_dir: str, batch_size: int = 1, seq_len: int = 8
) -> onnx.ModelProto:
    """Build a runnable ONNX graph -- structure *and* weights -- directly
    from a HuggingFace checkpoint directory, for a recognized architecture
    (``model_type`` "llama", "mistral", "qwen2", or "qwen3" -- see this
    module's docstring).

    :param hf_dir: path to the checkpoint directory (containing
            ``config.json`` and either ``model.safetensors`` or
            ``model.safetensors.index.json`` + shards)
    :param batch_size: static batch dimension baked into the returned
            graph's input/output shapes (not a dynamic axis -- see this
            module's docstring's scope note)
    :param seq_len: static sequence-length dimension, likewise baked in
    :returns: the constructed, hydrated model (inputs ``input_ids``/
            ``position_ids``, both ``int64[batch_size, seq_len]``; output
            ``logits``, ``float32[batch_size, seq_len, vocab_size]``)
    :raises UnsupportedArchitectureError: if ``model_type`` is not one this
            builder has a template for, a required tensor is missing, or
            the checkpoint is MoE
    """
    config = read_hf_config(hf_dir)
    model_type = config.get("model_type")
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise UnsupportedArchitectureError(
            f"model_type={model_type!r} has no graph template here -- "
            f"supported: {sorted(_SUPPORTED_MODEL_TYPES)}"
        )
    entries = _index_safetensors_checkpoint(hf_dir)
    return _run_reconstruct_pass(
        "reconstruct_hf_llama_family",
        config,
        entries,
        batch_size=batch_size,
        seq_len=seq_len,
    )
