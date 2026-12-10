"""Builds runnable ONNX graphs *and* their weights directly from a
Qwen3.5-VL-family HuggingFace checkpoint directory (``config.json`` +
``*.safetensors``) -- the vision-language backbone behind
``Qwen/Qwen-Drive-1.0-4B``'s ``vlm_config`` (``model_type: "qwen3_5"``,
``architectures: ["Qwen3_5ForConditionalGeneration"]``).

Same "known architecture template, build from declared hyperparameters,
hydrate with the checkpoint's own tensors" approach as
:mod:`onnxsim.hf_reconstruct`/:mod:`onnxsim.gguf_reconstruct`, and reuses
those modules' safetensors reader and op-building helpers (``_Builder``,
``_linear``, ``_unsqueeze``, ``_slice_last_dim``, ``_rotate_half``)
unchanged. Every architectural detail below was confirmed against the real
``transformers`` source on the ``huggingface/transformers`` ``main`` branch
at the time this was written (not yet in a tagged release):
``src/transformers/models/qwen3_5/modeling_qwen3_5.py``,
``configuration_qwen3_5.py``, and ``src/transformers/vision_utils.py``
(``get_vision_interpolation_indices_and_weights``/``get_vision_position_ids``/
``_interpolation_axis_taps_weights``) -- not guessed from the architecture's
paper/README description.

**Two separate graphs, not one combined graph** -- :func:`reconstruct_qwen3_5_vlm`
returns ``{"vision_encoder": ..., "language_model": ...}``:

- ``vision_encoder``: ``pixel_values`` (pre-flattened patches, see
  :class:`Qwen3_5VisionPatchEmbed`'s own ``.view()`` call) -> ``image_embeds``
  (one row per *merged* spatial-merge-block of ``spatial_merge_size**2``
  patches).
- ``language_model``: ``inputs_embeds`` (already-merged text+image
  embeddings) + ``position_ids`` (the 3-axis M-RoPE ``[3, batch, seq]``
  layout ``Qwen3_5TextModel`` itself takes) -> ``logits``.

Splitting the graph this way -- rather than reproducing the real model's
``masked_scatter``-based merge of image embeddings into the text embedding
sequence as ONNX ops -- sidesteps the one piece of this architecture that is
genuinely data-dependent (*where* the image tokens sit in ``input_ids`` is
not known until the actual prompt is fixed): every other graph in this
module's family already commits to a caller-chosen static ``batch_size``/
``seq_len`` (see :mod:`onnxsim.hf_reconstruct`'s scope note), and the token
embedding lookup (``embed_tokens.weight[input_ids]``) plus the splice that
drops ``image_embeds`` into the text embedding sequence at the (also
caller-known, once a prompt is fixed) image-token span is a trivial
``numpy``/``onnxruntime`` operation outside either graph -- not something
that needs its own ONNX subgraph. This is the same "onnx.utils.extract_model
one graph into several, or build the several graphs directly" split
real-world multi-file VLM ONNX exports already use (encoder/decoder splits
for seq2seq models, a separate vision tower for LLaVA-style models) --
:mod:`onnxsim.transformers_export`'s own multi-file encoder/decoder(-with-past)
export is this module's own family's version of the same idea.

Scope, deliberately narrower than a full multimodal generation pipeline:

- **Single image, no video.** ``grid_thw`` is a single caller-chosen
  ``(t, h, w)`` (``t`` is baked in as ``1``), not a batch of images/video
  clips -- multi-image packing (the vision tower's ``cu_seqlens``-driven
  attention splitting across several images) is real, confirmed-real-code
  behavior this does not build; a single image is exactly one packed
  attention segment, i.e. plain full attention over every patch, so that
  path is what gets built.
- **No KV cache / incremental decode.** Same "single-shape prefill-style
  forward pass" scope as :mod:`onnxsim.hf_reconstruct`. The linear-attention
  (Gated DeltaNet) layers therefore always use the checkpoint's own
  *sequential*, per-token recurrence (``torch_recurrent_gated_delta_rule``
  in the real source) rather than its *chunked*, UT-transform-parallelized
  form (``torch_chunk_gated_delta_rule``) -- confirmed mathematically
  identical (the real module's own docstring: "Same args and return value
  as torch_chunk_gated_delta_rule"; chunking is a training/prefill
  throughput optimization over the same recurrence, not a different
  function), and far simpler to lay out as a static graph: an explicit,
  Python-unrolled per-timestep update chain (no ONNX ``Loop`` subgraph)
  over the recurrent state, one graph node group per sequence position.
  This scales linearly in nodes with ``seq_len`` -- fine at the small
  scale this template targets (tests, short prompts), not a substitute for
  a real chunked/parallel-scan kernel at production sequence lengths.
- **No ``attention_mask`` / padding.** Every position is assumed valid,
  same omission :func:`onnxsim.hf_reconstruct._reconstruct_llama_family_hf`
  already makes.
- Weight key layout assumes the *standalone* ``Qwen3_5ForConditionalGeneration``
  naming confirmed from source (``Qwen3_5Model.visual``/``.language_model``,
  i.e. ``model.visual.*``/``model.language_model.*``/``lm_head.weight``).
  A checkpoint that wraps this VLM inside another module (e.g.
  ``Qwen-Drive-1.0-4B``'s own ``QwenDriveForPlanning.vlm``, whose exact
  wrapping prefix was not confirmed against a real downloaded checkpoint --
  only its ``config.json`` was) needs its own thin prefix adapter; see
  ``key_prefix``.

Precision/BF16 handling, safetensors parsing, and the whole "known
template, fail clearly otherwise" philosophy are unchanged from
:mod:`onnxsim.hf_reconstruct` -- see that module's docstring.

Both graphs are built in C++ (``onnxsim/ported_reconstruct.cpp``, registered
as the ``reconstruct_qwen3_5_language_model`` and
``reconstruct_qwen3_5_vision_encoder`` passes, so the C API, Rust and WASM
bindings reach them too), the same way :mod:`onnxsim.hf_reconstruct`'s builder
is: this module hands the pass the config plus a data-less manifest of the
checkpoint's tensors and reads exactly the tensors the built graph declares.
The op-building helpers other builders in this family reuse
(:func:`_text_mrope_cos_sin`, :func:`_apply_partial_rope`, :func:`_silu`,
:func:`_slice_axis`) stay here in Python.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import onnx
import onnx.helper

from onnxsim.gguf_reconstruct import (
    UnsupportedArchitectureError,
    _Builder,
    _rotate_half,
    _slice_last_dim,
    _unsqueeze,
)
from onnxsim.hf_reconstruct import (
    _index_safetensors_checkpoint,
    _run_reconstruct_pass,
    read_hf_config,
)

_SUPPORTED_TEXT_MODEL_TYPE = "qwen3_5_text"
_SUPPORTED_VISION_MODEL_TYPE = "qwen3_5_vision"


def _extract_qwen3_5_configs(config: dict) -> Tuple[dict, dict, dict]:
    """Pulls ``(vlm_config, text_config, vision_config)`` out of a checkpoint's
    top-level ``config.json``, accepting either a plain standalone
    Qwen3.5-VL config (``text_config``/``vision_config`` at the top level)
    or one more level of nesting under ``vlm_config`` -- the shape
    ``Qwen-Drive-1.0-4B``'s own ``config.json`` uses (a ``QwenDriveForPlanning``
    wrapper around ``vlm_config`` + a separate, unrelated ``expert_config``
    this module does not build)."""
    vlm_config: dict = config
    if "text_config" not in config or "vision_config" not in config:
        nested = config.get("vlm_config")
        if not isinstance(nested, dict):
            raise UnsupportedArchitectureError(
                "config has no text_config/vision_config, and no vlm_config "
                "wrapping them either -- not a Qwen3.5-VL-shaped checkpoint"
            )
        vlm_config = nested
    text_config = vlm_config.get("text_config")
    vision_config = vlm_config.get("vision_config")
    if text_config is None or vision_config is None:
        raise UnsupportedArchitectureError(
            "vlm_config is missing text_config or vision_config"
        )
    if text_config.get("model_type") != _SUPPORTED_TEXT_MODEL_TYPE:
        raise UnsupportedArchitectureError(
            f"text_config.model_type={text_config.get('model_type')!r}, "
            f"expected {_SUPPORTED_TEXT_MODEL_TYPE!r}"
        )
    if vision_config.get("model_type") != _SUPPORTED_VISION_MODEL_TYPE:
        raise UnsupportedArchitectureError(
            f"vision_config.model_type={vision_config.get('model_type')!r}, "
            f"expected {_SUPPORTED_VISION_MODEL_TYPE!r}"
        )
    return vlm_config, text_config, vision_config


def _silu(b: _Builder, x: str, prefix: str) -> str:
    sig = b.op("Sigmoid", [x], f"{prefix}.sig")
    return b.op("Mul", [x, sig], prefix)


def _slice_axis(
    b: _Builder, x: str, axis: int, start: int, end: int, prefix: str
) -> str:
    starts = b.const(np.array([start], dtype=np.int64), prefix="slice_start")
    ends = b.const(np.array([end], dtype=np.int64), prefix="slice_end")
    axes = b.const(np.array([axis], dtype=np.int64), prefix="slice_axis")
    return b.op("Slice", [x, starts, ends, axes], prefix)


def _squeeze(b: _Builder, x: str, axes: List[int], prefix: str) -> str:
    axes_c = b.const(np.array(axes, dtype=np.int64), prefix="squeeze_axes")
    return b.op("Squeeze", [x, axes_c], prefix)


def _apply_partial_rope(
    b: _Builder, x: str, cos: str, sin: str, rotary_dim: int, head_dim: int, prefix: str
) -> str:
    """``apply_rotary_pos_emb`` (text side): only the first `rotary_dim` of
    `head_dim` dims rotate (``partial_rotary_factor``); the rest pass
    through unchanged. `cos`/`sin` already have `rotary_dim` as their last
    dim."""
    if rotary_dim == head_dim:
        rotated = _rotate_half(b, x, head_dim, f"{prefix}.rot")
        a = b.op("Mul", [x, cos], f"{prefix}.a")
        c = b.op("Mul", [rotated, sin], f"{prefix}.c")
        return b.op("Add", [a, c], prefix)
    x_rot = _slice_last_dim(b, x, 0, rotary_dim, f"{prefix}.xrot")
    x_pass = _slice_last_dim(b, x, rotary_dim, head_dim, f"{prefix}.xpass")
    rotated = _rotate_half(b, x_rot, rotary_dim, f"{prefix}.rot")
    a = b.op("Mul", [x_rot, cos], f"{prefix}.a")
    c = b.op("Mul", [rotated, sin], f"{prefix}.c")
    x_embed = b.op("Add", [a, c], f"{prefix}.embed")
    return b.op("Concat", [x_embed, x_pass], prefix, axis=-1)


def _mrope_selection_masks(
    mrope_section: Sequence[int], n_freq: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduces ``Qwen3_5TextRotaryEmbedding.recomposition_frequencies``:
    every rotary frequency-pair index starts assigned to the T axis, then H's
    ``freq[..., 1 : mrope_section[1]*3 : 3]`` and W's ``freq[..., 2 :
    mrope_section[2]*3 : 3]`` slices overwrite their own (disjoint, since
    they differ mod 3) indices -- confirmed against real source, general
    ``mrope_section`` (not hardcoded to Qwen-Drive-1.0's own ``[11, 11,
    10]``). Returned as three ``{0.,1.}`` selection masks over the
    ``n_freq`` frequency-pair axis, one-hot per index, so the actual
    per-axis frequencies (computed at graph-build time from a runtime
    ``position_ids`` input, so *not* something these masks can be folded
    into) can be combined as ``t*sel_t + h*sel_h + w*sel_w``."""
    sel_h = np.zeros(n_freq, dtype=np.float32)
    sel_w = np.zeros(n_freq, dtype=np.float32)
    h_len = min(mrope_section[1] * 3, n_freq)
    for i in range(1, h_len, 3):
        sel_h[i] = 1.0
    w_len = min(mrope_section[2] * 3, n_freq)
    for i in range(2, w_len, 3):
        sel_w[i] = 1.0
    sel_t = 1.0 - sel_h - sel_w
    return sel_t, sel_h, sel_w


def _text_mrope_cos_sin(
    b: _Builder,
    position_ids: str,
    rotary_dim: int,
    rope_theta: float,
    mrope_section: Sequence[int],
    prefix: str,
) -> Tuple[str, str]:
    """`position_ids` is `[3, batch, seq]` int64 (T/H/W rows, exactly
    ``Qwen3_5TextModel.forward``'s own convention once its leading "text"
    row -- present only when a caller passes the 4-row legacy layout -- has
    been dropped). Returns `(cos, sin)` each `[batch, seq, rotary_dim]`."""
    n_freq = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim)
    )
    inv_freq_c = b.const(
        inv_freq.reshape(1, 1, -1).astype(np.float32), prefix=f"{prefix}.inv_freq"
    )
    sel_t, sel_h, sel_w = _mrope_selection_masks(mrope_section, n_freq)
    sel_t_c = b.const(sel_t.reshape(1, 1, -1), prefix=f"{prefix}.sel_t")
    sel_h_c = b.const(sel_h.reshape(1, 1, -1), prefix=f"{prefix}.sel_h")
    sel_w_c = b.const(sel_w.reshape(1, 1, -1), prefix=f"{prefix}.sel_w")

    axis_freqs = []
    for axis in range(3):
        pos = _slice_axis(b, position_ids, 0, axis, axis + 1, f"{prefix}.pos{axis}")
        pos = _squeeze(b, pos, [0], f"{prefix}.pos{axis}.sq")
        pos_f = b.op("Cast", [pos], f"{prefix}.pos{axis}.f", to=onnx.TensorProto.FLOAT)
        pos_f = _unsqueeze(b, pos_f, [-1], f"{prefix}.pos{axis}.unsq")
        axis_freqs.append(b.op("Mul", [pos_f, inv_freq_c], f"{prefix}.freq{axis}"))
    freqs = b.op("Mul", [axis_freqs[0], sel_t_c], f"{prefix}.ft")
    freqs = b.op(
        "Add",
        [freqs, b.op("Mul", [axis_freqs[1], sel_h_c], f"{prefix}.fh")],
        f"{prefix}.fth",
    )
    freqs = b.op(
        "Add",
        [freqs, b.op("Mul", [axis_freqs[2], sel_w_c], f"{prefix}.fw")],
        f"{prefix}.fthw",
    )
    emb = b.op("Concat", [freqs, freqs], f"{prefix}.emb", axis=-1)
    cos = b.op("Cos", [emb], f"{prefix}.cos")
    sin = b.op("Sin", [emb], f"{prefix}.sin")
    return cos, sin


def reconstruct_qwen3_5_language_model(
    text_config: dict,
    entries: dict,
    batch_size: int = 1,
    seq_len: int = 8,
    key_prefix: str = "model.language_model.",
    lm_head_prefix: str = "lm_head.weight",
) -> onnx.ModelProto:
    """The Qwen3.5 hybrid linear/full-attention text decoder alone --
    inputs ``inputs_embeds`` (``float32[batch_size, seq_len, hidden_size]``,
    already merged with any image embeddings by the caller -- see this
    module's own docstring) and ``position_ids`` (``int64[3, batch_size,
    seq_len]``, the T/H/W M-RoPE rows), output ``logits``."""
    return _run_reconstruct_pass(
        "reconstruct_qwen3_5_language_model",
        text_config,
        entries,
        batch_size=batch_size,
        seq_len=seq_len,
        key_prefix=key_prefix,
        lm_head_prefix=lm_head_prefix,
    )


def reconstruct_qwen3_5_vision_encoder(
    vision_config: dict,
    entries: dict,
    grid_thw: Tuple[int, int, int] = (1, 4, 4),
    key_prefix: str = "model.visual.",
) -> onnx.ModelProto:
    """The Qwen3.5-VL vision tower alone, for a single image (`grid_thw`'s
    `t` must be `1` -- see this module's own docstring's scope note):
    input ``pixel_values`` (``float32[t*h*w, in_channels *
    temporal_patch_size * patch_size * patch_size]``, already
    patch-flattened and spatial-merge-block-ordered exactly as
    ``Qwen3_5VisionPatchEmbed.forward``'s own ``.view()`` expects -- the
    same convention the real HF image processor's own output uses), output
    ``image_embeds`` (``float32[(t*h*w) / spatial_merge_size**2,
    out_hidden_size]``, one row per merged spatial block)."""
    return _run_reconstruct_pass(
        "reconstruct_qwen3_5_vision_encoder",
        vision_config,
        entries,
        grid_thw=[int(d) for d in grid_thw],
        key_prefix=key_prefix,
    )


def reconstruct_qwen3_5_vlm(
    hf_dir: str,
    batch_size: int = 1,
    seq_len: int = 8,
    grid_thw: Tuple[int, int, int] = (1, 4, 4),
) -> Dict[str, onnx.ModelProto]:
    """Builds both graphs (see this module's docstring) from a Qwen3.5-VL
    HuggingFace checkpoint directory, returning ``{"vision_encoder": ...,
    "language_model": ...}``.

    :param hf_dir: checkpoint directory (``config.json`` + safetensors)
    :param batch_size: static batch dimension for the language-model graph
    :param seq_len: static sequence length for the language-model graph
    :param grid_thw: static ``(t, h, w)`` patch grid for the vision-encoder
            graph -- ``t`` must be ``1`` (single image; see this module's
            scope note)
    :raises UnsupportedArchitectureError: not a recognized Qwen3.5-VL
            checkpoint, or a required tensor is missing
    """
    config = read_hf_config(hf_dir)
    _vlm_config, text_config, vision_config = _extract_qwen3_5_configs(config)
    entries = _index_safetensors_checkpoint(hf_dir)
    return {
        "vision_encoder": reconstruct_qwen3_5_vision_encoder(
            vision_config, entries, grid_thw
        ),
        "language_model": reconstruct_qwen3_5_language_model(
            text_config, entries, batch_size, seq_len
        ),
    }
