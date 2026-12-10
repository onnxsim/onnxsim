"""Builds a runnable ONNX graph *and* its weights directly from
Qwen-Drive-1.0's BEV perception head (``qwen_drive_perception``, released
separately from the VLM as ``Qwen/Qwen-Drive-1.0-4B``'s ``perception``
checkpoint) -- the BEVFormer-style spine (image features -> ego-anchored
BEV features) plus its three task heads (3D detection, occupancy, BEV map
segmentation).

Same "known architecture template, hydrate with the checkpoint's own
tensors" approach as :mod:`onnxsim.hf_reconstruct`/
:mod:`onnxsim.gguf_reconstruct`/:mod:`onnxsim.qwen3_5_reconstruct`, reusing
that family's safetensors reader and ``_Builder``/``_linear``/``_unsqueeze``/
``_slice_last_dim`` helpers. Every architectural detail below was confirmed
against the real source in ``QwenLM/Qwen-Drive-1.0``
(``src/qwen_drive_perception/*.py`` -- ``configuration_perception.py``,
``modeling_perception.py``, ``fpn.py``, ``layers.py``, ``view_transform.py``,
``geometry.py``, ``bev_encoder.py``, ``perception_transformer.py``,
``attention.py``, ``heads.py``, ``occ_refiner.py``, ``map_seg.py``) and the
CUDA kernel sources under ``src/qwen_drive_perception/ops/*/src/*.cu`` --
not guessed from the BEVFormer/lift-splat papers alone (though the
architecture does follow them closely, and this module cites them where the
real code's own docstrings do).

**Three design decisions make this a static-shape ONNX graph** despite the
reference implementation leaning on two custom CUDA kernels and one
genuinely data-dependent shape:

1. **Camera calibration is a build-time constant, not a graph input.**
   The reference code takes ``lidar2img``/``lidar2ego`` through
   ``torch.inverse``/``torch.linalg.inv`` in three places
   (``Uni3DVoxelPoolDepth.coord_preparing``, ``BEVFormerEncoder.
   point_sampling``, ``geometry.ego_to_lidar_boxes``) -- but a deployed
   vehicle's camera rig calibration does not change frame to frame, only
   the *image content* does. So every one of those matrix products, and
   every geometric quantity derived purely from calibration + fixed config
   (the frustum's unprojected ego-frame voxel index and validity per
   pixel/depth bin, the BEV encoder's per-query reference points projected
   into each camera and their per-camera visibility/count) is precomputed
   in plain numpy at graph-*build* time from caller-supplied calibration,
   and baked in as constant initializers -- not a single matrix inverse or
   camera-projection op appears in the built graph. This is the same
   "push what's genuinely static to build time" choice
   :mod:`onnxsim.qwen3_5_reconstruct` already makes for the vision
   encoder's per-image ``grid_thw``-derived position tables, taken one
   step further because *every* geometric quantity here turns out to be
   calibration-derived rather than image-content-derived.
2. **``SpatialCrossAttention``'s data-dependent rebatch is replaced by
   dense masked evaluation.** The real module's own forward (confirmed
   from source, ``attention.py`` lines ~251-285) computes
   ``max_len = int(valid_counts.max().item())`` and gathers only the
   queries each camera actually sees before running deformable attention,
   purely as a compute optimization -- masked-out queries contribute
   exactly zero to the final sum either way. This builder instead runs
   the deformable attention for *every* BEV query against *every* camera
   (a static ``[num_cams, num_query, ...]`` shape), multiplies by the same
   build-time visibility mask, and sums over the (fixed-size) camera axis
   -- provably the same result, more FLOPs, no dynamic shape.
3. **Deformable-attention sampling uses ONNX's native ``GridSample``.**
   The real CUDA kernel (``ms_deform_attn_bf16_cuda.cu``) does a per-point
   4-tap bilinear gather-and-accumulate -- confirmed to be exactly what
   ``F.grid_sample(mode="bilinear", padding_mode="zeros",
   align_corners=False)`` computes (the repo's own ``layers.py::
   multi_scale_deformable_attn_pytorch`` is its CPU fallback, built on
   exactly that call), which is ONNX's ``GridSample`` op (opset 16+)
   verbatim.

Two more narrower simplifications, each with the same "known template"
justification as the rest of this module family:

* **``voxel_pool_depth`` (the other custom CUDA kernel) is a depth-weighted
  scatter-add.** Confirmed from ``voxel_pool_cuda.cu``: for every valid
  frustum cell it adds ``img_feat[cam, :, h, w] * img_depth[cam, d, h, w]``
  into its unprojected ego voxel bin; the CUDA kernel's rank-sorted
  interval grouping is a parallelism trick for the same sum, not a
  different result. Built here as ``Gather`` (per-point feature and depth)
  + ``Mul`` + ``ScatterND`` with ``reduction="add"`` over build-time
  per-point voxel indices (out-of-range points get their index clamped
  in-bounds and their contribution zeroed by a build-time mask, so they
  add exactly nothing -- see point 1 above for why the indices themselves
  are build-time).
* **Every ``F.grid_sample`` call whose sampling grid is a pure function of
  fixed config** (``PerceptionTransformer._normalized_occ_grid`` for the
  occupancy crop/resample, ``heads.BevFeatureSlicer`` for the map-seg BEV
  crop) **has that grid baked in as a constant**, leaving only ONNX's
  ``GridSample`` on the runtime feature volume.

Scope, narrower than the full ``QwenDrivePerception.infer()`` pipeline:

* **Single call, single sample, no temporal fusion** -- matches how
  ``infer()`` itself always calls the model (``img_metas`` is a length-1
  list, ``prev_bev=None`` always). ``TemporalSelfAttention`` therefore
  always runs its single-frame degenerate path (``value = stack([query,
  query])``, confirmed from source), never real cross-frame attention.
* **A caller-chosen, fixed camera count and BEV/frustum/occupancy grid
  sizes** -- all static build parameters (defaults match the released
  config's real values from ``configuration_perception.py``), like every
  other static dimension in this module family.
* **Raw (ego-frame, un-postprocessed) outputs.** ``sigmoid``/``softmax``/
  ``argmax`` and the final top-``k`` *validity* filtering (``NMSFreeCoder``
  drops boxes outside ``post_center_range`` -- a genuinely variable-length
  result) are left to the caller: the detection head returns exactly
  ``max_num`` (300 by default) candidate boxes/scores/labels plus a
  ``valid`` boolean mask, rather than a dynamically-shaped filtered list.
  The final ego-to-lidar box-frame conversion (``geometry.
  ego_to_lidar_boxes``, itself another rigid-transform inverse) is
  likewise the caller's job -- one more instance of point 1 above.
* **No BF16 CUDA path.** Every op here is plain float32; the checkpoint's
  own BF16 storage is upcast on read exactly like
  :mod:`onnxsim.hf_reconstruct` does (see that module's own docstring for
  why upcasting the initializer bytes, not a graph-level ``Cast``, is the
  correct choice here too).

The graph construction itself lives in C++
(``onnxsim/ported_qwen_drive_perception.cpp``, registered as the
``reconstruct_qwen_drive_perception`` pass, so the C API, Rust and WASM
bindings reach it too): this module reads ``config.json``, indexes the
safetensors files, composes the calibration matrices with numpy, hands the
pass the config plus a data-less manifest of the checkpoint's tensors (only
the detection decoder's ``nn.MultiheadAttention`` ``in_proj``/``out_proj``
tensors carry their data -- they are split and baked in as constants), and
then reads exactly the tensors the built graph declares into its
initializers. The few op-building helpers below (``_ms_deform_attn_sample``,
``_denormalize_bbox``, ``_atan2`` and what they use) stay in Python for
tests that build those subgraphs in isolation; the C++ port emits the same
nodes.
"""

from __future__ import annotations

import json
from typing import List, Sequence, Tuple

import numpy as np
import onnx

from onnxsim.gguf_reconstruct import (  # noqa: F401  (re-exported)
    _IR_VERSION,
    _OPSET,
    UnsupportedArchitectureError,
    _Builder,
    _unsqueeze,
)
from onnxsim.hf_reconstruct import (
    _SAFETENSORS_DTYPE_TO_ONNX,
    _index_safetensors_checkpoint,
    _read_tensor,
    _weights_manifest,
    read_hf_config,
)
from onnxsim.passes import run_pass

_SUPPORTED_MODEL_TYPE = "qwen_drive_perception"

# ---------------------------------------------------------------------------
# Fixed hyperparameters the real modeling code hardcodes directly in class
# constructors rather than reading from ``QwenDrivePerceptionConfig`` --
# confirmed from ``configuration_perception.py``'s own module-level constants
# and ``bev_encoder.py``/``perception_transformer.py``'s literal constructor
# calls (e.g. ``BEVFormerLayer.__init__``'s ``TemporalSelfAttention(...,
# num_heads=8, num_levels=1)``). The C++ builder hardcodes the same values.
NUM_HEADS = 8
FFN_CHANNELS = 512
NUM_FEATURE_LEVELS = 4
POINTS_IN_PILLAR = 4
SCA_NUM_POINTS = 8
TSA_NUM_POINTS = 4
DECODER_NUM_POINTS = 4
DEFAULT_MAX_NUM_BOXES = 300
ASPP_MID_CHANNELS = (
    96  # DepthNet's own hardcoded `aspp_mid_channels=96` (modeling_perception.py)
)
DEFAULT_POST_CENTER_RANGE = (-61.2, -61.2, -10.0, 61.2, 61.2, 10.0)
FPN_ADAPTOR_SCALES = (4.0, 2.0, 1.0, 0.5)

# The decoder self-attention tensors the C++ builder reads values from (see
# the module docstring) -- passed to it with their data.
_MHA_VALUE_SUFFIXES = (
    ".attn.in_proj_weight",
    ".attn.in_proj_bias",
    ".attn.out_proj.weight",
    ".attn.out_proj.bias",
)


# ---------------------------------------------------------------------------
# Op-building helpers kept for building single subgraphs in isolation (the
# full graph is built by the C++ pass, which mirrors them node for node).


def _reduce(
    b: _Builder, op_type: str, x: str, axes: List[int], keepdims: int, prefix: str
) -> str:
    """``ReduceSum``'s reduction axes moved from an attribute to an input at
    opset 13; every other ``Reduce*`` op's (``ReduceMean``, ``ReduceMin``,
    ...) stayed an attribute until opset 18 (see
    :mod:`onnxsim.gguf_reconstruct`'s own opset comment -- this whole
    module family targets opset 17, in between the two), so ``ReduceSum``
    needs a different node shape here than every other reduction."""
    if op_type != "ReduceSum":
        return b.op(op_type, [x], prefix, axes=axes, keepdims=keepdims)
    axes_c = b.const(np.array(axes, dtype=np.int64), prefix="reduce_axes")
    return b.op(op_type, [x, axes_c], prefix, keepdims=keepdims)


def _reduce_sum(
    b: _Builder, x: str, axes: List[int], keepdims: int, prefix: str
) -> str:
    return _reduce(b, "ReduceSum", x, axes, keepdims, prefix)


def _slice_axis(
    b: _Builder, x: str, axis: int, start: int, end: int, prefix: str
) -> str:
    starts = b.const(np.array([start], dtype=np.int64), prefix="slice_start")
    ends = b.const(np.array([end], dtype=np.int64), prefix="slice_end")
    axes = b.const(np.array([axis], dtype=np.int64), prefix="slice_axis")
    return b.op("Slice", [x, starts, ends, axes], prefix)


def _squeeze(b: _Builder, x: str, axes: List[int], prefix: str) -> str:
    return b.op(
        "Squeeze",
        [x, b.const(np.array(axes, dtype=np.int64), prefix="squeeze_axes")],
        prefix,
    )


def _grid_sample(
    b: _Builder,
    x: str,
    grid: str,
    prefix: str,
    align_corners: bool,
    padding_mode: str = "zeros",
) -> str:
    # GridSample's `mode` enum is opset-version-sensitive: "bilinear" (the
    # value this module's target opset, _OPSET=17, needs -- GridSample-16)
    # was renamed to "linear" only at opset 20 (to generalize the op to 3D
    # volumes too). onnx.checker doesn't validate enum *values* against the
    # opset, so "linear" here builds and checks fine, but onnxruntime's own
    # GridSample-16 kernel rejects it outright -- caught by running real
    # onnxsim.simplify() (its check_n pass executes via onnxruntime), not
    # by onnx.checker or onnx.reference.ReferenceEvaluator, which are both
    # lenient about the string value.
    return b.op(
        "GridSample",
        [x, grid],
        prefix,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=1 if align_corners else 0,
    )


def _slice_last_dim(b: _Builder, x: str, start: int, end: int, prefix: str) -> str:
    starts = b.const(np.array([start], dtype=np.int64), prefix="slice_start")
    ends = b.const(np.array([end], dtype=np.int64), prefix="slice_end")
    axes = b.const(np.array([-1], dtype=np.int64), prefix="slice_axis")
    return b.op("Slice", [x, starts, ends, axes], prefix)


def _ms_deform_attn_sample(
    b: _Builder,
    value: str,
    spatial_shapes: Sequence[Tuple[int, int]],
    sampling_locations: str,
    attention_weights: str,
    batch: int,
    num_queries: int,
    num_heads: int,
    head_dim: int,
    num_levels: int,
    num_points: int,
    prefix: str,
) -> str:
    """A 1:1 ONNX translation of ``layers.py::multi_scale_deformable_attn_pytorch``.

    ``value``: ``[batch, sum(Hl*Wl), num_heads, head_dim]``.
    ``sampling_locations``: ``[batch, num_queries, num_heads, num_levels,
    num_points, 2]``, in ``[0, 1]`` (this function applies the ``2x - 1``
    conversion to ``GridSample``'s ``[-1, 1]`` convention itself, matching
    the reference's own ``sampling_grids = 2 * sampling_locations - 1``).
    ``attention_weights``: ``[batch, num_queries, num_heads, num_levels,
    num_points]``. ``spatial_shapes`` is a plain Python list of ``(Hl, Wl)``
    -- static, unlike the real function's own runtime tensor, since every
    level's feature map size is a build-time constant in this whole module.
    Returns ``[batch, num_queries, num_heads * head_dim]``.
    """
    two = b.const(np.array(2.0, dtype=np.float32), prefix="msda_two")
    one = b.const(np.array(1.0, dtype=np.float32), prefix="msda_one")
    sampling_grids = b.op(
        "Sub",
        [b.op("Mul", [sampling_locations, two], f"{prefix}.grids2"), one],
        f"{prefix}.grids",
    )

    level_outputs = []
    value_offset = 0
    for level, (h_l, w_l) in enumerate(spatial_shapes):
        hw_l = h_l * w_l
        value_l = _slice_axis(
            b, value, 1, value_offset, value_offset + hw_l, f"{prefix}.vsl{level}"
        )
        value_offset += hw_l
        v = b.op(
            "Reshape",
            [value_l, b.shape_const([batch, hw_l, num_heads * head_dim])],
            f"{prefix}.v_merge{level}",
        )
        v = b.op("Transpose", [v], f"{prefix}.v_t{level}", perm=[0, 2, 1])
        v = b.op(
            "Reshape",
            [v, b.shape_const([batch * num_heads, head_dim, h_l, w_l])],
            f"{prefix}.v_r{level}",
        )

        g = _slice_axis(b, sampling_grids, 3, level, level + 1, f"{prefix}.gsl{level}")
        g = _squeeze(b, g, [3], f"{prefix}.gsq{level}")
        g = b.op("Transpose", [g], f"{prefix}.g_t{level}", perm=[0, 2, 1, 3, 4])
        g = b.op(
            "Reshape",
            [g, b.shape_const([batch * num_heads, num_queries, num_points, 2])],
            f"{prefix}.g_r{level}",
        )

        sampled = _grid_sample(
            b,
            v,
            g,
            f"{prefix}.sample{level}",
            align_corners=False,
            padding_mode="zeros",
        )
        level_outputs.append(_unsqueeze(b, sampled, [3], f"{prefix}.u{level}"))

    stacked = b.op("Concat", level_outputs, f"{prefix}.stacked", axis=3)
    stacked = b.op(
        "Reshape",
        [
            stacked,
            b.shape_const(
                [batch * num_heads, head_dim, num_queries, num_levels * num_points]
            ),
        ],
        f"{prefix}.stacked_flat",
    )

    aw = b.op("Transpose", [attention_weights], f"{prefix}.aw_t", perm=[0, 2, 1, 3, 4])
    aw = b.op(
        "Reshape",
        [
            aw,
            b.shape_const([batch * num_heads, 1, num_queries, num_levels * num_points]),
        ],
        f"{prefix}.aw_r",
    )

    out = _reduce_sum(
        b, b.op("Mul", [stacked, aw], f"{prefix}.weighted"), [-1], 0, f"{prefix}.summed"
    )
    out = b.op(
        "Reshape",
        [out, b.shape_const([batch, num_heads * head_dim, num_queries])],
        f"{prefix}.merged",
    )
    return b.op("Transpose", [out], prefix, perm=[0, 2, 1])


def _atan2(b: _Builder, y: str, x: str, prefix: str) -> str:
    """ONNX has no native ``Atan2``. Standard half-angle workaround:
    ``atan2(y, x) = 2*atan(y / (sqrt(x^2+y^2) + x))``, exact everywhere
    except the ``x <= 0, y == 0`` ray, guarded here with a small epsilon on
    the denominator (this feeds a box heading angle regressed by a trained
    network, not a hand-crafted ``x=0`` input, so that ray is measure-zero
    in practice) -- the same workaround ONNX export tools for atan2 commonly
    use."""
    eps = b.const(np.array(1e-7, dtype=np.float32), prefix="atan2_eps")
    two = b.const(np.array(2.0, dtype=np.float32), prefix="atan2_two")
    r = b.op(
        "Sqrt",
        [
            b.op(
                "Add",
                [
                    b.op("Mul", [x, x], f"{prefix}.x2"),
                    b.op("Mul", [y, y], f"{prefix}.y2"),
                ],
                f"{prefix}.r2",
            )
        ],
        f"{prefix}.r",
    )
    denom = b.op("Add", [b.op("Add", [r, x], f"{prefix}.rpx"), eps], f"{prefix}.denom")
    return b.op(
        "Mul",
        [
            b.op(
                "Atan", [b.op("Div", [y, denom], f"{prefix}.ratio")], f"{prefix}.atan"
            ),
            two,
        ],
        prefix,
    )


def _denormalize_bbox(b: _Builder, boxes: str, prefix: str) -> str:
    """``heads.py::denormalize_bbox``: 10-dim normalized box -> 9-dim
    ``[cx, cy, cz, w, l, h, yaw, vx, vy]``."""
    rot_sine = _slice_last_dim(b, boxes, 6, 7, f"{prefix}.rot_sin")
    rot_cosine = _slice_last_dim(b, boxes, 7, 8, f"{prefix}.rot_cos")
    rot = _atan2(b, rot_sine, rot_cosine, f"{prefix}.atan2")
    cx = _slice_last_dim(b, boxes, 0, 1, f"{prefix}.cx")
    cy = _slice_last_dim(b, boxes, 1, 2, f"{prefix}.cy")
    cz = _slice_last_dim(b, boxes, 4, 5, f"{prefix}.cz")
    w = b.op("Exp", [_slice_last_dim(b, boxes, 2, 3, f"{prefix}.w_log")], f"{prefix}.w")
    length = b.op(
        "Exp", [_slice_last_dim(b, boxes, 3, 4, f"{prefix}.l_log")], f"{prefix}.l"
    )
    h = b.op("Exp", [_slice_last_dim(b, boxes, 5, 6, f"{prefix}.h_log")], f"{prefix}.h")
    vx = _slice_last_dim(b, boxes, 8, 9, f"{prefix}.vx")
    vy = _slice_last_dim(b, boxes, 9, 10, f"{prefix}.vy")
    return b.op("Concat", [cx, cy, cz, w, length, h, rot, vx, vy], prefix, axis=-1)


def reconstruct_qwen_drive_perception(
    hf_dir: str,
    num_cams: int,
    lidar2img: np.ndarray,
    lidar2ego: np.ndarray,
    img_shape: Tuple[int, int],
    llm_feat_hw: Tuple[int, int],
    vit_feat_hw: Tuple[int, int],
) -> onnx.ModelProto:
    """Builds the full BEV perception graph -- spine (FPNs, depth net, view
    transform, BEVFormer encoder) + all three heads (detection, occupancy,
    map segmentation) -- from a ``qwen_drive_perception`` HuggingFace
    checkpoint directory.

    :param hf_dir: checkpoint directory (``config.json`` + safetensors)
    :param num_cams: static camera count for this build
    :param lidar2img: ``[num_cams, 4, 4]`` per-camera lidar-to-image
            calibration (real values, e.g. from ``geometry.build_lidar2img``)
            -- a deployment-fixed constant, not a per-call input; see this
            module's own docstring, point 1, for why. Inverted here in numpy
            (``np.linalg.inv``) at graph-*build* time -- never inside the
            graph.
    :param lidar2ego: ``[4, 4]`` lidar-to-ego calibration, likewise
            build-time-static.
    :param img_shape: ``(height, width)`` of the camera images the
            calibration above was computed for.
    :param llm_feat_hw: ``(H, W)`` of ``img_llm_feats`` (the post-merge LLM
            token grid per camera).
    :param vit_feat_hw: ``(H, W)`` of ``img_vit_feats`` (the pre-merge ViT
            patch grid per camera) -- must be exactly ``2x`` ``llm_feat_hw``
            (the merger's own spatial ratio) *and* match the frustum's own
            pixel-bin grid (``frustum_range``/``frustum_size`` in the
            checkpoint's config) exactly -- see :func:`_view_transform`.
    :returns: the constructed, hydrated model. Inputs ``img_llm_feats``
            (``float32[num_cams, *llm_feat_hw, llm_dim]``), ``img_vit_feats``
            (``float32[num_cams, *vit_feat_hw, vit_dim]``). Outputs
            ``det_scores``/``det_labels``/``det_boxes``/``det_valid``
            (``max_num`` candidates, ego frame, un-filtered -- see this
            module's docstring's scope note), ``occ_logits``
            (``[X, Y, Z, occ_num_classes]``), ``map_logits``
            (``[map_num_classes, map_h, map_w]``).
    """
    config = read_hf_config(hf_dir)
    if config.get("model_type") != _SUPPORTED_MODEL_TYPE:
        raise UnsupportedArchitectureError(
            f"model_type={config.get('model_type')!r}, expected {_SUPPORTED_MODEL_TYPE!r}"
        )
    entries = _index_safetensors_checkpoint(hf_dir)

    # Calibration composition stays in numpy (LAPACK/BLAS, in the caller's
    # own dtype), exactly as before; the C++ builder takes the composed
    # matrices.
    ego2img = np.stack(
        [lidar2img[c] @ np.linalg.inv(lidar2ego) for c in range(num_cams)], axis=0
    )
    img2ego = np.stack(
        [lidar2ego @ np.linalg.inv(lidar2img[c]) for c in range(num_cams)], axis=0
    )

    manifest = _weights_manifest(entries)
    for t in manifest.graph.initializer:
        entry = entries[t.name]
        if t.name.endswith(_MHA_VALUE_SUFFIXES) and (
            entry.dtype == "BF16" or entry.dtype in _SAFETENSORS_DTYPE_TO_ONNX
        ):
            t.CopyFrom(_read_tensor(entry, t.name))

    height, width = img_shape
    llm_h, llm_w = llm_feat_hw
    vit_h, vit_w = vit_feat_hw
    try:
        result = run_pass(
            "reconstruct_qwen_drive_perception",
            manifest,
            config=json.dumps(config),
            num_cams=int(num_cams),
            img_shape=[float(height), float(width)],
            llm_feat_hw=[int(llm_h), int(llm_w)],
            vit_feat_hw=[int(vit_h), int(vit_w)],
            ego2img=np.asarray(ego2img, dtype=np.float64).ravel().tolist(),
            img2ego=np.asarray(img2ego, dtype=np.float64).ravel().tolist(),
        )
    except RuntimeError as e:
        # The C++ side throws onnxsim::UnsupportedArchitectureError (a
        # std::runtime_error) for exactly the cases this module raised
        # UnsupportedArchitectureError for, and "KeyError: ..." for a missing
        # multi-head-attention tensor (the original's `entries[name]`).
        msg = str(e)
        if msg.startswith("KeyError: "):
            raise KeyError(msg[len("KeyError: ") :].strip("'\"")) from None
        raise UnsupportedArchitectureError(msg) from None
    model = result.model
    assert model is not None
    declared = set(result.info["weights"])
    for t in model.graph.initializer:
        if t.name in declared:
            t.CopyFrom(_read_tensor(entries[t.name], t.name))
    return model
