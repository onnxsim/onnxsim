"""Tests for the C++ port in ``onnxsim/ported_qwen_drive_perception.cpp``
(``reconstruct_qwen_drive_perception``, ported from
onnxsim/qwen_drive_perception_reconstruct.py), through the pass registry and
the Python wrapper that now delegates to it. End-to-end execution (onnxruntime
/ ReferenceEvaluator, ``onnxsim.simplify``) and numerical checks of the
deformable-attention and box-decoding subgraphs are in
tests/test_qwen_drive_perception_reconstruct.py."""

import json

import numpy as np
import pytest
from onnx import numpy_helper, parser
from test_qwen_drive_perception_reconstruct import (
    _TINY_CONFIG,
    _build_tiny_checkpoint,
    _tiny_calibration,
)

import onnxsim
from onnxsim.gguf_reconstruct import UnsupportedArchitectureError
from onnxsim.hf_reconstruct import (
    _index_safetensors_checkpoint,
    _read_tensor,
    read_hf_config,
)
from onnxsim.qwen_drive_perception_reconstruct import (
    reconstruct_qwen_drive_perception,
)

PASS = "reconstruct_qwen_drive_perception"
GEOMETRY = dict(img_shape=(4, 4), llm_feat_hw=(4, 4), vit_feat_hw=(2, 2))


def _weights_model(hf_dir, drop=()):
    """The pass's ``weights`` input carrying every checkpoint tensor with its
    data (numpy-built initializers attached after parsing)."""
    model = parser.parse_model(
        '<ir_version: 8, opset_import: ["": 17]> weights () => () {}'
    )
    entries = _index_safetensors_checkpoint(hf_dir)
    model.graph.initializer.extend(
        _read_tensor(entry, name) for name, entry in entries.items() if name not in drop
    )
    return model


def _pass_options(hf_dir, num_cams, **overrides):
    lidar2img, lidar2ego = _tiny_calibration(num_cams)
    options = dict(
        config=json.dumps(read_hf_config(hf_dir)),
        num_cams=num_cams,
        img_shape=[4.0, 4.0],
        llm_feat_hw=[4, 4],
        vit_feat_hw=[2, 2],
        lidar2img=lidar2img.astype(np.float64).ravel().tolist(),
        lidar2ego=lidar2ego.astype(np.float64).ravel().tolist(),
    )
    options.update(overrides)
    return options


def _init(model, prefix):
    for t in model.graph.initializer:
        if t.name.startswith(prefix + "."):
            return numpy_helper.to_array(t)
    raise AssertionError(f"no initializer {prefix}.*")


def test_pass_is_registered():
    info = {p["name"]: p for p in onnxsim.list_passes()}
    assert PASS in info
    assert info[PASS]["model_inputs"] == ["weights"]


@pytest.mark.parametrize("num_cams", [1, 3])
def test_pass_matches_python_wrapper(tmp_path, num_cams):
    """The pass run on a fully-hydrated weights model, with the raw
    lidar2img/lidar2ego calibration (composed in C++), builds exactly the
    model the wrapper builds from the checkpoint directory (manifest +
    numpy-composed calibration + hydration of the declared weights)."""
    hf_dir, cfg = _build_tiny_checkpoint(tmp_path)
    lidar2img, lidar2ego = _tiny_calibration(num_cams)
    wrapped = reconstruct_qwen_drive_perception(
        hf_dir, num_cams=num_cams, lidar2img=lidar2img, lidar2ego=lidar2ego, **GEOMETRY
    )
    result = onnxsim.run_pass(
        PASS, _weights_model(hf_dir), **_pass_options(hf_dir, num_cams)
    )
    assert result.model.SerializeToString() == wrapped.SerializeToString()

    declared = result.info["weights"]
    assert len(declared) == len(set(declared))
    names = {t.name for t in result.model.graph.initializer}
    assert set(declared) <= names
    # The decoder self-attention tensors are baked in as split constants, not
    # declared.
    assert not any(".attn." in n for n in declared)
    in_proj = numpy_helper.to_array(
        _read_tensor(
            _index_safetensors_checkpoint(hf_dir)[
                "bev_modeling.head.transformer.decoder.layers.0.attentions.0.attn.in_proj_weight"
            ],
            "w",
        )
    )
    e = cfg["embed_dim"]
    np.testing.assert_array_equal(_init(result.model, "mha_wk"), in_proj[e : 2 * e])

    out = {o.name.rsplit(".", 1)[0]: o for o in result.model.graph.output}
    assert [
        d.dim_value
        for d in out["bev_modeling.head.unbatched"].type.tensor_type.shape.dim
    ] == [
        cfg["map_num_classes"],
        16,
        32,
    ]


def test_build_time_geometry(tmp_path):
    """The calibration-derived constants against an independent numpy
    computation (integer-valued calibration, so exact in any summation
    order)."""
    hf_dir, cfg = _build_tiny_checkpoint(tmp_path)
    num_cams = 2
    model = onnxsim.run_pass(
        PASS, _weights_model(hf_dir), **_pass_options(hf_dir, num_cams)
    ).model

    # BEVFormer reference points projected into each camera: with lidar2img =
    # I + 5 on z and lidar2ego = I, a BEV point (x, y, z) lands at
    # ((x / (z + 5)) / 4, (y / (z + 5)) / 4).
    bev_h, bev_w, pc = cfg["bev_h"], cfg["bev_w"], cfg["det_pc_range"]
    xs = (np.arange(bev_w) + 0.5) / bev_w * (pc[3] - pc[0]) + pc[0]
    ys = (np.arange(bev_h) + 0.5) / bev_h * (pc[4] - pc[1]) + pc[1]
    z_len = pc[5] - pc[2]
    zs = np.linspace(0.5, z_len - 0.5, 4) / z_len * z_len + pc[2]
    gx, gy = np.meshgrid(xs, ys)
    depth = zs[None, :] + 5.0
    u = gx.reshape(-1, 1) / depth / 4.0
    v = gy.reshape(-1, 1) / depth / 4.0
    ref = _init(model, "sca_ref_cam")
    assert ref.shape == (num_cams, bev_h * bev_w, 1, 1, 1, 4, 2)
    np.testing.assert_allclose(ref[0, :, 0, 0, 0, :, 0], u, rtol=1e-6)
    np.testing.assert_allclose(ref[1, :, 0, 0, 0, :, 1], v, rtol=1e-6)
    visible = ((u > 0) & (u < 1) & (v > 0) & (v < 1)).any(axis=1)
    mask = _init(model, "sca_mask_any")
    np.testing.assert_array_equal(mask[:, :, 0], np.stack([visible] * num_cams))
    np.testing.assert_array_equal(
        _init(model, "sca_count")[:, 0], np.maximum(visible * num_cams, 1.0)
    )

    # Voxel-pool scatter: frustum cell (u, v, d) unprojects to ego (u*d, v*d,
    # d - 5).
    fr, fs = cfg["frustum_range"], cfg["frustum_size"]
    wv = np.arange(fr[0], fr[3], fs[0])
    hv = np.arange(fr[1], fr[4], fs[1])
    dv = np.arange(fr[2], fr[5], fs[2])
    gu, gv, gd = np.meshgrid(wv, hv, dv, indexing="ij")
    pts = np.stack([gu * gd, gv * gd, gd - 5.0], -1).reshape(-1, 3)
    voxel = [1.0, 1.0, (pc[5] - pc[2]) / cfg["occ_pillar_h"]]
    idx = ((pts - np.array(pc[:3])) / np.array(voxel)).astype(np.int64)
    shape = np.array([bev_w, bev_h, cfg["occ_pillar_h"]])
    valid = ((idx >= 0) & (idx < shape)).all(-1)
    scatter = _init(model, "vp_scatter_idx")
    np.testing.assert_array_equal(
        scatter, np.tile(np.clip(idx, 0, shape - 1), (num_cams, 1))
    )
    np.testing.assert_array_equal(
        _init(model, "vp_mask")[:, 0], np.tile(valid, num_cams).astype(np.float32)
    )

    # Occupancy resample grid stays inside GridSample's [-1, 1].
    grid = _init(model, "occ_grid")
    assert grid.shape[0] == 1 and grid.shape[-1] == 3
    assert np.all(np.abs(grid) <= 1.0)


def test_composed_calibration_options_match(tmp_path):
    """Passing the numpy-composed ego2img/img2ego is equivalent to passing
    lidar2img/lidar2ego when the composition is exact."""
    hf_dir, _ = _build_tiny_checkpoint(tmp_path)
    lidar2img, lidar2ego = _tiny_calibration(2)
    ego2img = np.stack([m @ np.linalg.inv(lidar2ego) for m in lidar2img])
    img2ego = np.stack([lidar2ego @ np.linalg.inv(m) for m in lidar2img])
    weights = _weights_model(hf_dir)
    a = onnxsim.run_pass(PASS, weights, **_pass_options(hf_dir, 2)).model
    b = onnxsim.run_pass(
        PASS,
        weights,
        **_pass_options(
            hf_dir,
            2,
            lidar2img=[],
            lidar2ego=[],
            ego2img=ego2img.astype(np.float64).ravel().tolist(),
            img2ego=img2ego.astype(np.float64).ravel().tolist(),
        ),
    ).model
    assert a.SerializeToString() == b.SerializeToString()


def test_errors(tmp_path):
    hf_dir, _ = _build_tiny_checkpoint(tmp_path)
    weights = _weights_model(hf_dir)
    config = read_hf_config(hf_dir)

    bad = dict(config, model_type="llama")
    with pytest.raises(RuntimeError, match="model_type='llama', expected"):
        onnxsim.run_pass(
            PASS, weights, **_pass_options(hf_dir, 1, config=json.dumps(bad))
        )

    missing = "bev_modeling.head.bev_embedding.weight"
    with pytest.raises(RuntimeError, match=f"missing required tensor '{missing}'"):
        onnxsim.run_pass(
            PASS, _weights_model(hf_dir, drop={missing}), **_pass_options(hf_dir, 1)
        )

    with pytest.raises(RuntimeError, match="frustum grid"):
        onnxsim.run_pass(PASS, weights, **_pass_options(hf_dir, 1, vit_feat_hw=[2, 3]))

    with pytest.raises(ValueError, match="num_cams"):
        onnxsim.run_pass(
            PASS, weights, **_pass_options(hf_dir, 1, lidar2img=[1.0] * 15)
        )

    # The multi-head attention tensors' values are needed at build time.
    no_data = _weights_model(hf_dir)
    for t in no_data.graph.initializer:
        if t.name.endswith(".attn.in_proj_weight"):
            t.ClearField("raw_data")
    with pytest.raises(ValueError, match="carries no data"):
        onnxsim.run_pass(PASS, no_data, **_pass_options(hf_dir, 1))


def test_wrapper_errors(tmp_path):
    cfg = dict(_TINY_CONFIG)
    hf_dir, _ = _build_tiny_checkpoint(tmp_path, cfg)
    lidar2img, lidar2ego = _tiny_calibration(1)
    with pytest.raises(UnsupportedArchitectureError, match="frustum grid"):
        reconstruct_qwen_drive_perception(
            hf_dir,
            num_cams=1,
            lidar2img=lidar2img,
            lidar2ego=lidar2ego,
            img_shape=(4, 4),
            llm_feat_hw=(4, 4),
            vit_feat_hw=(3, 2),
        )
