"""Tests for the C++ port in ``onnxsim/ported_qwen_drive_planning.cpp``:
``reconstruct_qwen_drive_planning_expert``
(onnxsim/qwen_drive_planning_expert_reconstruct.py), through the pass registry
and the Python wrapper that now delegates to it. Numerical correctness against
an independent numpy reference is covered by
tests/test_qwen_drive_planning_expert_reconstruct.py."""

import json
import struct

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim.gguf_reconstruct import UnsupportedArchitectureError
from onnxsim.qwen_drive_planning_expert_reconstruct import (
    reconstruct_qwen_drive_planning_expert,
)

RNG = np.random.default_rng(0)
PASS = "reconstruct_qwen_drive_planning_expert"

_CONFIG = dict(
    model_type="qwen_drive_planning_expert",
    hidden_size=8,
    intermediate_size=10,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    layers_per_kv=1,
    time_embed_dim=8,
    fourier_num_features=2,
    nav_command_classes=3,
    ego_status_dim=4,
    history_dynamics_dim=2,
    partial_rotary_factor=0.5,
    mrope_section=[1, 0, 0],
    num_future_points=3,
    num_history_points=4,
    trajectory_point_dim=3,
    trajectory_scale=[10.0, 5.0, 1.57],
    num_inference_steps=2,
)

_NP_DTYPE = {"F32": "<f4", "F16": "<f2"}


def _arrays(cfg):
    """The planning expert's checkpoint tensors, with the shapes the graph
    needs to run."""
    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    heads, kv, hd = (
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
        cfg["head_dim"],
    )
    pd, nh = cfg["trajectory_point_dim"], cfg["num_history_points"]

    def w(*shape):
        return (RNG.standard_normal(shape) * 0.1).astype(np.float32)

    def mlp(prefix, in_f):
        return {
            f"{prefix}.0.weight": w(hidden, in_f),
            f"{prefix}.0.bias": w(hidden),
            f"{prefix}.2.weight": w(hidden, hidden),
            f"{prefix}.2.bias": w(hidden),
        }

    arrays = {
        "trajectory_proj.weight": w(hidden, pd),
        "trajectory_proj.bias": w(hidden),
        "waypoint_embed.weight": w(cfg["num_future_points"], hidden),
        "final_layernorm.weight": 1.0 + w(hidden),
        "out_proj.weight": w(pd, hidden),
        "out_proj.bias": w(pd),
    }
    arrays.update(mlp("fourier_encoder.net", pd * cfg["fourier_num_features"] * 2))
    arrays.update(mlp("time_mlp", cfg["time_embed_dim"]))
    arrays.update(mlp("nav_mlp", cfg["nav_command_classes"]))
    arrays.update(mlp("ego_mlp", cfg["ego_status_dim"]))
    arrays.update(mlp("history_encoder", (nh - 1) * pd + cfg["nav_command_classes"]))
    arrays.update(mlp("history_velocity_encoder", nh * cfg["history_dynamics_dim"]))
    arrays.update(mlp("history_acceleration_encoder", nh * cfg["history_dynamics_dim"]))
    arrays.update(mlp("query_fusion", hidden * 7))
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}"
        arrays.update(
            {
                f"{p}.input_layernorm.weight": 1.0 + w(hidden),
                f"{p}.qkv_proj.weight": w((heads // kv * 2 + 2) * kv * hd, hidden),
                f"{p}.q_norm.weight": 1.0 + w(hd),
                f"{p}.k_norm.weight": 1.0 + w(hd),
                f"{p}.o_proj.weight": w(hidden, heads * hd),
                f"{p}.post_attention_layernorm.weight": 1.0 + w(hidden),
                f"{p}.gate_up_proj.weight": w(2 * inter, hidden),
                f"{p}.down_proj.weight": w(hidden, inter),
                f"{p}.adaln_modulation.1.weight": w(6 * hidden, hidden),
                f"{p}.adaln_modulation.1.bias": w(6 * hidden),
            }
        )
    return arrays


def _weights_model(arrays):
    """The pass's ``weights`` input: a model whose initializers are the
    checkpoint tensors (numpy-built, attached after parsing)."""
    model = parser.parse_model(
        '<ir_version: 8, opset_import: ["": 17]> weights () => () {}'
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(a, name) for name, a in arrays.items()
    )
    return model


def _write_safetensors(path, arrays, dtypes=None):
    """A minimal ``.safetensors`` writer (8-byte LE header length, JSON
    header, raw little-endian tensor bytes)."""
    dtypes = dtypes or {}
    header, blobs, offset = {}, [], 0
    for name, arr in arrays.items():
        dtype = dtypes.get(name, "F32")
        if dtype == "BF16":
            data = (arr.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        else:
            data = arr.astype(_NP_DTYPE.get(dtype, "u1")).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)
    header_bytes = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


def _ckpt_dir(tmp_path, config, arrays, dtypes=None):
    hf_dir = tmp_path / "ckpt"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(config))
    _write_safetensors(str(hf_dir / "model.safetensors"), arrays, dtypes)
    return str(hf_dir)


def _feed(cfg, num_samples, prefix_len=5):
    kv, hd = cfg["num_key_value_heads"], cfg["head_dim"]
    nh, pd = cfg["num_history_points"], cfg["trajectory_point_dim"]
    feed = {}
    for j in range(cfg["num_hidden_layers"] // cfg["layers_per_kv"]):
        for k in ("key", "value"):
            feed[f"scene_{k}_{j}"] = RNG.standard_normal(
                (1, prefix_len, kv, hd)
            ).astype(np.float32)
    feed.update(
        position_anchor=np.array([[7], [3], [4]], dtype=np.int64),
        history=RNG.standard_normal((1, nh, pd)).astype(np.float32),
        history_velocity=RNG.standard_normal(
            (1, nh, cfg["history_dynamics_dim"])
        ).astype(np.float32),
        history_acceleration=RNG.standard_normal(
            (1, nh, cfg["history_dynamics_dim"])
        ).astype(np.float32),
        nav_command=np.array([1], dtype=np.int64),
        ego_status=RNG.standard_normal((1, cfg["ego_status_dim"])).astype(np.float32),
        noise=RNG.standard_normal((num_samples, cfg["num_future_points"], pd)).astype(
            np.float32
        ),
    )
    return feed


def test_pass_is_listed():
    names = {p["name"]: p for p in onnxsim.list_passes()}
    assert PASS in names
    assert names[PASS]["model_inputs"] == ["weights"]


def test_pass_equals_python_wrapper(tmp_path):
    """run_pass on real FLOAT initializers builds byte-for-byte the model the
    Python wrapper builds from a safetensors checkpoint, and it runs."""
    arrays = _arrays(_CONFIG)
    result = onnxsim.run_pass(
        PASS, _weights_model(arrays), config=json.dumps(_CONFIG), num_samples=2
    )
    wrapped = reconstruct_qwen_drive_planning_expert(
        _ckpt_dir(tmp_path, _CONFIG, arrays), num_samples=2
    )
    assert result.model.SerializeToString() == wrapped.SerializeToString()
    assert result.info["weights"][0] == "history_encoder.0.weight"
    assert sorted(result.info["weights"]) == sorted(arrays)

    graph = result.model.graph
    assert graph.name == "qwen_drive_planning_expert"
    assert graph.input[0].type.tensor_type.shape.dim[1].dim_param == "prefix_len"
    ops = [n.op_type for n in graph.node]
    # 2 layers x 2 Euler steps of joint attention.
    assert ops.count("Softmax") == 4

    feed = _feed(_CONFIG, num_samples=2)
    (out,) = ReferenceEvaluator(result.model).run(None, feed)
    assert out.shape == (2, 3, 3)
    assert np.isfinite(out).all()
    # Headings come out wrapped into [-pi, pi).
    assert (out[..., 2] >= -np.pi - 1e-6).all() and (out[..., 2] < np.pi).all()


def test_num_steps_prefix_and_dtypes(tmp_path):
    """num_steps overrides the config's step count; weights stored under
    ``planning_expert.`` are found; BF16 is upcast in the bytes, other dtypes
    go through one Cast-to-FLOAT node however often they are used."""
    arrays = _arrays(_CONFIG)
    arrays["planning_expert.time_mlp.0.weight"] = arrays.pop("time_mlp.0.weight")
    dtypes = {"out_proj.weight": "F16", "nav_mlp.0.bias": "BF16"}
    model = reconstruct_qwen_drive_planning_expert(
        _ckpt_dir(tmp_path, _CONFIG, arrays, dtypes), num_samples=1, num_steps=3
    )
    adds = [
        n
        for n in model.graph.node
        if n.op_type == "Add" and n.output[0].startswith("waypoints_")
    ]
    assert len(adds) == 3
    inits = {t.name: t for t in model.graph.initializer}
    assert "planning_expert.time_mlp.0.weight" in inits
    assert inits["nav_mlp.0.bias"].data_type == TensorProto.FLOAT
    assert inits["out_proj.weight"].data_type == TensorProto.FLOAT16
    casts = [
        n.input[0]
        for n in model.graph.node
        if n.op_type == "Cast" and n.input[0] in inits
    ]
    assert casts == ["out_proj.weight"]
    (out,) = ReferenceEvaluator(model).run(None, _feed(_CONFIG, num_samples=1))
    assert out.shape == (1, 3, 3) and np.isfinite(out).all()


def test_errors(tmp_path):
    with pytest.raises(RuntimeError, match="model_type='llama'"):
        onnxsim.run_pass(
            PASS, _weights_model({}), config=json.dumps({"model_type": "llama"})
        )
    arrays = _arrays(_CONFIG)
    del arrays["nav_mlp.2.bias"]
    with pytest.raises(
        UnsupportedArchitectureError,
        match="'nav_mlp.2.bias' \\(also tried 'planning_expert.nav_mlp.2.bias'\\)",
    ):
        reconstruct_qwen_drive_planning_expert(
            _ckpt_dir(tmp_path, _CONFIG, arrays), num_samples=1
        )
    with pytest.raises(ValueError, match="ZeroDivisionError: num_steps"):
        onnxsim.run_pass(
            PASS,
            _weights_model(_arrays(_CONFIG)),
            config=json.dumps(_CONFIG),
            num_steps=0,
        )
    # The wrapper re-raises the Python original's exception type.
    (tmp_path / "z").mkdir()
    with pytest.raises(ZeroDivisionError):
        reconstruct_qwen_drive_planning_expert(
            _ckpt_dir(tmp_path / "z", _CONFIG, _arrays(_CONFIG)),
            num_samples=1,
            num_steps=0,
        )
    with pytest.raises(ValueError, match="trajectory_scale"):
        onnxsim.run_pass(
            PASS,
            _weights_model(_arrays(_CONFIG)),
            config=json.dumps({**_CONFIG, "trajectory_scale": [1.0]}),
        )
