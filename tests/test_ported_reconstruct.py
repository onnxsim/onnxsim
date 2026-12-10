"""Tests for the C++ ports in ``onnxsim/ported_reconstruct.cpp``:
``reconstruct_hf_llama_family`` (onnxsim/hf_reconstruct.py) and
``reconstruct_qwen3_5_language_model`` / ``reconstruct_qwen3_5_vision_encoder``
(onnxsim/qwen3_5_reconstruct.py), through the pass registry and the Python
wrappers that now delegate to them. Numerical correctness against independent
numpy references is covered by tests/test_hf_reconstruct.py and
tests/test_qwen3_5_reconstruct.py."""

import json
import struct

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper, parser
from onnx.reference import ReferenceEvaluator

import onnxsim
from onnxsim.gguf_reconstruct import UnsupportedArchitectureError
from onnxsim.hf_reconstruct import _index_safetensors_checkpoint, reconstruct_hf_graph
from onnxsim.qwen3_5_reconstruct import (
    reconstruct_qwen3_5_language_model,
    reconstruct_qwen3_5_vision_encoder,
)

RNG = np.random.default_rng(0)

_NP_DTYPE = {"F32": "<f4", "F16": "<f2", "I8": "i1"}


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


def _hf_config(**overrides):
    config = {
        "model_type": "llama",
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 12,
        "vocab_size": 10,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    config.update(overrides)
    return config


def _hf_arrays(config, lm_head=True):
    hidden, inter = config["hidden_size"], config["intermediate_size"]
    head_dim = config.get("head_dim") or hidden // config["num_attention_heads"]
    q_out = config["num_attention_heads"] * head_dim
    kv_out = config.get("num_key_value_heads", 2) * head_dim

    def w(*shape):
        return RNG.standard_normal(shape).astype(np.float32) * 0.3

    arrays = {
        "model.embed_tokens.weight": w(config["vocab_size"], hidden),
        "model.norm.weight": 1.0 + w(hidden),
    }
    if lm_head:
        arrays["lm_head.weight"] = w(config["vocab_size"], hidden)
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        arrays.update(
            {
                f"{p}.input_layernorm.weight": 1.0 + w(hidden),
                f"{p}.post_attention_layernorm.weight": 1.0 + w(hidden),
                f"{p}.self_attn.q_proj.weight": w(q_out, hidden),
                f"{p}.self_attn.k_proj.weight": w(kv_out, hidden),
                f"{p}.self_attn.v_proj.weight": w(kv_out, hidden),
                f"{p}.self_attn.o_proj.weight": w(hidden, q_out),
                f"{p}.mlp.gate_proj.weight": w(inter, hidden),
                f"{p}.mlp.up_proj.weight": w(inter, hidden),
                f"{p}.mlp.down_proj.weight": w(hidden, inter),
            }
        )
        if config["model_type"] == "qwen3":
            arrays[f"{p}.self_attn.q_norm.weight"] = 1.0 + w(head_dim)
            arrays[f"{p}.self_attn.k_norm.weight"] = 1.0 + w(head_dim)
    return arrays


def _ops(m):
    return [n.op_type for n in m.graph.node]


def _hf_dir(tmp_path, config, arrays, dtypes=None):
    hf_dir = tmp_path / "ckpt"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(config))
    _write_safetensors(str(hf_dir / "model.safetensors"), arrays, dtypes)
    return str(hf_dir)


@pytest.mark.parametrize("model_type", ["llama", "qwen3"])
def test_hf_pass_equals_python_wrapper(tmp_path, model_type):
    """run_pass on real FLOAT initializers builds byte-for-byte the model
    the Python wrapper builds from a safetensors checkpoint."""
    config = _hf_config(model_type=model_type, head_dim=4)
    arrays = _hf_arrays(config)
    result = onnxsim.run_pass(
        "reconstruct_hf_llama_family",
        _weights_model(arrays),
        config=json.dumps(config),
        batch_size=2,
        seq_len=3,
    )
    wrapped = reconstruct_hf_graph(
        _hf_dir(tmp_path, config, arrays), batch_size=2, seq_len=3
    )
    assert result.model.SerializeToString() == wrapped.SerializeToString()
    assert result.info["weights"][0] == "model.embed_tokens.weight"
    assert result.info["weights"][-1] == "lm_head.weight"
    assert ("q_norm" in " ".join(result.info["weights"])) == (model_type == "qwen3")
    assert result.model.graph.name == f"hf_{model_type}"
    assert _ops(result.model).count("Softmax") == 2

    # The built graph runs; tied/untied doesn't matter for that.
    ids = RNG.integers(0, config["vocab_size"], (2, 3)).astype(np.int64)
    pos = np.tile(np.arange(3, dtype=np.int64), (2, 1))
    (logits,) = ReferenceEvaluator(result.model).run(
        None, {"input_ids": ids, "position_ids": pos}
    )
    assert logits.shape == (2, 3, config["vocab_size"])
    assert np.isfinite(logits).all()


def test_hf_non_float_weights(tmp_path):
    """BF16 is upcast in the initializer bytes; other dtypes keep their own
    dtype behind a Cast-to-FLOAT node."""
    config = _hf_config(num_hidden_layers=1, tie_word_embeddings=True)
    arrays = _hf_arrays(config, lm_head=False)
    dtypes = {
        "model.norm.weight": "BF16",
        "model.layers.0.mlp.up_proj.weight": "F16",
    }
    model = reconstruct_hf_graph(_hf_dir(tmp_path, config, arrays, dtypes))
    inits = {t.name: t for t in model.graph.initializer}
    assert inits["model.norm.weight"].data_type == TensorProto.FLOAT
    assert inits["model.layers.0.mlp.up_proj.weight"].data_type == TensorProto.FLOAT16
    casts = [n for n in model.graph.node if n.op_type == "Cast"]
    assert [n.input[0] for n in casts] == [
        "position_ids",
        "model.layers.0.mlp.up_proj.weight",
    ]
    assert "lm_head.weight" not in inits


def test_hf_errors(tmp_path):
    config = _hf_config(num_local_experts=4)
    with pytest.raises(RuntimeError, match="num_local_experts=4"):
        onnxsim.run_pass(
            "reconstruct_hf_llama_family",
            _weights_model({}),
            config=json.dumps(config),
        )
    with pytest.raises(UnsupportedArchitectureError, match="'model.norm.weight'"):
        arrays = _hf_arrays(_hf_config())
        del arrays["model.norm.weight"]
        reconstruct_hf_graph(_hf_dir(tmp_path, _hf_config(), arrays))
    with pytest.raises(ValueError, match="hidden_size"):
        onnxsim.run_pass(
            "reconstruct_hf_llama_family",
            _weights_model({}),
            config=json.dumps({"model_type": "llama"}),
        )


def test_hf_undecodable_dtype_only_fails_when_used(tmp_path):
    config = _hf_config(num_hidden_layers=1)
    arrays = _hf_arrays(config)
    arrays["unused.scale"] = np.zeros(4, dtype=np.uint8)
    hf_dir = _hf_dir(tmp_path, config, arrays, {"unused.scale": "F8_E4M3"})
    reconstruct_hf_graph(hf_dir)  # unused: fine

    entries = _index_safetensors_checkpoint(hf_dir)
    entries["lm_head.weight"].dtype = "F8_E4M3"
    from onnxsim.hf_reconstruct import _reconstruct_llama_family_hf

    with pytest.raises(UnsupportedArchitectureError, match="'F8_E4M3'"):
        _reconstruct_llama_family_hf(config, entries, 1, 2)


def _text_config():
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 12,
        "vocab_size": 9,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "rope_parameters": {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 0, 0],
        },
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 3,
    }


def _text_arrays(prefix="model.language_model."):
    def w(*shape):
        return RNG.standard_normal(shape).astype(np.float32) * 0.3

    arrays = {
        f"{prefix}embed_tokens.weight": w(9, 8),
        f"{prefix}norm.weight": w(8),
        "lm_head.weight": w(9, 8),
    }
    for i in range(2):
        p = f"{prefix}layers.{i}"
        arrays.update(
            {
                f"{p}.input_layernorm.weight": w(8),
                f"{p}.post_attention_layernorm.weight": w(8),
                f"{p}.mlp.gate_proj.weight": w(12, 8),
                f"{p}.mlp.up_proj.weight": w(12, 8),
                f"{p}.mlp.down_proj.weight": w(8, 12),
            }
        )
    la = f"{prefix}layers.0.linear_attn"
    arrays.update(
        {
            f"{la}.in_proj_qkv.weight": w(8, 8),
            f"{la}.in_proj_z.weight": w(4, 8),
            f"{la}.in_proj_b.weight": w(2, 8),
            f"{la}.in_proj_a.weight": w(2, 8),
            f"{la}.conv1d.weight": w(8, 1, 3),
            f"{la}.A_log": w(2),
            f"{la}.dt_bias": w(2),
            f"{la}.norm.weight": 1.0 + w(2),
            f"{la}.out_proj.weight": w(8, 4),
        }
    )
    sa = f"{prefix}layers.1.self_attn"
    arrays.update(
        {
            f"{sa}.q_proj.weight": w(16, 8),
            f"{sa}.k_proj.weight": w(4, 8),
            f"{sa}.v_proj.weight": w(4, 8),
            f"{sa}.q_norm.weight": w(4),
            f"{sa}.k_norm.weight": w(4),
            f"{sa}.o_proj.weight": w(8, 8),
        }
    )
    return arrays


def test_qwen3_5_language_model_pass_equals_python_wrapper(tmp_path):
    config, arrays = _text_config(), _text_arrays()
    result = onnxsim.run_pass(
        "reconstruct_qwen3_5_language_model",
        _weights_model(arrays),
        config=json.dumps(config),
        batch_size=1,
        seq_len=3,
    )
    hf_dir = _hf_dir(tmp_path, {}, arrays)
    wrapped = reconstruct_qwen3_5_language_model(
        config, _index_safetensors_checkpoint(hf_dir), batch_size=1, seq_len=3
    )
    assert result.model.SerializeToString() == wrapped.SerializeToString()
    # Untied: the token embedding is not part of this graph (its input is
    # inputs_embeds).
    assert sorted(result.info["weights"]) == sorted(
        n for n in arrays if not n.endswith("embed_tokens.weight")
    )
    ops = _ops(result.model)
    assert ops.count("Conv") == 1 and ops.count("Softmax") == 1
    assert ops.count("Tile") == 2  # linear_num_value_heads / key_heads == 2

    embeds = RNG.standard_normal((1, 3, 8)).astype(np.float32)
    pos = np.tile(np.arange(3, dtype=np.int64), (3, 1, 1))
    (logits,) = ReferenceEvaluator(result.model).run(
        None, {"inputs_embeds": embeds, "position_ids": pos}
    )
    assert logits.shape == (1, 3, 9) and np.isfinite(logits).all()


def test_qwen3_5_language_model_custom_prefix_and_errors():
    config = _text_config()
    arrays = _text_arrays("lm.")
    result = onnxsim.run_pass(
        "reconstruct_qwen3_5_language_model",
        _weights_model(arrays),
        config=json.dumps(config),
        seq_len=2,
        key_prefix="lm.",
    )
    assert all(n in arrays for n in result.info["weights"])

    config["layer_types"][1] = "mamba"
    with pytest.raises(RuntimeError, match=r"unknown layer_types\[1\]='mamba'"):
        onnxsim.run_pass(
            "reconstruct_qwen3_5_language_model",
            _weights_model(arrays),
            config=json.dumps(config),
            key_prefix="lm.",
        )


def _vision_config():
    return {
        "model_type": "qwen3_5_vision",
        "hidden_size": 8,
        "depth": 1,
        "num_heads": 2,
        "patch_size": 2,
        "temporal_patch_size": 1,
        "in_channels": 1,
        "spatial_merge_size": 2,
        "out_hidden_size": 6,
        "num_position_embeddings": 16,
        "rope_parameters": {"rope_theta": 10000.0},
    }


def _vision_arrays(prefix="model.visual."):
    def w(*shape):
        return RNG.standard_normal(shape).astype(np.float32) * 0.3

    arrays = {
        "patch_embed.proj.weight": w(8, 1, 1, 2, 2),
        "patch_embed.proj.bias": w(8),
        "pos_embed.weight": w(16, 8),
        "blocks.0.norm1.weight": 1.0 + w(8),
        "blocks.0.norm1.bias": w(8),
        "blocks.0.norm2.weight": 1.0 + w(8),
        "blocks.0.norm2.bias": w(8),
        "blocks.0.attn.qkv.weight": w(24, 8),
        "blocks.0.attn.qkv.bias": w(24),
        "blocks.0.attn.proj.weight": w(8, 8),
        "blocks.0.attn.proj.bias": w(8),
        "blocks.0.mlp.linear_fc1.weight": w(16, 8),
        "blocks.0.mlp.linear_fc1.bias": w(16),
        "blocks.0.mlp.linear_fc2.weight": w(8, 16),
        "blocks.0.mlp.linear_fc2.bias": w(8),
        "merger.norm.weight": 1.0 + w(8),
        "merger.norm.bias": w(8),
        "merger.linear_fc1.weight": w(32, 32),
        "merger.linear_fc1.bias": w(32),
        "merger.linear_fc2.weight": w(6, 32),
        "merger.linear_fc2.bias": w(6),
    }
    return {prefix + k: v for k, v in arrays.items()}


def test_qwen3_5_vision_encoder_pass_equals_python_wrapper(tmp_path):
    config, arrays = _vision_config(), _vision_arrays()
    result = onnxsim.run_pass(
        "reconstruct_qwen3_5_vision_encoder",
        _weights_model(arrays),
        config=json.dumps(config),
        grid_thw=[1, 4, 2],
    )
    hf_dir = _hf_dir(tmp_path, {}, arrays)
    wrapped = reconstruct_qwen3_5_vision_encoder(
        config, _index_safetensors_checkpoint(hf_dir), grid_thw=(1, 4, 2)
    )
    assert result.model.SerializeToString() == wrapped.SerializeToString()
    assert sorted(result.info["weights"]) == sorted(arrays)

    pixels = RNG.standard_normal((8, 4)).astype(np.float32)
    (embeds,) = ReferenceEvaluator(result.model).run(None, {"pixel_values": pixels})
    assert embeds.shape == (2, 6) and np.isfinite(embeds).all()

    with pytest.raises(UnsupportedArchitectureError, match="got t=2"):
        reconstruct_qwen3_5_vision_encoder(
            config, _index_safetensors_checkpoint(hf_dir), grid_thw=(2, 4, 4)
        )
    with pytest.raises(RuntimeError, match="spatial_merge_size=2"):
        onnxsim.run_pass(
            "reconstruct_qwen3_5_vision_encoder",
            _weights_model(arrays),
            config=json.dumps(config),
            grid_thw=[1, 3, 4],
        )


def test_passes_are_listed():
    passes = {p["name"]: p for p in onnxsim.list_passes()}
    for name in (
        "reconstruct_hf_llama_family",
        "reconstruct_qwen3_5_language_model",
        "reconstruct_qwen3_5_vision_encoder",
    ):
        assert passes[name]["model_inputs"] == ["weights"]
