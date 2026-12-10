"""Tests for the C++ ``gguf_reconstruct`` pass (onnxsim/ported_gguf_reconstruct.cpp)
-- the port of :func:`onnxsim.reconstruct_gguf_graph` -- through
:func:`onnxsim.run_pass` (both ways of handing it the GGUF: a path, and the
file's bytes in a container model, the form the WebAssembly binding uses)
and through the Python wrapper, which now delegates to it.

Numerical correctness of the reconstructed graphs against independent numpy
references is covered by test_gguf_reconstruct.py / test_gpt_oss_reconstruct.py
(which go through the same wrapper); this file covers the pass's own
contract.
"""

import struct

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper, parser

import onnxsim
from onnxsim.gguf_reconstruct import UnsupportedArchitectureError

GGML_F32 = 0
GGML_Q8_0 = 8


def _s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key, value):
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, float):
        return _s(key) + struct.pack("<If", 6, value)
    return _s(key) + struct.pack("<II", 4, value)


def _gguf_bytes(kvs, tensors):
    """A GGUF v3 file. ``tensors``: name -> float32 array (written as F32) or
    (shape, ggml_type, raw block bytes)."""
    infos, blobs, offset = b"", [], 0
    for name, t in tensors.items():
        if isinstance(t, np.ndarray):
            shape, gtype, raw = list(t.shape), GGML_F32, t.astype("<f4").tobytes()
        else:
            shape, gtype, raw = t
        infos += _s(name) + struct.pack("<I", len(shape))
        infos += b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<IQ", gtype, offset)
        blobs.append((offset, raw))
        offset = (offset + len(raw) + 31) // 32 * 32
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    head += b"".join(_kv(k, v) for k, v in kvs.items()) + infos
    start = (len(head) + 31) // 32 * 32
    data = bytearray(start + offset)
    data[: len(head)] = head
    for off, raw in blobs:
        data[start + off : start + off + len(raw)] = raw
    return bytes(data)


def _llama(rng, arch="llama", n_layer=2, tied=False, q8_embedding=False):
    n_embd, n_head, n_head_kv, n_ff, vocab = 32, 4, 2, 16, 11
    kvs = {
        "general.architecture": arch,
        f"{arch}.embedding_length": n_embd,
        f"{arch}.block_count": n_layer,
        f"{arch}.feed_forward_length": n_ff,
        f"{arch}.attention.head_count": n_head,
        f"{arch}.attention.head_count_kv": n_head_kv,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-6,
        f"{arch}.rope.freq_base": 500000.0,
    }
    hd = n_embd // n_head

    def w(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    t = {}
    if q8_embedding:
        # Q8_0: per 32 elements, an fp16 scale then 32 int8 codes.
        blocks = vocab * n_embd // 32
        raw = b"".join(
            np.float16(0.05).tobytes()
            + rng.integers(-127, 128, 32, dtype=np.int8).tobytes()
            for _ in range(blocks)
        )
        t["token_embd.weight"] = ([vocab, n_embd], GGML_Q8_0, raw)
    else:
        t["token_embd.weight"] = w(vocab, n_embd)
    for i in range(n_layer):
        p = f"blk.{i}"
        t[f"{p}.attn_norm.weight"] = w(n_embd)
        t[f"{p}.attn_q.weight"] = w(n_embd, n_embd)
        t[f"{p}.attn_q.bias"] = w(n_embd)
        t[f"{p}.attn_k.weight"] = w(n_head_kv * hd, n_embd)
        t[f"{p}.attn_v.weight"] = w(n_head_kv * hd, n_embd)
        t[f"{p}.attn_output.weight"] = w(n_embd, n_embd)
        t[f"{p}.ffn_norm.weight"] = w(n_embd)
        t[f"{p}.ffn_gate.weight"] = w(n_ff, n_embd)
        t[f"{p}.ffn_up.weight"] = w(n_ff, n_embd)
        t[f"{p}.ffn_down.weight"] = w(n_embd, n_ff)
    t["output_norm.weight"] = w(n_embd)
    if not tied:
        t["output.weight"] = w(vocab, n_embd)
    return kvs, t


def _gpt_oss(rng):
    a = "gpt-oss"
    n_embd, n_head, n_head_kv, hd, n_ff, n_exp, vocab = 12, 4, 2, 8, 8, 3, 9
    kvs = {
        "general.architecture": a,
        f"{a}.embedding_length": n_embd,
        f"{a}.block_count": 2,
        f"{a}.expert_feed_forward_length": n_ff,
        f"{a}.attention.head_count": n_head,
        f"{a}.attention.head_count_kv": n_head_kv,
        f"{a}.attention.key_length": hd,
        f"{a}.attention.value_length": hd,
        f"{a}.expert_count": n_exp,
        f"{a}.expert_used_count": 2,
        f"{a}.attention.sliding_window": 3,
        f"{a}.rope.freq_base": 150000.0,
        f"{a}.rope.scaling.type": "yarn",
        f"{a}.rope.scaling.factor": 32.0,
        f"{a}.rope.scaling.original_context_length": 4096,
    }

    def w(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    t = {"token_embd.weight": w(vocab, n_embd)}
    for i in range(2):
        p = f"blk.{i}"
        t[f"{p}.attn_norm.weight"] = w(n_embd)
        t[f"{p}.attn_q.weight"] = w(n_head * hd, n_embd)
        t[f"{p}.attn_k.weight"] = w(n_head_kv * hd, n_embd)
        t[f"{p}.attn_v.weight"] = w(n_head_kv * hd, n_embd)
        t[f"{p}.attn_output.weight"] = w(n_embd, n_head * hd)
        t[f"{p}.attn_sinks.weight"] = w(n_head)
        t[f"{p}.post_attention_norm.weight"] = w(n_embd)
        t[f"{p}.ffn_gate_inp.weight"] = w(n_exp, n_embd)
        t[f"{p}.ffn_gate_inp.bias"] = w(n_exp)
        t[f"{p}.ffn_gate_exps.weight"] = w(n_exp, n_ff, n_embd)
        t[f"{p}.ffn_up_exps.weight"] = w(n_exp, n_ff, n_embd)
        t[f"{p}.ffn_down_exps.weight"] = w(n_exp, n_embd, n_ff)
        t[f"{p}.ffn_gate_exps.bias"] = w(n_exp, n_ff)
        t[f"{p}.ffn_up_exps.bias"] = w(n_exp, n_ff)
        t[f"{p}.ffn_down_exps.bias"] = w(n_exp, n_embd)
    t["output_norm.weight"] = w(n_embd)
    t["output.weight"] = w(vocab, n_embd)
    return kvs, t


def _container(data):
    # helper rather than onnx.parser: the GGUF file's bytes must be the
    # initializer's raw_data verbatim, which the text format cannot express.
    t = helper.make_tensor("gguf", TensorProto.UINT8, [len(data)], data, raw=True)
    return helper.make_model(helper.make_graph([], "gguf", [], [], [t]))


def _write(tmp_path, name, kvs, tensors):
    path = tmp_path / name
    path.write_bytes(_gguf_bytes(kvs, tensors))
    return str(path)


@pytest.mark.parametrize("builder", ["llama", "qwen2", "tied", "gpt-oss"])
def test_path_bytes_and_wrapper_agree(tmp_path, builder):
    rng = np.random.default_rng(0)
    if builder == "gpt-oss":
        kvs, tensors = _gpt_oss(rng)
    elif builder == "tied":
        kvs, tensors = _llama(rng, "mistral", tied=True)
    else:
        kvs, tensors = _llama(rng, builder)
    path = _write(tmp_path, "m.gguf", kvs, tensors)

    by_path = onnxsim.run_pass(
        "gguf_reconstruct", onnx.ModelProto(), gguf_path=path, batch_size=2, seq_len=5
    )
    by_bytes = onnxsim.run_pass(
        "gguf_reconstruct",
        _container(open(path, "rb").read()),
        batch_size=2,
        seq_len=5,
    )
    wrapped, skipped = onnxsim.reconstruct_gguf_graph(path, batch_size=2, seq_len=5)

    assert by_path.info == by_bytes.info == {"skipped": []}
    assert skipped == []
    assert by_path.model.SerializeToString() == by_bytes.model.SerializeToString()
    assert wrapped.SerializeToString() == by_path.model.SerializeToString()

    m = wrapped
    onnx.checker.check_model(m)
    assert m.ir_version == 8
    assert [(o.domain, o.version) for o in m.opset_import] == [
        ("", 17),
        ("com.microsoft", 1),
    ]
    assert [i.name for i in m.graph.input] == ["input_ids", "position_ids"]
    dims = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    assert dims == [2, 5, tensors["token_embd.weight"].shape[0]]
    inits = {t.name: t for t in m.graph.initializer}
    for name, value in tensors.items():
        np.testing.assert_array_equal(numpy_helper.to_array(inits[name]), value)
    ops = [n.op_type for n in m.graph.node]
    if builder == "gpt-oss":
        assert ops.count("MoE") == 2 and "Softmax" not in ops
    else:
        assert ops.count("Softmax") == 2 and "MoE" not in ops
    if builder == "tied":
        assert "output.weight" not in inits
        assert m.graph.node[-2].input == ["token_embd.weight"]


def test_quantized_weights_hydrate_like_import_gguf_weights(tmp_path):
    rng = np.random.default_rng(1)
    kvs, tensors = _llama(rng, n_layer=0, q8_embedding=True)
    path = _write(tmp_path, "q.gguf", kvs, tensors)
    model, skipped = onnxsim.reconstruct_gguf_graph(path, seq_len=3)
    assert skipped == []

    # The same tensor pulled into a one-initializer graph by the public
    # import_gguf_weights.
    holder = parser.parse_model(
        """<ir_version: 8, opset_import: ["" : 17]>
        g (float[11, 32] x) => (float[11, 32] y) { y = Identity(x) }"""
    )
    holder.graph.initializer.append(
        numpy_helper.from_array(np.zeros((11, 32), np.float32), "token_embd.weight")
    )
    hydrated, _ = onnxsim.import_gguf_weights(holder, path)
    (expected,) = [
        t for t in hydrated.graph.initializer if t.name == "token_embd.weight"
    ]
    (got,) = [t for t in model.graph.initializer if t.name == "token_embd.weight"]
    assert got.data_type == TensorProto.FLOAT
    assert got.raw_data == expected.raw_data


def test_unused_undecodable_tensor_is_reported_skipped(tmp_path):
    rng = np.random.default_rng(2)
    kvs, tensors = _llama(rng, n_layer=1)
    tensors["extra.iq2"] = ([256], 16, bytes(66))  # IQ2_XXS: no decoder
    path = _write(tmp_path, "s.gguf", kvs, tensors)
    _, skipped = onnxsim.reconstruct_gguf_graph(path, seq_len=2)
    assert skipped == ["extra.iq2"]
    result = onnxsim.run_pass(
        "gguf_reconstruct", _container(open(path, "rb").read()), seq_len=2
    )
    assert result.info == {"skipped": ["extra.iq2"]}


def test_errors_keep_their_python_types(tmp_path):
    rng = np.random.default_rng(3)
    kvs, tensors = _llama(rng)

    bad = dict(kvs, **{"general.architecture": "gpt2"})
    path = _write(tmp_path, "a.gguf", bad, tensors)
    with pytest.raises(UnsupportedArchitectureError, match="'gpt2' has no graph"):
        onnxsim.reconstruct_gguf_graph(path)
    # Through run_pass the type is carried as a message prefix.
    with pytest.raises(RuntimeError, match="^UnsupportedArchitectureError: "):
        onnxsim.run_pass("gguf_reconstruct", onnx.ModelProto(), gguf_path=path)

    no_key = {k: v for k, v in kvs.items() if k != "llama.block_count"}
    path = _write(tmp_path, "b.gguf", no_key, tensors)
    with pytest.raises(KeyError, match="llama.block_count"):
        onnxsim.reconstruct_gguf_graph(path)

    missing = {k: v for k, v in tensors.items() if k != "blk.1.ffn_up.weight"}
    path = _write(tmp_path, "c.gguf", kvs, missing)
    with pytest.raises(UnsupportedArchitectureError, match="blk.1.ffn_up.weight"):
        onnxsim.reconstruct_gguf_graph(path)

    zero_kv = dict(kvs, **{"llama.attention.head_count_kv": 0})
    path = _write(tmp_path, "d.gguf", zero_kv, tensors)
    with pytest.raises(ZeroDivisionError):
        onnxsim.reconstruct_gguf_graph(path)

    path = _write(tmp_path, "e.gguf", kvs, tensors)
    with pytest.raises(RuntimeError, match="bad magic"):
        onnxsim.run_pass("gguf_reconstruct", _container(b"not a gguf file"))
    with pytest.raises(ValueError, match="not both"):
        onnxsim.run_pass(
            "gguf_reconstruct", _container(open(path, "rb").read()), gguf_path=path
        )
    with pytest.raises(ValueError, match="exactly one UINT8"):
        onnxsim.run_pass("gguf_reconstruct", onnx.ModelProto())


def test_listed_with_options():
    (info,) = [p for p in onnxsim.list_passes() if p["name"] == "gguf_reconstruct"]
    assert info["model_inputs"] == ["gguf"]
    assert {o["name"]: o["default"] for o in info["options"]} == {
        "gguf_path": "",
        "batch_size": 1,
        "seq_len": 8,
    }
