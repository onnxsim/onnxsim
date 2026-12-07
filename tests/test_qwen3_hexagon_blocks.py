"""Qwen3 row-block ONNX programs for onnx-remote's Hexagon worker (scripts/android/tinygrad_hexagon_bridge/qwen3), on a small
random Qwen3 (no checkpoint): the fp32 graph against llm_reference over a prefill block and a decode block with the KV caches
carried as recurrent state, the int4 forms (one term, two terms, precomputed codes), the GPTQ layer capture, and the draft cap
of the speculative loop."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BRIDGE = os.path.join(HERE, "..", "scripts", "android", "tinygrad_hexagon_bridge")
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "axera"))
sys.path.insert(0, os.path.join(BRIDGE, "qwen3"))
sys.path.insert(0, os.path.join(BRIDGE, "plamo3"))

ort = pytest.importorskip("onnxruntime")
import export_blocks as E  # noqa: E402
import gptq as Q  # noqa: E402
import llm_reference as R  # noqa: E402
import run_phone_spec as S  # noqa: E402

# K of every layer matrix (hidden, nh * hd, intermediate) a multiple of the 128-row int4 group
CFG = {
    "model_type": "qwen3",
    "num_hidden_layers": 2,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}
ROWS, CACHE = 8, 16


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    H, inter, nh, nkv, hd = 128, 256, 4, 2, 32
    w = {
        "model.embed_tokens.weight": rng.standard_normal((64, H)),
        "model.norm.weight": 1 + 0.1 * rng.standard_normal(H),
    }
    shapes = {
        "input_layernorm.weight": (H,),
        "post_attention_layernorm.weight": (H,),
        "self_attn.q_norm.weight": (hd,),
        "self_attn.k_norm.weight": (hd,),
        "self_attn.q_proj.weight": (nh * hd, H),
        "self_attn.k_proj.weight": (nkv * hd, H),
        "self_attn.v_proj.weight": (nkv * hd, H),
        "self_attn.o_proj.weight": (H, nh * hd),
        "mlp.gate_proj.weight": (inter, H),
        "mlp.up_proj.weight": (inter, H),
        "mlp.down_proj.weight": (H, inter),
    }
    for li in range(2):
        for name, shp in shapes.items():
            a = rng.standard_normal(shp)
            a = 1 + 0.1 * a if name.endswith("norm.weight") else a / np.sqrt(shp[-1])
            w[f"model.layers.{li}.{name}"] = a
    return R.Model(CFG, {k: np.asarray(v, np.float32) for k, v in w.items()})


def run_blocks(path, m, steps):
    """steps: [(tokens, p0)]; the caches go from one step's next_past_* outputs to the next step's past_* inputs"""
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    past = [i.name for i in sess.get_inputs() if i.name.startswith("past_")]
    cache = {n: np.zeros((m.nkv, CACHE, m.hd), np.float32) for n in past}
    outs = []
    for toks, p0 in steps:
        hid, pos, mask, wsel, wmask = S.block_inputs(m.embed(toks), p0, ROWS, CACHE)
        feed = {
            "hidden": hid,
            "position_ids": pos,
            "attn_mask": mask,
            "wsel": wsel,
            "wmask": wmask,
            **cache,
        }
        r = sess.run(None, feed)
        cache = {n: r[1 + k] for k, n in enumerate(past)}
        outs.append(r[0][: len(toks)])
    return outs


STEPS = [([3, 17, 5, 40, 9], 0), ([22], 5), ([8], 6)]


def test_fp32_blocks_match_reference(model, tmp_path):
    path = E.build_block(
        model, range(2), str(tmp_path / "b.onnx"), CACHE, ROWS, terms=0
    )
    got = run_blocks(path, model, STEPS)
    ids = [t for toks, _ in STEPS for t in toks]
    _, hs = model.forward_full(ids)
    at = 0
    for (toks, _), g in zip(STEPS, got):
        ref = hs[2][at : at + len(toks)]
        assert np.abs(g - ref).max() / np.abs(ref).max() < 1e-5
        at += len(toks)


def test_two_int4_terms_beat_one(model, tmp_path):
    ref = run_blocks(
        E.build_block(model, range(2), str(tmp_path / "f.onnx"), CACHE, ROWS, terms=0),
        model,
        STEPS[:1],
    )[0]
    err = {}
    for t in (1, 2):
        got = run_blocks(
            E.build_block(
                model, range(2), str(tmp_path / f"t{t}.onnx"), CACHE, ROWS, terms=t
            ),
            model,
            STEPS[:1],
        )[0]
        err[t] = np.abs(got - ref).max() / np.abs(ref).max()
    assert err[2] < err[1] / 4, err


def test_fused_terms_are_the_same_sum(model, tmp_path, monkeypatch):
    """--fuse-terms: one MatMul of [x, x] with both terms' codes stacked along K gives the two-term sum; a matrix whose
    stacked K is over the int4 kernel's limit (down_proj here, K 256 -> 512) keeps its two MatMuls"""
    import onnx

    monkeypatch.setattr(E, "Q4_MAX_K", 256 * 2 - 1)

    def build(name, fuse):
        path = E.build_block(
            model, range(2), str(tmp_path / name), CACHE, ROWS, terms=2, fuse_terms=fuse
        )
        n = sum(nd.op_type == "MatMul" for nd in onnx.load(path).graph.node)
        return run_blocks(path, model, STEPS), n

    (a, na), (b, nb) = build("t2.onnx", False), build("t2f.onnx", True)
    assert na - nb == 2 * 6  # per layer: q, k, v, o, gate, up fused; down not
    for x, y in zip(a, b):
        assert np.abs(x - y).max() / np.abs(x).max() < 1e-5


def test_quant_g128_round_trip():
    rng = np.random.default_rng(1)
    B = rng.standard_normal((256, 64)).astype(np.float32)
    q, s = E.quant_g128(B)
    assert q.dtype == np.int8 and q.min() >= -8 and q.max() <= 7 and s.shape == (2, 64)
    # each group's largest weight is a full-scale code: the round-to-nearest error is at most half a step
    assert np.all(np.abs(E.dequant_g128(q, s) - B) <= s.repeat(128, axis=0) / 2 + 1e-6)


def test_qdir_codes_give_the_same_graph(model, tmp_path):
    """export_blocks --qdir with codes equal to its own rounding (gptq.py's npz layout) reproduces the one-term graph"""
    qdir = tmp_path / "q"
    qdir.mkdir()
    for li in range(2):
        lw = model.layer_weights(li)
        res = {}
        for k in Q.KEYS:
            q, s = E.quant_g128(np.ascontiguousarray(lw[k].T, np.float32))
            res[k + "_q"], res[k + "_s"] = q.T, s  # npz codes are [out, in]
        np.savez(qdir / f"{li:02d}.npz", **res)
    a = run_blocks(
        E.build_block(model, range(2), str(tmp_path / "a.onnx"), CACHE, ROWS, terms=1),
        model,
        STEPS[:1],
    )[0]
    b = run_blocks(
        E.build_block(
            model,
            range(2),
            str(tmp_path / "b.onnx"),
            CACHE,
            ROWS,
            terms=1,
            qdir=str(qdir),
        ),
        model,
        STEPS[:1],
    )[0]
    np.testing.assert_array_equal(a, b)


def test_gptq_layer_capture_matches_reference(model):
    ids = [3, 17, 5, 40, 9, 22]
    _, hs = model.forward_full(ids)
    h = model.embed(ids)
    for li in range(2):
        h, cap = Q.layer_capture(model, li, h)
        assert np.abs(h - hs[li + 1]).max() / np.abs(hs[li + 1]).max() < 1e-5
        assert cap["down"].shape == (len(ids), CFG["intermediate_size"])


def test_max_drafts_caps_the_drafts_and_keeps_greedy():
    """a fake model that continues 0,1,2,...,9,0,1,...: prompt lookup drafts the whole cycle; max_drafts caps each pass"""
    V = 10

    def block(tokens, p0):
        lg = np.zeros((len(tokens), V))
        for i, t in enumerate(tokens):
            lg[i, (t + 1) % V] = 1.0
        return lg

    seen = []

    def on_pass(i, fed, nd, k, new, dt):
        seen.append(nd)

    ids = list(range(V)) + [0, 1]
    out, passes, accepted, drafted = S.generate(
        block, ids, 32, 128, 20, spec=True, on_pass=on_pass, max_drafts=3
    )
    assert out == [(2 + i) % V for i in range(20)]
    assert max(seen) <= 3 and accepted > 0
    plain, _, _, _ = S.generate(block, ids, 32, 128, 20, spec=False)
    assert plain == out
