"""Tests for onnxsim.pocketrl: PocketRL's Dr. GRPO + ActGRA update as an ONNX step graph."""

from __future__ import annotations

import math

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

from onnxsim import pocketrl

ort = pytest.importorskip("onnxruntime")

V, T, B, D, H = 11, 6, 4, 8, 16


def _model(seed: int = 0, hidden: int = H) -> onnx.ModelProto:
    """A minimal causal-LM-shaped graph: tokens -> embedding -> LN -> MLP -> lm_head."""
    model = parser.parse_model(
        f"""
        <ir_version: 8, opset_import: ["" : 17]>
        lm (int64[B, {T}] tokens) => (float[B, {T}, {V}] logits) {{
            e = Gather (wte, tokens)
            n = LayerNormalization <axis = -1> (e, ln_scale, ln_bias)
            u = MatMul (n, w_up)
            r = Relu (u)
            d = MatMul (r, w_down)
            h = Add (e, d)
            logits = MatMul (h, lm_head)
        }}
        """
    )
    rng = np.random.default_rng(seed)
    inits = {
        "wte": rng.standard_normal((V, D)).astype(np.float32),
        "ln_scale": (1 + 0.1 * rng.standard_normal(D)).astype(np.float32),
        "ln_bias": (0.1 * rng.standard_normal(D)).astype(np.float32),
        "w_up": (rng.standard_normal((D, hidden)) / math.sqrt(D)).astype(np.float32),
        "w_down": (rng.standard_normal((hidden, D)) / math.sqrt(hidden)).astype(
            np.float32
        ),
        "lm_head": (rng.standard_normal((D, V)) / math.sqrt(D)).astype(np.float32),
    }
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in inits.items()
    )
    return model


def _batch(seed: int = 1):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, V, (B, T)).astype(np.int64)
    onehot = np.zeros((B, T, V), np.float32)
    mask = np.zeros((B, T), np.float32)
    for r in range(B):
        for t in range(2, T - 1):
            onehot[r, t, tokens[r, t + 1]] = 1.0
            mask[r, t] = 1.0
    adv = rng.standard_normal((B, 1)).astype(np.float32)
    return tokens, onehot, mask, adv


class _Runner:
    def __init__(self, step: pocketrl.PolicyStep, forward: onnx.ModelProto):
        self.step = step
        self.sess = ort.InferenceSession(step.model.SerializeToString())
        self.names = [o.name for o in step.model.graph.output]
        inits = {t.name: numpy_helper.to_array(t) for t in forward.graph.initializer}
        self.state = {
            n: inits[n].astype(np.float32) if n in inits else np.zeros(s, np.float32)
            for n, s in step.state_shapes.items()
        }

    def __call__(
        self, rollout_lp, bases=None, state=None, lr=1e-2, t=1, normalizer=8.0
    ):
        tokens, onehot, mask, adv = _batch()
        feeds = {
            "tokens": tokens,
            "target_ids": onehot.argmax(-1),
            "rollout_logprobs": rollout_lp,
            "action_mask": mask,
            "advantages": adv,
            "normalizer": np.array([normalizer], np.float32),
            "lr": np.array([lr], np.float32),
            "bias_correction1": np.array([1 - pocketrl.BETAS[0] ** t], np.float32),
            "bias_correction2": np.array([1 - pocketrl.BETAS[1] ** t], np.float32),
        }
        feeds.update(state or self.state)
        feeds.update(bases or {})
        out = dict(zip(self.names, self.sess.run(None, feeds)))
        return {k: out[v] for k, v in self.step.outputs.items()}, {
            n: out[o] for n, o in self.step.state.items()
        }


def _random_bases(step: pocketrl.PolicyStep, seed: int = 3):
    rng = np.random.default_rng(seed)
    bases = {}
    for p in step.projected:
        q, _ = np.linalg.qr(rng.standard_normal((p.d_in, p.rank)))
        bases[p.basis] = q.T.astype(np.float32)
    return bases


def test_group_advantages():
    assert pocketrl.group_advantages([1.0, 0.0, 0.0, 1.0]) == [0.5, -0.5, -0.5, 0.5]
    grpo = pocketrl.group_advantages([1.0, 0.0], "grpo")
    assert grpo[0] == pytest.approx(0.5 / (0.5 + 1e-4))
    with pytest.raises(ValueError):
        pocketrl.group_advantages([1.0], "ppo")


def test_trainable_split():
    step = pocketrl.build_policy_step(
        _model(), batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    assert [p.weight for p in step.projected] == ["w_up", "w_down"]
    assert sorted(step.small) == ["ln_bias", "ln_scale"]
    assert [p.rank for p in step.projected] == [4, 4]
    # Row-wise Adam state, not full-matrix moments.
    assert step.state_shapes["w_up.actgra_momentum"] == (H, 4)
    assert step.state_shapes["w_up.actgra_variance"] == (H, 1)
    assert step.state_shapes["w_down.actgra_momentum"] == (D, 4)


def test_dense_gradient_matches_finite_differences():
    forward = _model()
    step = pocketrl.build_policy_step(
        forward, batch=B, seq=T, method="dense", frozen=["lm_head"], emit_gradients=True
    )
    run = _Runner(step, forward)
    out, _ = run(np.zeros((B, T), np.float32))
    # With rollout == current log-probs the (detached) correction is exactly 1.
    rollout = out["logprobs"]
    out, _ = run(rollout)
    _, _, mask, adv = _batch()
    # Reported in PocketRL's ratio form (ratio = 1, correction = 1 here).
    np.testing.assert_allclose(out["loss"], [-(adv * mask).sum() / 8.0], rtol=1e-6)

    def loss(state):
        o, _ = run(rollout, state=state)
        return float(-(adv * mask * o["logprobs"]).sum() / 8.0)

    rng = np.random.default_rng(5)
    for name in ["w_up", "w_down", "ln_scale", "ln_bias"]:
        grad = out[f"grad:{name}"]
        for _ in range(3):
            idx = tuple(int(rng.integers(0, d)) for d in grad.shape)
            eps = 1e-3
            plus, minus = dict(run.state), dict(run.state)
            plus[name] = plus[name].copy()
            minus[name] = minus[name].copy()
            plus[name][idx] += eps
            minus[name][idx] -= eps
            numeric = (loss(plus) - loss(minus)) / (2 * eps)
            assert grad[idx] == pytest.approx(numeric, abs=2e-4, rel=2e-2), (name, idx)


def test_actgra_projected_gradient_is_dense_gradient_in_basis():
    forward = _model()
    dense = pocketrl.build_policy_step(
        forward, batch=B, seq=T, method="dense", frozen=["lm_head"], emit_gradients=True
    )
    act = pocketrl.build_policy_step(
        forward, batch=B, seq=T, rank=4, frozen=["lm_head"], emit_gradients=True
    )
    rollout = np.full((B, T), -2.0, np.float32)
    d_out, _ = _Runner(dense, forward)(rollout)
    bases = _random_bases(act)
    a_out, _ = _Runner(act, forward)(rollout, bases=bases)
    for p in act.projected:
        expected = d_out[f"grad:{p.weight}"].T @ bases[p.basis].T  # dYᵀ X Qᵀ
        np.testing.assert_allclose(a_out[f"grad:{p.weight}"], expected, atol=1e-6)
    np.testing.assert_allclose(a_out["loss"], d_out["loss"], rtol=1e-6)


def test_actgra_dense_weight_gradient_is_never_computed():
    """The MatMul rule's dL/dW -- a batched ``Xᵀ dY`` of shape [B, d_in, d_out]
    summed over B -- is dead in an ActGRA graph and must be pruned."""

    def batched_weight_grads(model):
        inferred = onnx.shape_inference.infer_shapes(model)
        shapes = {
            tuple(d.dim_value for d in vi.type.tensor_type.shape.dim)
            for vi in inferred.graph.value_info
        }
        return shapes & {(B, D, H), (B, H, D)}

    forward = _model()
    act = pocketrl.build_policy_step(
        forward, batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    assert not batched_weight_grads(act.model)
    dense = pocketrl.build_policy_step(
        forward, batch=B, seq=T, method="dense", frozen=["lm_head"]
    )
    assert batched_weight_grads(dense.model) == {
        (B, D, H),
        (B, H, D),
    }  # the check can see one


def _reference_apply(grad, momentum, variance, weight, basis, clip, lr, step):
    """numpy port of pocketrl.actgra._ProjectedLinear.apply (fp32, no BF16
    remainder), in nn.Linear layout: grad/momentum [out, r], weight [out, in]."""
    beta1, beta2 = pocketrl.BETAS
    projected = grad * clip
    variance = beta2 * variance + (1 - beta2) * (projected**2).mean(
        axis=1, keepdims=True
    )
    momentum = beta1 * momentum + (1 - beta1) * projected
    corrected = momentum / (1 - beta1**step)
    denom = np.sqrt(variance / (1 - beta2**step)) + pocketrl.EPSILON
    update = -lr * math.sqrt(weight.shape[1] / basis.shape[0]) * (corrected / denom)
    return weight + update @ basis, momentum, variance


@pytest.mark.parametrize("max_grad_norm", [1.0, 1e-3])
def test_actgra_update_matches_pocketrl_reference(max_grad_norm):
    forward = _model()
    act = pocketrl.build_policy_step(
        forward,
        batch=B,
        seq=T,
        rank=4,
        frozen=["lm_head"],
        emit_gradients=True,
        max_grad_norm=max_grad_norm,
    )
    run = _Runner(act, forward)
    rng = np.random.default_rng(9)
    # Non-trivial optimizer state, as after a few updates.
    for p in act.projected:
        run.state[p.momentum] = (
            0.01 * rng.standard_normal(run.state[p.momentum].shape)
        ).astype(np.float32)
        run.state[p.variance] = (1e-4 * rng.random(run.state[p.variance].shape)).astype(
            np.float32
        )
    bases = _random_bases(act)
    out, nxt = run(np.full((B, T), -2.0, np.float32), bases=bases, lr=1e-2, t=3)
    norm = float(out["grad_norm"][0])
    squares = sum(
        float((out[f"grad:{n}"] ** 2).sum())
        for n in [p.weight for p in act.projected] + act.small
    )
    assert norm == pytest.approx(math.sqrt(squares), rel=1e-5)
    clip = min(1.0, max_grad_norm / max(norm, 1e-12))
    for p in act.projected:
        w_ref, m_ref, v_ref = _reference_apply(
            out[f"grad:{p.weight}"],
            run.state[p.momentum],
            run.state[p.variance],
            run.state[p.weight].T,
            bases[p.basis],
            clip,
            1e-2,
            3,
        )
        np.testing.assert_allclose(nxt[p.momentum], m_ref, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(nxt[p.variance], v_ref, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(nxt[p.weight], w_ref.T, rtol=1e-5, atol=1e-6)


def test_refit_basis_spans_activations_and_transports_momentum():
    rng = np.random.default_rng(0)
    width, rank = 12, 3
    subspace = np.linalg.qr(rng.standard_normal((width, rank)))[0].T  # [r, width]
    acts = rng.standard_normal((200, rank)) @ subspace
    sketch = pocketrl.ActivationSketch(rank, width, seed=1)
    sketch.add(acts[:120])
    sketch.add(
        np.concatenate([acts[120:], np.zeros((5, width))])
    )  # zero rows are skipped
    assert sketch.tokens == 200
    basis, _ = pocketrl.refit_basis(sketch.value, sketch.tokens, sketch.seed)
    np.testing.assert_allclose(basis @ basis.T, np.eye(rank), atol=1e-5)
    # Up to the 1e-3 jitter, the fitted basis spans the activation subspace.
    assert np.linalg.norm(subspace - (subspace @ basis.T) @ basis) < 5e-2

    old = np.linalg.qr(rng.standard_normal((width, rank)))[0].T.astype(np.float32)
    momentum = rng.standard_normal((5, rank)).astype(np.float32)
    new, moved = pocketrl.refit_basis(
        sketch.value, sketch.tokens, sketch.seed, old, momentum
    )
    np.testing.assert_allclose(moved, momentum @ (old @ new.T), rtol=1e-5, atol=1e-6)


def test_trainer_learns_a_constant_answer():
    """A few ActGRA updates make the policy prefer the rewarded token."""
    forward = _model(seed=4)
    trainer = pocketrl.ActGRATrainer(
        forward, batch=B, seq=T, rank=4, refresh=2, lr=3e-2, frozen=["lm_head"], seed=0
    )
    rng = np.random.default_rng(0)
    target, pos = 7, 2
    probs = []
    for _ in range(12):
        tokens = rng.integers(0, V, (B, T)).astype(np.int64)
        logits = trainer.forward(tokens)["logits"][:, pos].astype(np.float64)
        logp = (
            logits
            - np.log(
                np.exp(logits - logits.max(-1, keepdims=True)).sum(-1, keepdims=True)
            )
            - logits.max(-1, keepdims=True)
        )
        probs.append(float(np.exp(logp[:, target]).mean()))
        tokens[:, pos + 1] = [
            rng.choice(V, p=np.exp(row) / np.exp(row).sum()) for row in logp
        ]
        rewards = (tokens[:, pos + 1] == target).astype(float)
        rewards[0] = 1.0  # guarantee a nonzero advantage
        tokens[0, pos + 1] = target
        adv = np.array(pocketrl.group_advantages(list(rewards)), np.float32)
        onehot = np.zeros((B, T, V), np.float32)
        onehot[np.arange(B), pos, tokens[:, pos + 1]] = 1.0
        mask = np.zeros((B, T), np.float32)
        mask[:, pos] = 1.0
        rollout = np.zeros((B, T), np.float32)
        rollout[:, pos] = logp[np.arange(B), tokens[:, pos + 1]]
        if trainer.needs_refit:
            trainer.calibrate(tokens, np.ones((B, T), bool))
        out = trainer.update(tokens, onehot, rollout, mask, adv, normalizer=B)
        np.testing.assert_allclose(out["logprobs"][:, pos], rollout[:, pos], atol=1e-4)
    assert trainer.step_number == 12
    assert probs[-1] > 2 * probs[0]


def test_refit_required_before_update():
    trainer = pocketrl.ActGRATrainer(
        _model(), batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    tokens, onehot, mask, adv = _batch()
    with pytest.raises(RuntimeError, match="calibrate"):
        trainer.update(tokens, onehot, np.zeros((B, T)), mask, adv, normalizer=1.0)


def test_exported_rmsnorm_shapes_are_handled():
    """What torch.onnx.export emits for a Qwen/Llama RMSNorm: a no-op float32
    Cast, and Pow(x, 2) whose exponent is a Constant node."""
    model = parser.parse_model(
        f"""
        <ir_version: 8, opset_import: ["" : 17]>
        lm (int64[B, {T}] tokens) => (float[B, {T}, {V}] logits) {{
            e = Gather (wte, tokens)
            ef = Cast <to = 1> (e)
            two = Constant <value = float {{2.0}}> ()
            sq = Pow (ef, two)
            ms = ReduceMean <axes = [-1]> (sq)
            eps = Constant <value = float {{1e-6}}> ()
            mse = Add (ms, eps)
            rms = Sqrt (mse)
            x = Div (ef, rms)
            n = Mul (x, norm_weight)
            u = MatMul (n, w_up)
            r = Relu (u)
            logits = MatMul (r, w_out)
        }}
        """
    )
    rng = np.random.default_rng(0)
    inits = {
        "wte": rng.standard_normal((V, D)).astype(np.float32),
        "norm_weight": (1 + 0.1 * rng.standard_normal(D)).astype(np.float32),
        "w_up": (rng.standard_normal((D, H)) / math.sqrt(D)).astype(np.float32),
        "w_out": (rng.standard_normal((H, V)) / math.sqrt(H)).astype(np.float32),
    }
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in inits.items()
    )
    step = pocketrl.build_policy_step(
        model, batch=B, seq=T, method="dense", emit_gradients=True
    )
    assert step.small == ["norm_weight"]
    assert not any(
        "ef" in n.output for n in step.model.graph.node
    )  # the no-op Cast is gone
    run = _Runner(step, model)
    rollout = run(np.zeros((B, T), np.float32))[0]["logprobs"]
    out, _ = run(rollout)
    _, _, mask, adv = _batch()

    def loss(state):
        return float(
            -(adv * mask * run(rollout, state=state)[0]["logprobs"]).sum() / 8.0
        )

    for idx in [(0,), (3,), (D - 1,)]:
        plus, minus = dict(run.state), dict(run.state)
        plus["norm_weight"] = plus["norm_weight"].copy()
        minus["norm_weight"] = minus["norm_weight"].copy()
        plus["norm_weight"][idx] += 1e-3
        minus["norm_weight"][idx] -= 1e-3
        numeric = (loss(plus) - loss(minus)) / 2e-3
        assert out["grad:norm_weight"][idx] == pytest.approx(
            numeric, abs=2e-4, rel=2e-2
        )


def test_deduplicated_parameter_is_refused():
    model = _model()
    for node in model.graph.node:
        if node.op_type == "LayerNormalization":
            node.input[2] = (
                "ln_scale"  # bias tied to scale, as an exporter's dedup would
            )
    with pytest.raises(ValueError, match="deduplicated"):
        pocketrl.build_policy_step(model, batch=B, seq=T, rank=4, frozen=["lm_head"])


def test_large_model_path_matches(monkeypatch):
    """Models past protobuf's 2 GiB limit take the skeleton / external-data
    path everywhere. Force it with zero thresholds; results must not change."""
    forward = _model()
    rollout = np.full((B, T), -2.0, np.float32)
    kwargs = dict(batch=B, seq=T, rank=4, frozen=["lm_head"], emit_gradients=True)
    reference = pocketrl.build_policy_step(forward, simplify=True, **kwargs)
    bases = _random_bases(reference)
    expected, expected_state = _Runner(reference, forward)(rollout, bases=bases)

    monkeypatch.setattr(pocketrl, "_LARGE_TENSOR_BYTES", 0)
    monkeypatch.setattr(pocketrl, "_PROTO_LIMIT", 0)
    big = pocketrl.build_policy_step(forward, simplify=True, **kwargs)
    assert [p.weight for p in big.projected] == [p.weight for p in reference.projected]
    assert sorted(big.small) == sorted(reference.small)
    run_big = pocketrl._session(big.model)  # goes through a file with external data
    feeds = {
        "tokens": _batch()[0],
        "target_ids": _batch()[1].argmax(-1),
        "rollout_logprobs": rollout,
        "action_mask": _batch()[2],
        "advantages": _batch()[3],
        "normalizer": np.array([8.0], np.float32),
        "lr": np.array([1e-2], np.float32),
        "bias_correction1": np.array([1 - pocketrl.BETAS[0]], np.float32),
        "bias_correction2": np.array([1 - pocketrl.BETAS[1]], np.float32),
        **_Runner(big, forward).state,
        **bases,
    }
    names = [o.name for o in big.model.graph.output]
    got = dict(zip(names, run_big(feeds)))
    for key, out in big.outputs.items():
        np.testing.assert_allclose(got[out], expected[key], rtol=1e-5, atol=1e-7)
    for name, out in big.state.items():
        np.testing.assert_allclose(got[out], expected_state[name], rtol=1e-5, atol=1e-7)

    # The trainer's rollout model: frozen weights written straight from
    # ``forward`` to an external data file, never copied into a ModelProto.
    trainer = pocketrl.ActGRATrainer(
        forward, batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    trainer.calibrate(_batch()[0], np.ones((B, T), bool))
    assert set(trainer.bases) == {p.weight for p in trainer.step_graph.projected}
    big_logits = trainer.forward(_batch()[0])["logits"]
    monkeypatch.undo()
    small = pocketrl.ActGRATrainer(forward, batch=B, seq=T, rank=4, frozen=["lm_head"])
    np.testing.assert_allclose(
        big_logits, small.forward(_batch()[0])["logits"], rtol=1e-6, atol=1e-6
    )


def test_cli_names_external_data_after_output(tmp_path):
    model_path = tmp_path / "fwd.onnx"
    # Trained weights are step-graph inputs; only frozen ones are initializers.
    # A frozen w_up of 8x64 floats is above onnx's 1 KiB external-data threshold.
    onnx.save(_model(hidden=64), str(model_path))
    out = tmp_path / "step.onnx"
    for _ in range(2):  # a second run replaces the data file, not appends
        pocketrl.main(
            [
                str(model_path),
                "-o",
                str(out),
                "--batch",
                str(B),
                "--seq",
                str(T),
                "--rank",
                "4",
                "--frozen",
                "lm_head",
                "--frozen",
                "w_up",
                "--external-data",
            ]
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "fwd.onnx",
        "step.onnx",
        "step.onnx.data",
    ]
    onnx.checker.check_model(str(out))
    step = onnx.load(str(out), load_external_data=False)
    w_up = next(t for t in step.graph.initializer if t.name == "w_up")
    assert w_up.data_location == onnx.TensorProto.EXTERNAL
    assert {e.key: e.value for e in w_up.external_data}["location"] == "step.onnx.data"


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_matmuls_cover_forward_and_backward(dtype):
    forward = _model()
    step = pocketrl.build_policy_step(
        forward, batch=B, seq=T, rank=4, frozen=["lm_head"], matmul_dtype=dtype
    )
    types = pocketrl._value_types(step.model)
    low = pocketrl._LOW_PRECISION[dtype]
    matmuls = [n for n in step.model.graph.node if n.op_type == "MatMul"]
    lowered = [n for n in matmuls if types[n.output[0]] == low]
    # 3 forward MatMuls and their 3 input-gradient MatMuls; the rank-r
    # products (X Q^T, dY^T (X Q^T) and the lift, per projected layer) stay
    # float32.
    assert len(lowered) == 6
    assert len(matmuls) - len(lowered) == 3 * len(step.projected)
    for p in step.projected:  # X and Y of a projected layer stay float32
        assert types[p.x] == types[p.y] == onnx.TensorProto.FLOAT


def test_float16_matmuls_and_loss_scale_track_float32():
    forward = _model()
    kw = dict(batch=B, seq=T, rank=4, frozen=["lm_head"], emit_gradients=True)
    ref = pocketrl.build_policy_step(forward, **kw)
    scaled = pocketrl.build_policy_step(forward, loss_scale=1024.0, **kw)
    half = pocketrl.build_policy_step(
        forward, matmul_dtype="float16", loss_scale=1024.0, **kw
    )
    rollout = np.full((B, T), -2.0, np.float32)
    bases = _random_bases(ref)
    r, r_state = _Runner(ref, forward)(rollout, bases=bases)
    s, s_state = _Runner(scaled, forward)(rollout, bases=bases)
    h, _ = _Runner(half, forward)(rollout, bases=bases)
    for name in r:
        if name.startswith("grad:"):
            # The scale is undone exactly (a power of two) in float32 ...
            np.testing.assert_allclose(s[name], r[name], rtol=1e-6, atol=1e-9)
            # ... and float16 MatMuls stay close to float32.
            err = np.linalg.norm(h[name] - r[name]) / np.linalg.norm(r[name])
            assert err < 5e-3, (name, err)
    for name in r_state:
        np.testing.assert_allclose(s_state[name], r_state[name], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "inplace, lift_constants",
    [(False, False), (True, False), (True, True)],
    ids=["two-buffers", "inplace", "inplace-shared-constants"],
)
def test_openvino_backend_matches_onnxruntime(monkeypatch, inplace, lift_constants):
    pytest.importorskip("openvino")
    forward = _model()
    tokens, onehot, mask, adv = _batch()

    def train(**kw):
        trainer = pocketrl.ActGRATrainer(
            forward,
            batch=B,
            seq=T,
            rank=4,
            refresh=3,
            lr=1e-2,
            frozen=["lm_head"],
            **kw,
        )
        logs = []
        for _ in range(7):  # three refits, so momentum is read and written back
            if trainer.needs_refit:
                trainer.calibrate(tokens, np.ones((B, T), bool))
            out = trainer.update(
                tokens, onehot, np.full((B, T), -2.0), mask, adv, normalizer=8.0
            )
            logs.append(out["grad_norm"][0])
        return trainer, np.array(logs)

    ort_trainer, ort_logs = train()
    if lift_constants:
        # Every float initializer counts as large: the frozen lm_head and the
        # step graph's constants become inputs shared by both OpenVINO models.
        monkeypatch.setattr(pocketrl, "_LARGE_TENSOR_BYTES", 0)
    ov_trainer, ov_logs = train(backend="openvino", device="CPU", inplace_state=inplace)
    if lift_constants:
        # The rollout/calibration forward binds the shared lm_head buffer;
        # the step model compiles lm_head (a MatMul weight) in as a constant.
        assert "lm_head" in ov_trainer.state._consts
        assert "lm_head" not in ov_trainer.state._step_consts
    np.testing.assert_allclose(ov_logs, ort_logs, rtol=1e-5)
    for name in ort_trainer.state.keys():
        np.testing.assert_allclose(
            ov_trainer.state[name], ort_trainer.state[name], rtol=1e-4, atol=1e-6
        )
    np.testing.assert_allclose(
        ov_trainer.forward(tokens)["logits"],
        ort_trainer.forward(tokens)["logits"],
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("lift_constants", [False, True], ids=["", "shared-constants"])
def test_tinygrad_backend_matches_onnxruntime(monkeypatch, lift_constants):
    pytest.importorskip("tinygrad")
    forward = _model()
    tokens, onehot, mask, adv = _batch()

    def train(**kw):
        trainer = pocketrl.ActGRATrainer(
            forward,
            batch=B,
            seq=T,
            rank=4,
            refresh=3,
            lr=1e-2,
            frozen=["lm_head"],
            **kw,
        )
        logs = []
        for _ in range(7):  # refits move momentum through host writes; jit replays
            if trainer.needs_refit:
                trainer.calibrate(tokens, np.ones((B, T), bool))
            out = trainer.update(
                tokens, onehot, np.full((B, T), -2.0), mask, adv, normalizer=8.0
            )
            logs.append(out["grad_norm"][0])
        return trainer, np.array(logs)

    ort_trainer, ort_logs = train()
    if lift_constants:
        monkeypatch.setattr(pocketrl, "_LARGE_TENSOR_BYTES", 0)
    tg_trainer, tg_logs = train(backend="tinygrad", device="CPU")
    if lift_constants:
        assert "lm_head" in tg_trainer.state._consts
    np.testing.assert_allclose(tg_logs, ort_logs, rtol=1e-5)
    for name in ort_trainer.state.keys():
        np.testing.assert_allclose(
            tg_trainer.state[name], ort_trainer.state[name], rtol=1e-4, atol=1e-6
        )
    np.testing.assert_allclose(
        tg_trainer.forward(tokens)["logits"],
        ort_trainer.forward(tokens)["logits"],
        rtol=1e-5,
        atol=1e-5,
    )


def test_step_graph_imports_only_used_opsets():
    # Inlined helper functions leave no calls; tinygrad's parser refuses an
    # opset import for a domain it does not know even when nothing uses it.
    step = pocketrl.build_policy_step(
        _model(), batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    assert [o.domain for o in step.model.opset_import] == [""]
    assert len(step.model.functions) == 0


def test_inplace_hazards():
    step = pocketrl.build_policy_step(
        _model(), batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    assert pocketrl._inplace_hazards(step.model, step.state) == []
    # A reader of `w` that its update does not depend on could run after the
    # update has overwritten w's buffer.
    unsafe = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 17]>
        g (float[2] w, float[2] g) => (float[2] w_next, float[2] late) {
            w_next = Sub (w, g)
            late = Mul (w, w)
        }
        """
    )
    hazards = pocketrl._inplace_hazards(unsafe, {"w": "w_next"})
    assert len(hazards) == 1 and "'late'" in hazards[0]
    with pytest.raises(ValueError, match="inplace_state needs"):
        pocketrl.ActGRATrainer(
            _model(), batch=B, seq=T, rank=4, frozen=["lm_head"], inplace_state=True
        )


def test_step_graph_has_no_dead_nodes():
    # graph_grad's helper functions can take inputs their bodies never read;
    # after inlining, those inputs' producers must be pruned too.
    step = pocketrl.build_policy_step(
        _model(), batch=B, seq=T, rank=4, frozen=["lm_head"]
    )
    used = {i for n in step.model.graph.node for i in n.input}
    used |= {o.name for o in step.model.graph.output}
    dead = [n.output[0] for n in step.model.graph.node if not set(n.output) & used]
    assert dead == []


def test_fold_transposed_matmuls():
    # dK = (Q^T dS)^T, as the MatMul rule emits it for attention's K^T, next
    # to a broadcast case (2-D B against 3-D A) that must be left alone.
    model = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 17]>
        g (float[2, 3, 4, 5] q, float[2, 3, 4, 4] ds, float[3, 4, 5] a, float[4, 6] w)
            => (float[2, 3, 4, 5] dk, float[3, 6, 5] bc) {
            qt = Transpose <perm = [0, 1, 3, 2]> (q)
            m = MatMul (qt, ds)
            dk = Transpose <perm = [0, 1, 3, 2]> (m)
            at = Transpose <perm = [0, 2, 1]> (a)
            m2 = MatMul (at, w)
            bc = Transpose <perm = [0, 2, 1]> (m2)
        }
        """
    )
    rng = np.random.default_rng(0)
    feeds = {
        i.name: rng.standard_normal(
            [d.dim_value for d in i.type.tensor_type.shape.dim]
        ).astype(np.float32)
        for i in model.graph.input
    }
    before = ort.InferenceSession(model.SerializeToString()).run(None, feeds)
    assert pocketrl._fold_transposed_matmuls(model) == 1
    ops = [n.op_type for n in model.graph.node]
    assert ops.count("Transpose") == 3  # dk: 2 -> 1; bc untouched
    after = ort.InferenceSession(model.SerializeToString()).run(None, feeds)
    for x, y in zip(before, after):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


def test_keep_matmul_weights_constant():
    shell = parser.parse_model(
        """
        <ir_version: 8, opset_import: ["" : 17]>
        g (float[3, 4] x, float[4, 5] w, int64[3] ids, float[7, 4] table)
            => (float[3, 5] y, float[3, 4] e) {
            y = MatMul (x, w)
            e = Gather (table, ids)
        }
        """
    )
    consts = [
        numpy_helper.from_array(np.ones((4, 5), np.float32), "w"),
        numpy_helper.from_array(np.ones((7, 4), np.float32), "table"),
    ]
    # The MatMul weight becomes a constant; the Gather table stays shared.
    assert pocketrl._keep_matmul_weights_constant(shell, consts) == ["table"]
    assert {i.name for i in shell.graph.input} == {"x", "ids", "table"}
    assert [t.name for t in shell.graph.initializer] == ["w"]
