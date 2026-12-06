#!/usr/bin/env python3
"""PocketRL's training loop (Dr. GRPO + ActGRA) on a toy verifiable task,
with every update running as one ONNX step graph.

Task: the prompt is ``<bos> a + b =`` with single digits ``a``/``b``; the
policy samples up to ``--max-new-tokens`` tokens and gets reward 1 when its
first token is the right digit (``--task``: ``max(a, b)`` by default, or
``b``, or ``(a + b) % 10``) -- the shape of PocketRL's own
``toy`` reward (``text.split()[:1] == [str(target)]``), with a rule-based
verifier instead of a learned reward model.

Per update, exactly as ``pocketrl/trainer.py`` does it:

1. sample ``--samples`` completions for each of ``--prompts`` prompts
   (temperature 1, top-p 1) and record their log-probabilities;
2. score them and turn each group's rewards into Dr. GRPO advantages
   (group-centered, no std normalization); drop zero-advantage rollouts;
3. every ``--refresh`` updates, refit the ActGRA bases from the activations
   of the rollouts being trained on;
4. run one step graph: forward, clipped surrogate with the capped importance
   correction, projected backward, global-norm clip, row-wise Adam, lift.

Usage::

    python train_toy.py                       # ActGRA, rank 8
    python train_toy.py --method dense        # PocketRL's dense baseline
    python train_toy.py --save-step step.onnx # also dump the step graph
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from toy_model import build_tiny_lm  # noqa: E402

from onnxsim import pocketrl  # noqa: E402

DIGITS = list(range(10))
PLUS, EQUALS, BOS, EOS = 10, 11, 12, 13
VOCAB = 14
PROMPT_LEN = 5  # <bos> a + b =

#: Verifiable targets for ``<bos> a + b =``. ``add`` is the hardest to find by
#: pure RL from a random init; ``copy`` (answer ``b``) and ``max`` are learned
#: in a few hundred updates at this scale.
TASKS = {
    "add": lambda a, b: (a + b) % 10,
    "copy": lambda a, b: b,
    "max": lambda a, b: np.maximum(a, b),
}


def sample(
    trainer: pocketrl.ActGRATrainer,
    prompts: np.ndarray,
    max_new_tokens: int,
    rng: np.random.Generator,
):
    """Autoregressive sampling with the current ONNX policy (no KV cache: the
    toy sequence is a handful of tokens, so the full forward is re-run)."""
    sg = trainer.step_graph
    rows = prompts.shape[0]
    tokens = np.full((sg.batch, sg.seq), EOS, np.int64)
    tokens[:rows, :PROMPT_LEN] = prompts
    logprobs = np.zeros((sg.batch, sg.seq), np.float32)
    lengths = np.zeros(sg.batch, np.int64)
    finished = np.zeros(sg.batch, bool)
    finished[rows:] = True
    for i in range(max_new_tokens):
        pos = PROMPT_LEN - 1 + i  # logits at pos predict token pos + 1
        logits = trainer.forward(tokens)["logits"][:, pos].astype(np.float64)
        logits -= logits.max(-1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        probs = np.exp(logp)
        for r in range(sg.batch):
            if finished[r]:
                continue
            tok = rng.choice(VOCAB, p=probs[r] / probs[r].sum())
            tokens[r, pos + 1] = tok
            logprobs[r, pos] = logp[r, tok]
            lengths[r] += 1
            finished[r] = tok == EOS
        if finished.all():
            break
    return tokens, logprobs, lengths


def reward(tokens: np.ndarray, lengths: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.array(
        [float(lengths[r] > 0 and tokens[r, PROMPT_LEN] == targets[r]) for r in range(len(targets))]
    )


def train(
    updates: int = 60,
    prompts: int = 8,
    samples: int = 8,
    max_new_tokens: int = 2,
    rank: int = 8,
    refresh: int = 8,
    lr: float = 3e-3,
    method: str = "actgra",
    d_model: int = 32,
    n_layer: int = 2,
    seed: int = 42,
    task: str = "max",
    save_step: Optional[str] = None,
    log: bool = True,
    backend: str = "onnxruntime",
    device: str = "CPU",
    matmul_dtype: Optional[str] = None,
    loss_scale: float = 1.0,
    inplace_state: bool = False,
) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)
    seq = PROMPT_LEN + max_new_tokens
    batch = prompts * samples
    forward = build_tiny_lm(VOCAB, seq, d_model=d_model, n_layer=n_layer, seed=seed)
    trainer = pocketrl.ActGRATrainer(
        forward, batch=batch, seq=seq, rank=rank, refresh=refresh, lr=lr,
        method=method, frozen=["lm_head"], seed=seed, backend=backend, device=device,
        matmul_dtype=matmul_dtype, loss_scale=loss_scale, inplace_state=inplace_state,
    )
    if save_step:
        import onnx

        onnx.save(trainer.step_graph.model, save_step)
    history: List[Dict[str, float]] = []
    for update in range(updates):
        t0 = time.time()
        a = rng.integers(0, 10, prompts)
        b = rng.integers(0, 10, prompts)
        prompt_rows = np.stack([np.full(prompts, BOS), a, np.full(prompts, PLUS), b, np.full(prompts, EQUALS)], 1)
        prompt_rows = np.repeat(prompt_rows, samples, axis=0)
        targets = np.repeat(TASKS[task](a, b), samples)
        tokens, rollout_lp, lengths = sample(trainer, prompt_rows, max_new_tokens, rng)
        rewards = reward(tokens, lengths, targets)
        advantages = np.array(
            [adv for g in range(prompts) for adv in pocketrl.group_advantages(rewards[g * samples:(g + 1) * samples])],
            np.float32,
        )
        # Response positions: logits at PROMPT_LEN-1+i predict response token i.
        mask = np.zeros((batch, seq), np.float32)
        targets = np.zeros((batch, seq), np.int64)
        valid = np.zeros((batch, seq), bool)
        for r in range(batch):
            valid[r, : PROMPT_LEN + lengths[r]] = True
            if advantages[r] == 0:
                continue  # PocketRL drops zero-advantage rollouts
            for i in range(lengths[r]):
                pos = PROMPT_LEN - 1 + i
                mask[r, pos] = 1.0
                targets[r, pos] = tokens[r, pos + 1]
        entry = {"update": update, "reward": float(rewards.mean()), "loss": 0.0, "grad_norm": 0.0}
        if mask.any():
            if trainer.needs_refit:
                trainer.calibrate(tokens, valid & (np.abs(advantages) > 0)[:, None])
            out = trainer.update(
                tokens, targets, rollout_lp, mask, advantages,
                normalizer=batch * max_new_tokens,
            )
            parity = np.abs(out["logprobs"] - rollout_lp)[mask > 0]
            entry.update(loss=float(out["loss"][0]), grad_norm=float(out["grad_norm"][0]),
                         parity=float(parity.max()))
        entry["seconds"] = time.time() - t0
        history.append(entry)
        if log:
            print(
                f"update {update:3d} reward {entry['reward']:.3f} loss {entry['loss']:+.4f} "
                f"grad_norm {entry['grad_norm']:.3f} ({entry['seconds']:.2f}s)"
            )
    return history


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=2)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--refresh", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--method", choices=["actgra", "dense"], default="actgra")
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", choices=sorted(TASKS), default="max")
    p.add_argument("--save-step", default=None, help="write the step graph here")
    p.add_argument("--backend", choices=["onnxruntime", "openvino", "tinygrad"],
                   default="onnxruntime",
                   help="openvino/tinygrad keep weights/state on the device between updates")
    p.add_argument("--device", default="CPU",
                   help="OpenVINO device (e.g. GPU) or tinygrad device (e.g. CL)")
    p.add_argument("--matmul-dtype", choices=["bfloat16", "float16"], default=None)
    p.add_argument("--loss-scale", type=float, default=1.0)
    p.add_argument("--inplace-state", action="store_true",
                   help="openvino: one device buffer per state tensor, updated in place")
    args = p.parse_args()
    history = train(
        updates=args.updates, prompts=args.prompts, samples=args.samples,
        max_new_tokens=args.max_new_tokens, rank=args.rank, refresh=args.refresh,
        lr=args.lr, method=args.method, d_model=args.d_model, n_layer=args.n_layer,
        seed=args.seed, task=args.task, save_step=args.save_step, backend=args.backend,
        device=args.device, matmul_dtype=args.matmul_dtype, loss_scale=args.loss_scale,
        inplace_state=args.inplace_state,
    )
    k = max(1, len(history) // 5)
    first = np.mean([h["reward"] for h in history[:k]])
    last = np.mean([h["reward"] for h in history[-k:]])
    print(f"mean reward: first {k} updates {first:.3f} -> last {k} updates {last:.3f}")


if __name__ == "__main__":
    main()
