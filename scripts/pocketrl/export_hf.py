#!/usr/bin/env python3
"""Export a Hugging Face causal LM to the forward graph ``onnxsim.pocketrl``
trains: int64 ``tokens [B, T]`` -> float32 ``logits [B, T, V]``, static shapes,
no KV cache, eager attention, opset 17.

Usage::

    # the model PocketRL's paper-1.5b recipe trains
    python export_hf.py Qwen/Qwen2.5-Math-1.5B -o qwen1.5b.onnx --batch 8 --seq 512

    # a random-init Qwen2 of the same architecture, no download (CI / smoke)
    python export_hf.py --tiny-qwen2 -o tiny_qwen2.onnx --batch 2 --seq 16

then build the training step with::

    python -m onnxsim.pocketrl qwen1.5b.onnx -o qwen1.5b_step.onnx \\
        --batch 8 --seq 512 --rank 128 --frozen lm_head.weight_t --external-data

The exporter is ``torch.onnx.export`` (TorchScript path, ``dynamo=False``):
it emits plain ONNX ops (MatMul, Softmax, Mul/Add/Pow/Sqrt for RMSNorm, ...)
that :mod:`onnxsim.graph_grad` has rules for, and the trainable
``nn.Linear`` weights come out as MatMul initializers in ONNX layout.
"""

from __future__ import annotations

import argparse

import torch


class _TokensToLogits(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = torch.ones_like(tokens)
        return self.model(input_ids=tokens, attention_mask=mask, use_cache=False).logits


def load(name: str | None, tiny_qwen2: bool, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM

    if tiny_qwen2:
        from transformers import Qwen2Config

        config = Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            tie_word_embeddings=False,
        )
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
        # torch.onnx.export deduplicates bit-identical initializers, which would
        # tie every zero-init bias / all-ones norm scale into one parameter.
        # Real checkpoints never have such duplicates; a random init must not either.
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim == 1:
                    p.add_(0.02 * torch.randn_like(p))
        return model
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="eager")


def export(model: torch.nn.Module, path: str, batch: int, seq: int, external_data: bool) -> None:
    model.eval()
    wrapper = _TokensToLogits(model)
    tokens = torch.zeros((batch, seq), dtype=torch.long)
    torch.onnx.export(
        wrapper, (tokens,), path, input_names=["tokens"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    import onnx

    m = onnx.load(path)
    _name_matmul_weights(m)
    import os

    location = os.path.basename(path) + ".data"
    data_path = os.path.join(os.path.dirname(os.path.abspath(path)), location)
    if os.path.exists(data_path):
        os.remove(data_path)  # onnx refuses to overwrite an external data file
    onnx.save(m, path, save_as_external_data=external_data, location=location)
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"wrote {path}: {len(m.graph.node)} nodes; ops: {', '.join(ops)}")


def _name_matmul_weights(m) -> None:
    """The TorchScript exporter folds each ``nn.Linear``'s transposed weight
    into an anonymous ``onnx::MatMul_NNN`` initializer. Name it after its
    module instead (``model.layers.0.self_attn.q_proj.weight_t`` -- ``_t``
    because ONNX MatMul holds ``weight.T``), so ``--frozen lm_head.weight_t``
    and checkpoints can refer to it."""
    names = {t.name: t for t in m.graph.initializer}
    rename = {}
    for node in m.graph.node:
        if node.op_type != "MatMul" or node.input[1] not in names or not node.input[1].startswith("onnx::"):
            continue
        parts = [p for p in node.name.split("/") if p][:-1]  # drop the trailing op name
        if parts and parts[0] == "model":
            parts = parts[1:]  # the _TokensToLogits wrapper's own attribute
        rename[node.input[1]] = ".".join(parts) + ".weight_t"
    for node in m.graph.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    for old, new in rename.items():
        names[old].name = new
    for t in m.graph.initializer:
        if t.name.startswith("model.model."):
            t.name = t.name[len("model."):]
    prefix = {t: t[len("model."):] for t in names if t.startswith("model.model.")}
    for node in m.graph.node:
        for i, name in enumerate(node.input):
            if name in prefix:
                node.input[i] = prefix[name]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="HF model id or local path")
    p.add_argument("--tiny-qwen2", action="store_true", help="random-init 2-layer Qwen2 (no download)")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--external-data", action="store_true")
    args = p.parse_args()
    if not args.model and not args.tiny_qwen2:
        p.error("give a model or --tiny-qwen2")
    # Exported in float32: the step graph keeps float32 weights and state.
    export(load(args.model, args.tiny_qwen2, torch.float32), args.output, args.batch, args.seq, args.external_data)


if __name__ == "__main__":
    main()
