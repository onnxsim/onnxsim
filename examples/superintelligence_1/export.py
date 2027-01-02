"""Export Superintelligence-1 with ``torch.onnx.export(dynamo=True)``.

Usage: python export.py MODEL_DIR OUTPUT_DIR

The Hugging Face model is exported as it is, without a wrapper. Its ``forward``
branches on the sequence length, so one graph cannot cover every length: each
of the four graphs below stays on one side of those branches.
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.export import Dim
from transformers import AutoModelForCausalLM

WINDOW = 1024  # the model's sliding window
CONTEXT = 2048  # the model's maximum length

# name: (cached tokens, new tokens), each an inclusive (min, max) range
GRAPHS = {
    "prefill": ((0, 0), (2, WINDOW)),
    "decode": ((1, WINDOW - 1), (1, 1)),
    "prefill_long": ((0, 0), (WINDOW + 1, CONTEXT)),
    "decode_long": ((WINDOW, CONTEXT - 1), (1, 1)),
}


def load(model_dir):
    return AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True
    ).eval()


def export(model, name, path):
    (past_min, past_max), (seq_min, seq_max) = GRAPHS[name]
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    layers = cfg.num_hidden_layers
    kwargs = {"input_ids": torch.zeros(1, seq_min, dtype=torch.long), "use_cache": True}
    seq = None if seq_min == seq_max else {1: Dim("seq", min=seq_min, max=seq_max)}
    shapes = {"input_ids": seq, "use_cache": None}
    if past_max:
        kwargs["past_key_values"] = [
            tuple(
                torch.zeros(1, cfg.num_key_value_heads, past_min, head_dim)
                for _ in range(2)
            )
            for _ in range(layers)
        ]
        past = Dim("past_len", min=past_min, max=past_max)
        shapes["past_key_values"] = [({2: past}, {2: past}) for _ in range(layers)]
    torch.onnx.export(
        model, (), kwargs=kwargs, dynamic_shapes=shapes, dynamo=True
    ).save(path)


def check(model, name, path):
    """Compare a graph with PyTorch at the ends and middle of its range."""
    (past_min, past_max), (seq_min, seq_max) = GRAPHS[name]
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inputs = [i.name for i in session.get_inputs()]
    rng = np.random.default_rng(0)
    if past_max:
        cases = [(p, 1) for p in (past_min, (past_min + past_max) // 2, past_max)]
    else:
        cases = [(0, n) for n in (seq_min, (seq_min + seq_max) // 2, seq_max)]
    for past_len, seq_len in cases:
        ids = torch.from_numpy(rng.integers(0, 32000, (1, past_len + seq_len)))
        with torch.no_grad():
            past = None
            if past_len:
                past = model(ids[:, :past_len], use_cache=True).past_key_values
            want = model(ids[:, past_len:], past_key_values=past, use_cache=True)
        feed = [ids[:, past_len:]] + [t for kv in past or () for t in kv]
        got = session.run(None, dict(zip(inputs, [t.numpy() for t in feed])))
        expected = [want.logits] + [t for kv in want.past_key_values for t in kv]
        assert len(got) == len(expected)
        diff = max(np.abs(g - e.numpy()).max() for g, e in zip(got, expected))
        print(f"{path}: cached={past_len} new={seq_len}: max |diff| {diff:.2e}")
        assert diff < 1e-2, "ONNX outputs differ from PyTorch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    model = load(args.model_dir)
    assert model.config.sliding_window == WINDOW
    assert model.config.max_position_embeddings == CONTEXT
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in GRAPHS:
        path = str(args.output_dir / f"{name}.onnx")
        export(model, name, path)
        check(model, name, path)


if __name__ == "__main__":
    main()
