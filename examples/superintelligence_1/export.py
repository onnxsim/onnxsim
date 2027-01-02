"""Export Superintelligence-1 to one ONNX graph with an explicit KV cache.

Usage: python export.py MODEL_DIR OUTPUT.onnx
"""

import argparse

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


class Decoder(torch.nn.Module):
    """``input_ids`` + past K/V (length 0 for the first call) -> logits + K/V.

    The model's own ``forward`` picks its attention masks with Python ``if``s on
    the sequence and cache lengths, which tracing would freeze. Here the masks
    are always built from the input shapes, and grouped-query attention is
    expanded by hand (the TorchScript exporter rejects ``enable_gqa``).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, *past):
        m = self.model
        x = m.tok_emb(input_ids)
        past_len = past[0].shape[2]
        q_pos = torch.arange(input_ids.shape[1]) + past_len
        k_pos = torch.arange(past_len + input_ids.shape[1])
        causal = k_pos[None, :] <= q_pos[:, None]
        local = causal & (k_pos[None, :] >= q_pos[:, None] - (m.cfg.sliding_window - 1))
        pos_ids = q_pos[None, :]

        v0 = None
        present = []
        for i, layer in enumerate(m.layers):
            attn = layer.attn
            rope = m.rope_local if layer.local else m.rope_global
            h = layer.attn_norm(x)
            q, k, v = (
                proj(h).unflatten(-1, (-1, attn.head_dim)).transpose(1, 2)
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
            )
            if i == 0:
                v0 = v
            elif attn.use_v_res:
                lam = torch.sigmoid(attn.v_lambda)
                v = (1.0 - lam) * v + lam * v0
            q = rope(attn.q_norm(q), pos_ids=pos_ids)
            k = rope(attn.k_norm(k), pos_ids=pos_ids)
            k = torch.cat((past[2 * i], k), dim=2)
            v = torch.cat((past[2 * i + 1], v), dim=2)
            present += [k, v]
            y = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(attn.n_rep, dim=1),
                v.repeat_interleave(attn.n_rep, dim=1),
                attn_mask=local if layer.local else causal,
            )
            if attn.use_gate:
                y = y * torch.sigmoid(attn.g_proj(h).transpose(1, 2).unsqueeze(-1))
            x = x + layer.post_attn_norm(attn.o_proj(y.transpose(1, 2).flatten(2)))
            x = x + layer.post_mlp_norm(layer.mlp(layer.mlp_norm(x)))

        logits = m.lm_head(m.norm(x))
        cap = m.cfg.logit_softcap
        return (torch.tanh(logits / cap) * cap, *present)


def check(hf_model, path):
    """Compare the graph with the Hugging Face model, with and without a cache."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    cfg = hf_model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    # 1200 tokens crosses the 1024-token sliding window.
    for length in (16, 1200):
        ids = rng.integers(0, 32000, (1, length))
        with torch.no_grad():
            want = hf_model(torch.from_numpy(ids), use_cache=False).logits.numpy()
        feed = {"input_ids": ids}
        for i in range(cfg.num_hidden_layers):
            for kind in ("key", "value"):
                feed[f"past_{kind}.{i}"] = np.zeros(
                    (1, cfg.num_key_value_heads, 0, head_dim), np.float32
                )
        whole = session.run(["logits"], feed)[0]
        # The same tokens again: a prefill, then two single-token steps.
        names = [o.name for o in session.get_outputs()]
        pieces = []
        for start, end in ((0, length - 2), (length - 2, length - 1), (length - 1, length)):
            feed["input_ids"] = ids[:, start:end]
            out = session.run(None, feed)
            pieces.append(out[0])
            for name, value in zip(names[1:], out[1:]):
                feed[name.replace("present_", "past_")] = value
        cached = np.concatenate(pieces, axis=1)
        for label, got in (("whole", whole), ("cached", cached)):
            diff = np.abs(got - want).max()
            same = (got.argmax(-1) == want.argmax(-1)).mean()
            print(f"{path}: T={length} {label}: max |diff| {diff:.2e}, argmax match {same:.2%}")
            assert diff < 1e-2, "ONNX logits differ from PyTorch"


def load(model_dir):
    return AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("output")
    args = parser.parse_args()

    hf_model = load(args.model_dir)
    cfg = hf_model.config
    assert cfg.attn_res_blocks == 0, "Block AttnRes checkpoints are not handled"
    head_dim = cfg.hidden_size // cfg.num_attention_heads

    past_names, present_names, past = [], [], []
    for i in range(cfg.num_hidden_layers):
        for kind in ("key", "value"):
            past_names.append(f"past_{kind}.{i}")
            present_names.append(f"present_{kind}.{i}")
            past.append(torch.zeros(1, cfg.num_key_value_heads, 3, head_dim))
    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}}
    dynamic_axes.update({n: {0: "batch", 2: "past_len"} for n in past_names})
    dynamic_axes.update({n: {0: "batch", 2: "total_len"} for n in present_names})

    with torch.no_grad():
        torch.onnx.export(
            Decoder(hf_model.inner),
            (torch.arange(4)[None], *past),
            args.output,
            input_names=["input_ids", *past_names],
            output_names=["logits", *present_names],
            dynamic_axes=dynamic_axes,
            opset_version=18,
            dynamo=False,
        )
    check(hf_model, args.output)


if __name__ == "__main__":
    main()
