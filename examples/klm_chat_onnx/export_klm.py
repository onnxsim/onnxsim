"""Export KLM-1.6-Chat as a single-token decode step with explicit recurrent/KV state.

Inputs : input_id [1,1] int64, position [1] int64, history [1,2] int64,
         per Gated DeltaNet layer: state [1,4,128,128], conv [1,3,1536]
         per attention layer:       past_k / past_v [1,4,P,64]
Outputs: logits [1,4160], new history, and the updated state for every layer.

Single document per sequence (no <eos> inside the prompt), which is how chat uses it.

Usage: python export_klm.py <model dir> <output .onnx>
(<model dir> is a local download of MinimaLabs/KLM-1.6-Chat; see README.md.)
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

MODEL_DIR = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(MODEL_DIR))

from transformers import AutoModelForCausalLM  # noqa: E402

hf = AutoModelForCausalLM.from_pretrained(
    str(MODEL_DIR), trust_remote_code=True, dtype=torch.float32
).eval()
klm = hf.model
cfg = hf.config
CONV = 4


def rms(x, w, eps):
    x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return x if w is None else x * w


class Step(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = klm
        self.att_layers = [
            i for i in range(cfg.num_hidden_layers) if cfg.is_attention(i)
        ]
        self.gdn_layers = [
            i for i in range(cfg.num_hidden_layers) if not cfg.is_attention(i)
        ]
        mod = sys.modules[type(klm).__module__]
        freqs, scale = mod.rope_frequencies(
            *klm.blocks[self.att_layers[0]].mixer.rope_args
        )
        self.register_buffer("freqs", freqs)
        self.rope_scale = float(scale)
        mem = klm.memory
        self.register_buffer("bigram_keys", mem.bigram_keys.long())
        self.register_buffer("trigram_keys", mem.trigram_keys.long())

    def lookup(self, keys, q):
        # searchsorted(left) == number of keys strictly below q (keys are sorted)
        p = (keys < q).sum().clamp(max=keys.numel() - 1)
        hit = keys[p] == q
        return torch.where(hit, p + 1, torch.zeros_like(p))

    def ngram(self, tok, history):
        mem, v, eos = self.m.memory, cfg.vocab_size, cfg.eos_token_id
        prev2, prev1 = history[0, 0], history[0, 1]
        reset = prev1 == eos
        zero = torch.zeros_like(prev1)
        prev1 = torch.where(reset, zero, prev1)
        prev2 = torch.where(reset | (prev2 == eos), zero, prev2)
        bi = self.lookup(self.bigram_keys, prev1 * v + tok)
        tri = self.lookup(self.trigram_keys, (prev2 * v + prev1) * v + tok)
        return (
            mem.bigram_proj(mem.bigram.weight[bi])
            + mem.trigram_proj(mem.trigram.weight[tri])
        ).view(1, 1, -1)

    def rope(self, x, position):
        angles = position.float()[:, None] * self.freqs
        cos, sin = angles.cos() * self.rope_scale, angles.sin() * self.rope_scale
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def attention(self, mix, x, v_first, position, pk, pv):
        a = mix
        H, KV, D = a.n_heads, a.n_kv_heads, a.head_dim
        q = a.q_proj(x).view(1, 1, H, D)
        k = a.k_proj(x).view(1, 1, KV, D)
        v = a.v_proj(x).view(1, 1, KV, D)
        if v_first is None:
            v_first = v
        values = (a.value_mix[0] * v + a.value_mix[1] * v_first).transpose(1, 2)
        q = self.rope(rms(q, a.q_norm.weight, a.q_norm.eps).transpose(1, 2), position)
        k = self.rope(rms(k, a.k_norm.weight, a.k_norm.eps).transpose(1, 2), position)
        keys = torch.cat([pk, k], 2)
        vals = torch.cat([pv, values], 2)
        kr = keys.repeat_interleave(H // KV, dim=1)
        vr = vals.repeat_interleave(H // KV, dim=1)
        w = torch.softmax((q @ kr.transpose(-1, -2)) / math.sqrt(D), -1)
        out = (w @ vr).transpose(1, 2).reshape(1, 1, H * D)
        return a.o_proj(out * torch.sigmoid(a.gate_proj(x))), v_first, keys, vals

    def gdn(self, g, x, state, conv):
        inner = g.heads * g.head_dim
        proj = torch.cat([g.q_proj(x), g.k_proj(x), g.v_proj(x)], -1)  # (1,1,3*inner)
        ext = torch.cat([conv, proj], 1)  # (1,4,3*inner), oldest first
        w = torch.cat(
            [g.q_conv1d.weight, g.k_conv1d.weight, g.v_conv1d.weight], 0
        ).view(3 * inner, CONV)
        mixed = F.silu((ext[0].transpose(0, 1) * w).sum(-1)).view(1, 1, 3 * inner)
        new_conv = ext[:, 1:]
        q, k, v = mixed.split(inner, -1)
        heads = lambda t: t.view(1, g.heads, g.head_dim)  # noqa: E731
        l2 = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)  # noqa: E731
        q, k, v = l2(heads(q)) * g.head_dim**-0.5, l2(heads(k)), heads(v)
        decay = g.log_decay(x)[:, 0]  # (1,H,K)
        b = torch.sigmoid(heads(g.b_proj(x)))
        wr = torch.sigmoid(heads(g.w_proj(x)))
        state = state * decay.exp().unsqueeze(-1)
        erase = ((b * k).unsqueeze(-1) * state).sum(-2)
        state = state + k.unsqueeze(-1) * (wr * v - erase).unsqueeze(-2)
        o = (q.unsqueeze(-1) * state).sum(-2)  # (1,H,V)
        gate = g.g_proj(x).view(1, g.heads, g.head_dim)
        o = rms(o, g.o_norm.weight, g.o_norm.eps) * torch.sigmoid(gate)
        return g.o_proj(o.reshape(1, 1, inner)), state, new_conv

    def forward(self, input_id, position, history, *states):
        m, eps = self.m, cfg.rms_norm_eps
        tok = input_id[0, 0]
        queries = m.attn_res_query * m.attn_res_norm
        values = [m.embed(input_id), self.ngram(tok, history)]
        normed = [rms(t, None, eps) for t in values]

        def mix(query, partial=None):
            srcs, nrm = list(values), list(normed)
            if partial is not None:
                srcs.append(partial)
                nrm.append(rms(partial, None, eps))
            s = torch.stack(srcs, -2)  # (1,1,n,D)
            logits = torch.stack(nrm, -2) @ query
            return (logits.softmax(-1).unsqueeze(-1) * s).sum(-2)

        st = iter(states)
        new_states = []
        v_first = None
        for i, block in enumerate(m.blocks):
            h = rms(mix(queries[2 * i]), block.mixer_norm.weight, eps)
            if block.is_attention:
                pk, pv = next(st), next(st)
                out, v_first, k, v = self.attention(
                    block.mixer, h, v_first, position, pk, pv
                )
                new_states += [k, v]
            else:
                s, c = next(st), next(st)
                out, s, c = self.gdn(block.mixer, h, s, c)
                new_states += [s, c]
            ffn = block.ffn(
                rms(mix(queries[2 * i + 1], out), block.ffn_norm.weight, eps)
            )
            values.append(out + ffn)
            normed.append(rms(out + ffn, None, eps))
        x = rms(mix(queries[-1]), m.norm.weight, eps)
        logits = F.linear(x, m.embed.weight)[:, 0]
        new_hist = torch.cat([history[:, 1:], input_id], 1)
        return (logits, new_hist, *new_states)


step = Step().eval()
names_in, names_out, init = (
    ["input_id", "position", "history"],
    ["logits", "history_out"],
    [],
)
for i in range(cfg.num_hidden_layers):
    if cfg.is_attention(i):
        names_in += [f"past_k_{i}", f"past_v_{i}"]
        names_out += [f"present_k_{i}", f"present_v_{i}"]
        init += [
            torch.zeros(1, cfg.num_key_value_heads, 0, 64),
            torch.zeros(1, cfg.num_key_value_heads, 0, 64),
        ]
    else:
        names_in += [f"state_{i}", f"conv_{i}"]
        names_out += [f"state_out_{i}", f"conv_out_{i}"]
        init += [
            torch.zeros(1, cfg.gdn_heads, cfg.gdn_head_dim, cfg.gdn_head_dim),
            torch.zeros(1, CONV - 1, 3 * cfg.gdn_heads * cfg.gdn_head_dim),
        ]


def run_steps(ids):
    states, hist, logits = list(init), torch.zeros(1, 2, dtype=torch.long), []
    for p, t in enumerate(ids):
        out = step(torch.tensor([[t]]), torch.tensor([p]), hist, *states)
        logits.append(out[0])
        hist, states = out[1], list(out[2:])
    return torch.cat(logits), hist, states


# 1) Check the step wrapper against the reference HF forward over a whole chat prompt.
from tokenizers import Tokenizer  # noqa: E402

tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
prompt = "<|im_start|>system\n/no_think<|im_end|>\n<|im_start|>user\nExplain why the sky looks blue.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ids = tok.encode(prompt).ids
with torch.no_grad():
    ref = hf(torch.tensor([ids])).logits[0]
    mine, hist, states = run_steps(ids)
print(
    "tokens",
    len(ids),
    "step-vs-HF max abs diff",
    (ref - mine).abs().max().item(),
    "argmax match",
    (ref.argmax(-1) == mine.argmax(-1)).float().mean().item(),
)

# 2) Export with a non-empty past so the dynamic KV length is traced generally.
args = (torch.tensor([[ids[-1]]]), torch.tensor([len(ids)]), hist, *states)
P = torch.export.Dim("past", min=1, max=32767)
dyn = (
    None,
    None,
    None,
    tuple(({2: P} if n.startswith("past") else None) for n in names_in[3:]),
)
with torch.no_grad():
    prog = torch.onnx.export(
        step,
        args,
        input_names=names_in,
        output_names=names_out,
        dynamic_shapes=dyn,
        dynamo=True,
        opset_version=21,
        external_data=False,
    )
prog.save(str(OUT))
print("saved", OUT)
