"""A PLaMo 3 checkpoint directory whose linear weights, embeddings and LM head are a GGUF's (e.g. PFN's
plamo-3-translate-2b-Q4_K_M.gguf), dequantized to float16; norms and config from the original checkpoint. Each
tensor is checked against the original's (shape, correlation). The result exports like any checkpoint
(`plamo3_npu.py export OUT_DIR ...`): the GGUF's weights on the NPU, as per-column int8 (Q4_K and Q6_K groups have no
fast form there). Needs gguf-py (llama.cpp's, on PYTHONPATH), safetensors and torch.

Usage: gguf_to_checkpoint.py CHECKPOINT GGUF OUT_DIR"""
import json
import os
import shutil
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors.numpy import save_file
from safetensors.torch import load_file

src, gg, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for f in os.listdir(src):
    if not f.endswith(".safetensors") and not f.endswith(".index.json") and os.path.isfile(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), out)
orig = {}
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
for f in sorted(set(idx["weight_map"].values())):
    orig.update({k: v.float().numpy() for k, v in load_file(os.path.join(src, f)).items()})
name = {"attn_qkv": "mixer.qkv_proj", "attn_output": "mixer.o_proj", "ffn_up": "mlp.gate_up_proj", "ffn_down": "mlp.down_proj"}
r = GGUFReader(gg)
new = {k: v for k, v in orig.items()}
worst = 0
for t in r.tensors:
    p = t.name.split(".")
    if t.name == "token_embd.weight":
        hf = "model.embed_tokens.weight"
    elif t.name == "output.weight":
        hf = "lm_head.weight"
    elif p[0] == "blk" and p[2] in name:
        hf = "model.layers.layers.%s.%s.weight" % (p[1], name[p[2]])
    else:
        continue
    w = dequantize(t.data, t.tensor_type).astype(np.float32)
    o = orig[hf].astype(np.float32)
    assert w.shape == o.shape, (t.name, w.shape, o.shape)
    c = float(np.corrcoef(w.ravel()[::97], o.ravel()[::97])[0, 1])
    rel = float(np.linalg.norm(w - o) / np.linalg.norm(o))
    worst = max(worst, rel)
    if c < 0.98:
        raise SystemExit("%s: correlation %.4f with %s" % (t.name, c, hf))
    new[hf] = w.astype(np.float16)
    print("%-28s %-5s -> %-45s rel err %.4f" % (t.name, t.tensor_type.name, hf, rel), flush=True)
save_file(new, os.path.join(out, "model.safetensors"))
print("worst relative error %.4f; %d tensors" % (worst, len(new)))
