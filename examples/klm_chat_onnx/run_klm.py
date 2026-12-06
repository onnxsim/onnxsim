"""Chat with the exported KLM-1.6-Chat decode-step ONNX model using ONNX Runtime only (no torch).

Usage: python run_klm.py <model .onnx> <tokenizer.json> "<question>" [--think] [--temperature 0.7]
"""

import argparse
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

IM_END, EOS = 4097, 2
SUPPRESS = np.arange(4100, 4160)

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("tokenizer")
ap.add_argument("prompt")
ap.add_argument("--think", action="store_true")
ap.add_argument("--max-new", type=int, default=200)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--top-p", type=float, default=0.9)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dump-logits")
args = ap.parse_args()

sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
tok = Tokenizer.from_file(args.tokenizer)
in_names = [i.name for i in sess.get_inputs()]
out_names = [o.name for o in sess.get_outputs()]


def init_state():
    st = {}
    for i in sess.get_inputs()[3:]:
        if i.name.startswith("past"):
            st[i.name] = np.zeros((1, 4, 0, 64), np.float32)
        else:
            st[i.name] = np.zeros(
                [d if isinstance(d, int) else 1 for d in i.shape], np.float32
            )
    return st


state, hist = init_state(), np.zeros((1, 2), np.int64)


def step(t, pos):
    global state, hist
    feed = {
        "input_id": np.array([[t]], np.int64),
        "position": np.array([pos], np.int64),
        "history": hist,
        **state,
    }
    outs = sess.run(None, feed)
    hist = outs[1]
    state = {n_in: o for n_in, o in zip(in_names[3:], outs[2:])}
    return outs[0][0]


flag = "/think" if args.think else "/no_think"
prompt = (
    f"<|im_start|>system\n{flag}<|im_end|>\n<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    + ("<think>\n" if args.think else "<think>\n\n</think>\n\n")
)
ids = tok.encode(prompt).ids
rng = np.random.default_rng(args.seed)

t0 = time.time()
all_logits = []
for p, t in enumerate(ids):
    logits = step(t, p)
    all_logits.append(logits)
t1 = time.time()
if args.dump_logits:
    np.save(args.dump_logits, np.stack(all_logits))

out = []
pos = len(ids)
for _ in range(args.max_new):
    logits = logits.astype(np.float64)
    logits[SUPPRESS] = -np.inf
    if args.temperature <= 0:
        nxt = int(logits.argmax())
    else:
        p = np.exp((logits - logits.max()) / args.temperature)
        p /= p.sum()
        order = np.argsort(-p)
        keep = order[: int(np.searchsorted(np.cumsum(p[order]), args.top_p)) + 1]
        nxt = int(rng.choice(keep, p=p[keep] / p[keep].sum()))
    if nxt in (IM_END, EOS):
        break
    out.append(nxt)
    logits = step(nxt, pos)
    pos += 1
t2 = time.time()
print(tok.decode(out, skip_special_tokens=False))
print(
    f"\n[prompt {len(ids)} tok in {t1 - t0:.2f}s | generated {len(out)} tok in {t2 - t1:.2f}s "
    f"= {len(out) / max(t2 - t1, 1e-9):.1f} tok/s]"
)
