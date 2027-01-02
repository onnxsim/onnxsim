"""Greedy generation with ONNX Runtime alone.

Usage: python generate.py MODEL_DIR TOKENIZER.json "What is 48 + 24 / 2?"
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model_dir", type=Path, help="directory with the four graphs")
parser.add_argument("tokenizer")
parser.add_argument("question")
parser.add_argument(
    "--effort", default="medium", choices=["none", "low", "medium", "high"]
)
parser.add_argument("--max-new-tokens", type=int, default=256)
args = parser.parse_args()


@lru_cache(maxsize=None)
def session(name):
    """Load a graph the first time it is needed; each holds all the weights."""
    path = args.model_dir / f"{name}.onnx"
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run(ids, past):
    past_len = past[0].shape[2] if past else 0
    if past:
        name = "decode" if past_len < 1024 else "decode_long"
    else:
        name = "prefill" if len(ids) <= 1024 else "prefill_long"
    graph = session(name)
    names = [i.name for i in graph.get_inputs()]
    out = graph.run(None, dict(zip(names, [np.array([ids]), *past])))
    return int(out[0][0, -1].argmax()), out[1:]


tokenizer = Tokenizer.from_file(args.tokenizer)
prompt = (
    f"<|system|>\nReasoning effort: {args.effort}<|end|>\n"
    f"<|user|>\n{args.question}<|end|>\n<|assistant|>\n"
)
ids = tokenizer.encode(prompt, add_special_tokens=False).ids
if len(ids) >= 2048:
    parser.error(f"the prompt is {len(ids)} tokens; the context is 2048")

generated = []
past = []
for _ in range(min(args.max_new_tokens, 2048 - len(ids))):
    token, past = run(ids, past)
    if token in (32000, 32007):  # <|endoftext|>, <|end|>
        break
    generated.append(token)
    ids = [token]
print(tokenizer.decode(generated, skip_special_tokens=False))
