"""Greedy generation with ONNX Runtime alone.

Usage: python generate.py MODEL.onnx TOKENIZER.json "What is 48 + 24 / 2?"
"""

import argparse

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("tokenizer")
parser.add_argument("question")
parser.add_argument("--effort", default="medium", choices=["none", "low", "medium", "high"])
parser.add_argument("--max-new-tokens", type=int, default=256)
args = parser.parse_args()

tokenizer = Tokenizer.from_file(args.tokenizer)
session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
names = [o.name for o in session.get_outputs()]
feed = {
    i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), np.float32)
    for i in session.get_inputs()[1:]
}
prompt = (
    f"<|system|>\nReasoning effort: {args.effort}<|end|>\n"
    f"<|user|>\n{args.question}<|end|>\n<|assistant|>\n"
)
feed["input_ids"] = np.array([tokenizer.encode(prompt, add_special_tokens=False).ids])

generated = []
for _ in range(args.max_new_tokens):
    out = session.run(None, feed)
    token = int(out[0][0, -1].argmax())
    if token in (32000, 32007):  # <|endoftext|>, <|end|>
        break
    generated.append(token)
    for name, value in zip(names[1:], out[1:]):
        feed[name.replace("present_", "past_")] = value
    feed["input_ids"] = np.array([[token]])
print(tokenizer.decode(generated, skip_special_tokens=False))
