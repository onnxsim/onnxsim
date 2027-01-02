"""Simplify the exported graph and compare the result with PyTorch again.

Usage: python simplify_and_check.py MODEL_DIR INPUT.onnx OUTPUT.onnx
"""

import sys

import onnx
from export import check, load

import onnxsim

model_dir, source, output = sys.argv[1:]
before = onnx.load(source)
after, _ = onnxsim.simplify(before, check_n=0)
onnx.save(after, output)
print(f"nodes: {len(before.graph.node)} -> {len(after.graph.node)}")
check(load(model_dir), output)
