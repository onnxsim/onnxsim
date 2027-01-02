"""Simplify the exported graphs and compare them with PyTorch again.

Usage: python simplify_and_check.py MODEL_DIR INPUT_DIR OUTPUT_DIR
"""

import sys
from pathlib import Path

import onnx
from export import GRAPHS, check, load

import onnxsim

model_dir, source, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
output.mkdir(parents=True, exist_ok=True)
model = load(model_dir)
for name in GRAPHS:
    before = onnx.load(source / f"{name}.onnx")
    after, _ = onnxsim.simplify(before, check_n=0)
    path = str(output / f"{name}.onnx")
    onnx.save(after, path)
    print(f"{name}: nodes {len(before.graph.node)} -> {len(after.graph.node)}")
    check(model, name, path)
