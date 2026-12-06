"""Compile ResNet-50 (torchvision architecture, random weights: speed only) with a given multicore setup.
Usage: compile_r50.py NAME MODE CORES RESOURCES BATCH [extra CompilerConfig JSON]"""
import json, sys
from pathlib import Path
import numpy as np
NAME, MODE, NC, RES, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
EXTRA = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
ROOT = Path.home() / "layerprof" / "r50c"
ROOT.mkdir(exist_ok=True)
import os
PART = os.environ.get("PART", "")  # "l1": stem+maxpool+layer1, "l2": ... +layer2 (stage A)
src = ROOT / f"resnet50{PART}_b{B}.onnx"
if not src.exists():
    import torch, torchvision
    torch.manual_seed(0)
    net = torchvision.models.resnet50(weights=None).eval()
    if PART:
        mods = [net.conv1, net.bn1, net.relu, net.maxpool, net.layer1] + ([net.layer2] if PART == "l2" else [])
        net = torch.nn.Sequential(*mods).eval()
    torch.onnx.export(net, torch.randn(B, 3, 224, 224), str(src), opset_version=17,
                      input_names=["x"], output_names=["y"], dynamo=False)
from axelera import compiler
from axelera.compiler.config import CompilerConfig, MulticoreMode
cfg = CompilerConfig(multicore_mode=MulticoreMode(MODE), aipu_cores_used=NC, resources_used=RES, **EXTRA)
rng = np.random.default_rng(0)
calib = (rng.uniform(-2, 2, (B, 3, 224, 224)).astype(np.float32) for _ in range(8))
q = compiler.quantize(model=str(src), calibration_dataset=calib, config=cfg)
out = ROOT / NAME
compiler.compile(model=q, config=cfg, output_dir=out)
print("COMPILED", out, flush=True)
