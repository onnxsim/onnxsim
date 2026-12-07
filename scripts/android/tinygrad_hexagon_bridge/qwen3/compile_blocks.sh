#!/bin/bash
# Compile the Qwen3 row-block programs (export_blocks.py) for a v68+ cDSP with ../onnx_remote/compile_v69.sh, the
# onnx-remote-compiler command: group-wise int4 GEMMs on the HMX (ONNX_Q4_HMX=1), the other matmuls as HMX fp16
# (GEMM_FP16=1), a 3 MB HMX tile pool, no HMX weight prefetch ahead (as ../plamo3/compile_blocks.sh), and the RoPE's two
# halves kept as a loop so it is vector code (HVX_EW_DROP_MASKED=1: the q RoPE 350 -> 6 us per layer).
#   compile_blocks.sh ONNX_DIR OUT_DIR          (HEXAGON_ARCH defaults to v68: the Radxa Dragon Q8B's SC8280XP)
# Needs TINYGRAD_ROOT (onnxsim/tinygrad, branch bevformer-onnx-remote), HEXAGON_SDK_ROOT, HEXAGON_TOOLCHAIN (.../Tools).
set -eo pipefail
src=$1; out=$2
: "${TINYGRAD_ROOT:?set TINYGRAD_ROOT to the tinygrad fork checkout}"
: "${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT}"
: "${HEXAGON_TOOLCHAIN:?set HEXAGON_TOOLCHAIN}"
export HEXAGON_ARCH="${HEXAGON_ARCH:-v68}" PYTHON="${PYTHON:-python3}" CC="${CC:-clang-19}"
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for onnx in "$src"/chunk_*.onnx; do
  b=$(basename "$onnx" .onnx)
  [ -s "$out/$b.tghx" ] && [ "$out/$b.tghx" -nt "$onnx" ] && continue
  ONNX_Q4_HMX=1 GEMM_FP16=1 HMX=1 HMX_VTCM_KB="${HMX_VTCM_KB:-3072}" HMX_PF_AHEAD=0 HVX_EW_DROP_MASKED="${HVX_EW_DROP_MASKED:-1}" \
    "$here/../onnx_remote/compile_v69.sh" "$onnx" "$out/$b.tghx" "$out/$b.manifest.json" 2>&1 | tail -1
done
