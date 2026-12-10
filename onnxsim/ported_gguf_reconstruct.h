// SPDX-License-Identifier: Apache-2.0
//
// C++ port of onnxsim/gguf_reconstruct.py's reconstruct_gguf_graph: builds an
// ONNX graph -- structure *and* weights -- directly from a GGUF LLM
// checkpoint for a recognized decoder-only architecture (the Llama family:
// "llama", "qwen2", "mistral", including Mixtral-style com.microsoft.MoE
// checkpoints; and "gpt-oss"), then hydrates its weights from the same file
// (K-quant/legacy/MXFP4 tensors decoded to float32, exactly as
// import_gguf_weights does). See the Python module's docstrings for the
// llama.cpp sources every structural detail was checked against.
//
// The output is a faithful port: same nodes, node order, value and
// initializer names, attributes, constants (bit-exact float32 values) and
// initializer order as the Python original produced, so the serialized
// models are byte-identical. tests/test_ported_gguf_reconstruct.py checks
// this through the registry; gguf_reconstruct.py now delegates to it.
//
// Errors the Python original raised as UnsupportedArchitectureError (and the
// KeyError/ZeroDivisionError/OverflowError its arithmetic could raise) are
// thrown as std::runtime_error whose message starts with that Python
// exception's name and ": ", so the Python wrapper can re-raise the same
// type; argument-conversion errors are std::invalid_argument, and a
// malformed GGUF container throws whatever tensor_pool's GGUF reader throws.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstddef>
#include <string>
#include <vector>

namespace onnxsim {

// Prefix of the std::runtime_error message for the Python original's
// UnsupportedArchitectureError cases.
inline constexpr const char* kUnsupportedArchitecturePrefix =
    "UnsupportedArchitectureError: ";

struct GgufReconstructResult {
  onnx::ModelProto model;
  // Names of GGUF tensors present in the file but left un-hydrated (their
  // ggml_type has no decoder, or the decoded byte count does not fit the
  // initializer) -- import_gguf_weights' own `skipped`.
  std::vector<std::string> skipped;
};

// Reconstructs from a GGUF file on disk.
GgufReconstructResult ReconstructGgufGraphFromFile(const std::string& path,
                                                   int64_t batch_size = 1,
                                                   int64_t seq_len = 8);

// Reconstructs from a GGUF file already in memory (`size` bytes at `data`,
// which must stay valid for the duration of the call).
GgufReconstructResult ReconstructGgufGraphFromMemory(const char* data,
                                                     size_t size,
                                                     int64_t batch_size = 1,
                                                     int64_t seq_len = 8);

// Registers "gguf_reconstruct". Its single model input ("gguf") is either
// ignored (when the `gguf_path` option names a file) or a container model
// whose graph holds exactly one UINT8 initializer with the GGUF file's bytes
// as raw_data -- the form bindings without a filesystem (WebAssembly) use.
// Options: gguf_path (string, ""), batch_size (int, 1), seq_len (int, 8).
// info: {"skipped": [names]}.
void RegisterGgufReconstructPasses();

}  // namespace onnxsim
