// SPDX-License-Identifier: Apache-2.0
//
// C++ ports of three formerly Python-only modules modelled on AMD Quark's
// rotation and block-format machinery, registered in the pass registry
// (pass_registry.h) so every binding (Python, C, Rust, WASM) reaches them:
//
//   HadamardFactorOrder / HadamardFactor / HadamardMatrix / HadamardRotation
//       <- onnxsim/quark_hadamard.py  (pass "hadamard_rotation")
//   QuarkRotateModel
//       <- onnxsim/quark_quarot.py rotate_model  (pass "quark_rotate_model")
//   Bfp16 / BfpPrime / Mx / Fp16Round / Bf16Round
//       <- onnxsim/quark_block_formats.py bfp16 / bfp_prime / mx /
//          fp16_round / bf16_round  (passes "quark_bfp16",
//          "quark_bfp_prime", "quark_mx", "quark_fp16_round",
//          "quark_bf16_round", which fake-quantize float initializers)
//
// The arithmetic follows the numpy originals bit for bit: float32 element
// math, numpy's round-half-to-even, NaN propagation of np.minimum /
// np.maximum, numpy's float -> half conversion (NaN payloads included). The
// rotation's float64 matrix products accumulate each output with one fused
// multiply-add per term in index order -- the order OpenBLAS's dgemm kernels
// use -- so the float32 weights match the numpy/BLAS original (and Quark).
// The Python modules now delegate to these; tests/test_ported_quark_rotation.py
// checks them through the registry.

#pragma once

#include <onnx/onnx_pb.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace onnxsim {

// ---------------------------------------------------------------------------
// Hadamard matrices (Quark's R1 matrix)

// The orders of Quark's tabulated Hadamard matrices, largest first (the order
// Quark tries them in): 172, 156, 140, 108, 60, 52, 40, 36, 28, 20, 12.
const std::vector<int64_t>& KnownHadamardSizes();

// K for size n: 1 for a power of two, else the largest tabulated K dividing n
// with a power-of-two quotient. Throws std::invalid_argument("Could not find
// an Hadamard matrix for the size n=<n>.") -- Quark's message -- otherwise.
int64_t HadamardFactorOrder(int64_t n);

// H_K as a row-major +-1 matrix (the Sylvester matrix of order n when n is a
// power of two); `k` receives K. Throws like HadamardFactorOrder.
std::vector<double> HadamardFactor(int64_t n, int64_t* k = nullptr);

// The unnormalized +-1 matrix kron(H_K, H_{n/K}), row-major [n, n].
std::vector<double> HadamardMatrix(int64_t n);

// Quark's R1 matrix: HadamardMatrix(n) * (1 / sqrt_n) without signs, and
// (diag(signs) @ H) / sqrt_n_f32 with them (Quark's random Hadamard divides by
// a float32 sqrt). `sqrt_n` / `sqrt_n_f32` default to the correctly rounded
// float64 / float32 square roots of n; callers that must match torch (whose
// float64 sqrt is not always correctly rounded) pass torch's values. Throws
// std::invalid_argument("signs must be <n> values of +-1").
std::vector<double> HadamardRotation(
    int64_t n, const std::vector<double>* signs = nullptr,
    std::optional<double> sqrt_n = std::nullopt,
    std::optional<double> sqrt_n_f32 = std::nullopt);

// ---------------------------------------------------------------------------
// QuaRot R1 rotation folded into the weights

// Folds the orthogonal row-major [d, d] rotation `r` into `model` per the
// "R1_pairs" of `rotation_config_json` (Quark's QuaRotConfig JSON; see
// onnxsim/quark_quarot.py): norm scales/biases are folded into the readers,
// writers' output channels are rotated (W R, bias R^T b, the first pair's
// leading Gather table as W @ R), readers' input channels inversely (R^T W).
// Throws std::invalid_argument with the Python original's messages.
onnx::ModelProto QuarkRotateModel(const onnx::ModelProto& model,
                                  const std::string& rotation_config_json,
                                  const std::vector<double>& r, int64_t d);

// ---------------------------------------------------------------------------
// Block floating point / microscaling fake quantizers (float32 in and out).
// `shape` is the tensor's shape (the data is row-major); blocks run along
// `axis` (negative counts from the end); a non-multiple axis length is
// zero-padded for the computation. `rounding` is "std", "dpu" or "py3".
// Errors throw std::invalid_argument with the Python original's messages.

std::vector<float> Bfp16(const std::vector<float>& x,
                         const std::vector<int64_t>& shape, int64_t bit_width,
                         int64_t block_size, int64_t axis,
                         const std::string& rounding);

std::vector<float> BfpPrime(const std::vector<float>& x,
                            const std::vector<int64_t>& shape,
                            int64_t bit_width, int64_t block_size,
                            int64_t sub_block_size,
                            int64_t sub_block_shift_bits, int64_t axis,
                            const std::string& rounding);

// element_dtype: fp8_e5m2, fp8_e4m3, fp6_e3m2, fp6_e2m3, fp4_e2m1 or int8.
std::vector<float> Mx(const std::vector<float>& x,
                      const std::vector<int64_t>& shape,
                      const std::string& element_dtype, int64_t block_size,
                      int64_t axis, const std::string& rounding);

// float32 -> float16 / bfloat16 (ties to even, overflow -> inf) -> float32.
std::vector<float> Fp16Round(const std::vector<float>& x);
std::vector<float> Bf16Round(const std::vector<float>& x);

// Registers "hadamard_rotation", "quark_rotate_model", "quark_bfp16",
// "quark_bfp_prime", "quark_mx", "quark_fp16_round" and "quark_bf16_round".
void RegisterQuarkRotationPasses();

}  // namespace onnxsim
