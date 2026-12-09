#pragma once

// Little-endian scalar loads/stores for TensorProto::raw_data.
//
// ONNX fixes raw_data's element byte order to little-endian on every host
// (see docs/big-endian.md), so code that memcpy's raw_data bytes into native
// scalars, or native scalars into raw_data, is only correct on a little-endian
// CPU. Every raw_data <-> scalar crossing in the ported passes goes through
// these helpers instead: on a little-endian host they compile to the plain
// memcpy, on a big-endian host they swap the element's bytes.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace onnxsim {

inline constexpr bool kHostIsLittleEndian =
    std::endian::native == std::endian::little;

// Reverse the bytes of one `size`-byte element in place.
inline void ReverseBytes(void* p, size_t size) {
  auto* b = static_cast<unsigned char*>(p);
  for (size_t i = 0, j = size - 1; size > 1 && i < j; ++i, --j) {
    const unsigned char t = b[i];
    b[i] = b[j];
    b[j] = t;
  }
}

// Read one little-endian `T` (any trivially copyable scalar: float, double,
// intN_t, uintN_t, including uint16_t fp16/bf16 bit patterns) from `p`.
template <typename T>
inline T LoadLE(const void* p) {
  static_assert(std::is_trivially_copyable_v<T>);
  T v;
  std::memcpy(&v, p, sizeof(T));
  if constexpr (!kHostIsLittleEndian) ReverseBytes(&v, sizeof(T));
  return v;
}

// Write `v` to `p` as little-endian bytes.
template <typename T>
inline void StoreLE(void* p, T v) {
  static_assert(std::is_trivially_copyable_v<T>);
  if constexpr (!kHostIsLittleEndian) ReverseBytes(&v, sizeof(T));
  std::memcpy(p, &v, sizeof(T));
}

// Decode a whole little-endian buffer of `T`s. A trailing partial element is
// ignored (callers validate sizes first).
template <typename T>
inline std::vector<T> DecodeLE(const void* data, size_t nbytes) {
  std::vector<T> out(nbytes / sizeof(T));
  const auto* b = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < out.size(); ++i) out[i] = LoadLE<T>(b + i * sizeof(T));
  return out;
}
template <typename T>
inline std::vector<T> DecodeLE(const std::string& raw) {
  return DecodeLE<T>(raw.data(), raw.size());
}

// Encode `n` values as little-endian bytes (raw_data layout).
template <typename T>
inline std::string EncodeLE(const T* values, size_t n) {
  std::string out(n * sizeof(T), '\0');
  for (size_t i = 0; i < n; ++i) StoreLE<T>(&out[i * sizeof(T)], values[i]);
  return out;
}
template <typename T>
inline std::string EncodeLE(const std::vector<T>& values) {
  return EncodeLE<T>(values.data(), values.size());
}

}  // namespace onnxsim
