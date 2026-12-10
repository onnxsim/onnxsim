#pragma once

// Decoding of one side ("min" / "max") of an onnxsim.range.* annotation, as
// ranges.get_ranges does it with np.asarray(v, dtype=np.float64). Shared by
// every pass that reads range annotations (interval, zonotope, range_opt,
// numeric_analysis) so they accept and reject exactly the same bounds.

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.h"

namespace onnxsim {
namespace range_json {

// float(s) for a numeric string inside a range annotation, as
// np.asarray(s, dtype=np.float64) parses it: surrounding whitespace allowed,
// "inf"/"nan"/"infinity" in any case, no hex, no trailing garbage.
inline double ParseNumericString(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  const std::string t = s.substr(b, e - b);
  if (t.empty() || t.find_first_of("xX") != std::string::npos) {
    throw std::invalid_argument("could not convert string to float: " + s);
  }
  char* end = nullptr;
  const double d = std::strtod(t.c_str(), &end);
  if (end != t.c_str() + t.size()) {
    throw std::invalid_argument("could not convert string to float: " + s);
  }
  return d;
}

namespace detail {

// `leaf_depth` is the nesting depth of the first scalar: every scalar must
// sit at that depth, so [1, [2]] is ragged even though each level's first
// length agrees.
inline void Flatten(const json::Value& v, std::vector<double>* out,
                    std::vector<int64_t>* shape, size_t depth,
                    std::vector<bool>* seen_depth,
                    std::optional<size_t>* leaf_depth) {
  if (v.is_array()) {
    if (*leaf_depth && depth >= **leaf_depth) {
      throw std::invalid_argument("inhomogeneous range bound");
    }
    const auto& items = v.AsArray();
    if (seen_depth->size() <= depth) seen_depth->resize(depth + 1, false);
    if (!(*seen_depth)[depth]) {
      if (shape->size() != depth) {
        throw std::invalid_argument("inhomogeneous range bound");
      }
      shape->push_back(static_cast<int64_t>(items.size()));
      (*seen_depth)[depth] = true;
    } else if (shape->size() <= depth ||
               (*shape)[depth] != static_cast<int64_t>(items.size())) {
      throw std::invalid_argument("inhomogeneous range bound");
    }
    for (const auto& it : items) {
      Flatten(it, out, shape, depth + 1, seen_depth, leaf_depth);
    }
    return;
  }
  if (shape->size() > depth || (*leaf_depth && **leaf_depth != depth)) {
    throw std::invalid_argument("inhomogeneous range bound");
  }
  *leaf_depth = depth;
  if (v.is_null()) {
    out->push_back(std::numeric_limits<double>::quiet_NaN());
  } else if (v.is_string()) {
    out->push_back(ParseNumericString(v.AsString()));
  } else if (v.is_bool()) {
    out->push_back(v.AsBool() ? 1.0 : 0.0);
  } else {
    out->push_back(v.AsDouble("range bound"));  // throws for an object
  }
}

}  // namespace detail

// np.asarray(v, dtype=np.float64) of a decoded JSON bound: numbers, bools,
// numeric strings, null (NaN inside a list) and rectangular nested lists.
// Fills `vals` (row-major) and `shape`; throws std::invalid_argument for a
// ragged/inhomogeneous list, an object or a non-numeric string.
inline void FlattenBound(const json::Value& v, std::vector<double>* vals,
                         std::vector<int64_t>* shape) {
  std::vector<bool> seen;
  std::optional<size_t> leaf_depth;
  detail::Flatten(v, vals, shape, 0, &seen, &leaf_depth);
}

}  // namespace range_json
}  // namespace onnxsim
