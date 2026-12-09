// SPDX-License-Identifier: Apache-2.0
//
// See ported_quark_rotation.h. Comments here note where the C++ mirrors a
// specific numpy detail that output parity with the Python originals (and,
// through them, with AMD Quark) depends on.

#include "ported_quark_rotation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.h"
#include "pass_registry.h"
#include "raw_data_le.h"

namespace onnxsim {

namespace {

// ---------------------------------------------------------------------------
// Python-style formatting for error messages

// repr() of a str: single quotes unless the text holds a ' and no ".
std::string PyRepr(const std::string& s) {
  const bool dq =
      s.find('\'') != std::string::npos && s.find('"') == std::string::npos;
  const char q = dq ? '"' : '\'';
  std::string out(1, q);
  for (unsigned char c : s) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == q) {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20 || c == 0x7f) {
      static const char* kHex = "0123456789abcdef";
      out += "\\x";
      out += kHex[c >> 4];
      out += kHex[c & 15];
    } else {
      out += static_cast<char>(c);
    }
  }
  out += q;
  return out;
}

// repr() of a shape tuple: "()", "(3,)", "(2, 3)".
std::string PyShape(const std::vector<int64_t>& dims) {
  std::string out = "(";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(dims[i]);
  }
  if (dims.size() == 1) out += ",";
  return out + ")";
}

bool IsPow2(int64_t n) { return n > 0 && (n & (n - 1)) == 0; }

int64_t Numel(const std::vector<int64_t>& dims) {
  int64_t n = 1;
  for (int64_t d : dims) n *= d;
  return n;
}

// ---------------------------------------------------------------------------
// Hadamard tables: Quark's Sloane-library matrices, one bit per entry
// (row-major, most significant bit first, 1 = +1), as hex. Generated from
// (and checked against) onnxsim/quark_hadamard.py's tables, which were
// checked against Quark's own matrices.

struct HadamardTable {
  int64_t k;
  const char* hex;
};

const HadamardTable kHadamardTables[] = {
    {12, "800d1de8eb47da3ed1f68bb49da8edc76a3b"},
    {20,
     "80000d8579ec2bcb615e9b0afcd857e6c2bf3615f9b0abcd85de6c2af361d79b0abcd895"
     "e6c8af368579bc2bcde15e6b0af3"},
    {28,
     "fffdfffec36b0df61b586bb0eac3dd87561eec3ab0b762d589bb26ac8dda35686ee1abc3"
     "770d5e1bb86ab0dec35d86f61a7ffc000ac344f2d618279ab0d13cd58489eeac044fb561"
     "2279ab19138d59c8986ade44c354f22e1a8791b0d53c8d8689e4"},
    {36,
     "ffffdfffff462ed18bfa31768c5fd18bb462be8c6da31df4636d18afa32b68c97d1a5b46"
     "8be8e2da3c5f4716d1e2fa38b68b17d2c5b498bea62da8c5f6316dc62fb18b6a317e8c5b"
     "d18bf462de8c5fa3167fffc0000b462c2e74da314173aed1880b9db68c505cedb46082e7"
     "ada31417396d19a0b98b68dd05cc5b44e82ee2da07417b16d13a0b98b699d058c5b5ce82"
     "c62d8e741a316d73a0d18b4b9d0e8c585ce8"},
    {40,
     "8000080000d8579d8579ec2bcec2bcb615eb615e9b0af9b0afcd857cd857e6c2be6c2bf3"
     "615f3615f9b0af9b0abcd85bcd85de6c2de6c2af361af361d79b0d79b0abcd8abcd895e6"
     "c95e6c8af368af368579b8579bc2bcdc2bcde15e6e15e6b0af3b0af3800007ffffd85792"
     "7a86ec2bc13d43b615e49ea19b0af64f50cd857327a8e6c2b193d4f36150c9eaf9b0a064"
     "f5bcd854327ade6c22193daf36150c9ed79b02864fabcd85432795e6c6a1938af36750c9"
     "8579b7a864c2bcd3d432e15e61ea19b0af34f50c"},
    {52,
     "a7947e34cb09053ca3f3a64848a9e11f9d3242454f08fee982122a7c47d74c109953e23c"
     "ba7084ca9f11e5d2842e54f88f2e8421f2a7c459752107957e20cba9083cabf1265c4849"
     "e51f8932e2424f28fc6996121703d3c9edfa65b81a9e6f6fd32dc0d4f37b6e99ee02a7bb"
     "db74c770153fdecba63b84a9def65d31dc654ef7b2e90ee72a77bd9740777951bdecba03"
     "bbcaadee65d81d9e576f732ec0ecf2bb7a997e072797dbd4cb2cd42429e4e07166a1214f"
     "37038b31092a79b81459884953ddc0a2c8424a9eee0d16421254e77068b210b2a63b8345"
     "90879521dc9a2c843ca80eecd12421e540776689210f2b03bb34090a79581d59a04853cb"
     "c0e7b7966a3f14f2bdb8b351f8a79dedc5988fd53cef6a2cc47ea9ef7b516623e54f7bde"
     "8b311f2a7bdeb45b88f953def1a2fc47ca96f7cd17e23e54b7be68bf10f2adbdb345f887"
     "95eded9a0fc53caf6f2cd07e29e5"},
    {60,
     "800000000000000d15b10c1f3dc95de8ad8860f9ee4aeb456c4307cf7257da2b62183e7b"
     "92bed15b10c1f3dc95f68ad8860f9ee4abb456c4307cf725dda2b62183e7b92aed15b10c"
     "1f3dc9d768ad8860f9ee4abb456c4307cf7295da2b62183e7b9caed15b10c1f3dca5768a"
     "d8860f9ee92bb456c4307cf7c95da2b62183e7be4aed15b10c1f3df25768ad8860f9eb92"
     "bb456c4307cfdc95da2b62183e7ee4aed15b10c1f3f725768ad8860f9fb92bb456c4307c"
     "bdc95da2b62183e9ee4aed15b10c1fcf725768ad8860fe7b92bb456c4307f3dc95da2b62"
     "183f9ee4aed15b10c1fcf725768ad8860be7b92bb456c4309f3dc95da2b62188f9ee4aed"
     "15b10c87cf725768ad88683e7b92bb456c43c1f3dc95da2b621e0f9ee4aed15b10b07cf7"
     "25768ad88983e7b92bb456c48c1f3dc95da2b62860f9ee4aed15b1c307cf725768ad8a18"
     "3e7b92bb456c90c1f3dc95da2b68860f9ee4aed15bc4307cf725768ade2183e7b92bb456"
     "b10c1f3dc95da2bd8860f9ee4aed15ec4307cf725768ab62183e7b92bb45db10c1f3dc95"
     "da2ad8860f9ee4aed1d6c4307cf725768ab62183e7b92bb495b10c1f3dc95da8ad8860f9"
     "ee4aedc56c4307cf72576a2b62183e7b92bb"},
    {108,
     "800000000000000000000000000d3c0b754c10b199cbdf3544bf0de9e05baa60858cce5e"
     "f9aa25f86b4f02dd53042c6672f7cd512fc3da7816ea9821633397be6a897e1ed3c0b754"
     "c10b199cbdf3544bf0b69e05baa60858cce5ef9aa25f89b4f02dd53042c6672f7cd512fc"
     "8da7816ea9821633397be6a897e86d3c0b754c10b199cbdf3544bfc369e05baa60858cce"
     "5ef9aa25fe1b4f02dd53042c6672f7cd512ff0da7816ea9821633397be6a897f86d3c0b7"
     "54c10b199cbdf3544bfc369e05baa60858cce5ef9aa25fe1b4f02dd53042c6672f7cd512"
     "bf0da7816ea9821633397be6a89df86d3c0b754c10b199cbdf3544afc369e05baa60858c"
     "ce5ef9aa297e1b4f02dd53042c6672f7cd51cbf0da7816ea9821633397be6a8a5f86d3c0"
     "b754c10b199cbdf35492fc369e05baa60858cce5ef9aa897e1b4f02dd53042c6672f7cd5"
     "c4bf0da7816ea9821633397be6aa25f86d3c0b754c10b199cbdf35d12fc369e05baa6085"
     "8cce5ef9aa897e1b4f02dd53042c6672f7cdd44bf0da7816ea9821633397be6aa25f86d3"
     "c0b754c10b199cbdf3d512fc369e05baa60858cce5ef9ea897e1b4f02dd53042c6672f7c"
     "b544bf0da7816ea9821633397be9aa25f86d3c0b754c10b199cbdfcd512fc369e05baa60"
     "858cce5efe6a897e1b4f02dd53042c6672f7f3544bf0da7816ea9821633397bf9aa25f86"
     "d3c0b754c10b199cbdfcd512fc369e05baa60858cce5ebe6a897e1b4f02dd53042c6672f"
     "df3544bf0da7816ea9821633397ef9aa25f86d3c0b754c10b199cbf7cd512fc369e05baa"
     "60858cce5fbe6a897e1b4f02dd53042c6672bdf3544bf0da7816ea982163339def9aa25f"
     "86d3c0b754c10b199caf7cd512fc369e05baa60858cce97be6a897e1b4f02dd53042c667"
     "cbdf3544bf0da7816ea98216333e5ef9aa25f86d3c0b754c10b199f2f7cd512fc369e05b"
     "aa60858ccb97be6a897e1b4f02dd53042c669cbdf3544bf0da7816ea9821633ce5ef9aa2"
     "5f86d3c0b754c10b19e72f7cd512fc369e05baa60858cb397be6a897e1b4f02dd53042c6"
     "99cbdf3544bf0da7816ea982163cce5ef9aa25f86d3c0b754c10b1e672f7cd512fc369e0"
     "5baa60858b3397be6a897e1b4f02dd53042c999cbdf3544bf0da7816ea982168cce5ef9a"
     "a25f86d3c0b754c10bc6672f7cd512fc369e05baa6085e33397be6a897e1b4f02dd53042"
     "b199cbdf3544bf0da7816ea9821d8cce5ef9aa25f86d3c0b754c10ac6672f7cd512fc369"
     "e05baa6089633397be6a897e1b4f02dd53048b199cbdf3544bf0da7816ea982858cce5ef"
     "9aa25f86d3c0b754c1c2c6672f7cd512fc369e05baa60a1633397be6a897e1b4f02dd530"
     "90b199cbdf3544bf0da7816ea988858cce5ef9aa25f86d3c0b754c842c6672f7cd512fc3"
     "69e05baa6821633397be6a897e1b4f02dd53c10b199cbdf3544bf0da7816ea9e0858cce5"
     "ef9aa25f86d3c0b754b042c6672f7cd512fc369e05baa9821633397be6a897e1b4f02dd5"
     "cc10b199cbdf3544bf0da7816eaa60858cce5ef9aa25f86d3c0b75d3042c6672f7cd512f"
     "c369e05baa9821633397be6a897e1b4f02ddd4c10b199cbdf3544bf0da7816eaa60858cc"
     "e5ef9aa25f86d3c0b7d53042c6672f7cd512fc369e05bea9821633397be6a897e1b4f02d"
     "f54c10b199cbdf3544bf0da7816baa60858cce5ef9aa25f86d3c0bdd53042c6672f7cd51"
     "2fc369e05eea9821633397be6a897e1b4f02b754c10b199cbdf3544bf0da781dbaa60858"
     "cce5ef9aa25f86d3c0add53042c6672f7cd512fc369e096ea9821633397be6a897e1b4f0"
     "8b754c10b199cbdf3544bf0da7885baa60858cce5ef9aa25f86d3c82dd53042c6672f7cd"
     "512fc369e816ea9821633397be6a897e1b4fc0b754c10b199cbdf3544bf0da7e05baa608"
     "58cce5ef9aa25f86d3f02dd53042c6672f7cd512fc369f816ea9821633397be6a897e1b4"
     "bc0b754c10b199cbdf3544bf0da9e05baa60858cce5ef9aa25f86dcf02dd53042c6672f7"
     "cd512fc36a7816ea9821633397be6a897e1b"},
    {140,
     "80000000000000000000000000000000000d855bb9860c8525f057c16d7b3e79889579ec"
     "2addcc3064292f82be0b6bd9f3cc44abcb6156ee618321497c15f05b5ecf9e62255e9b0a"
     "b7730c190a4be0af82daf67cf3112afcd855bb9860c8525f057c16d7b3e7988957e6c2ad"
     "dcc3064292f82be0b6bd9f3cc44abf36156ee618321497c15f05b5ecf9e62255f9b0ab77"
     "30c190a4be0af82daf67cf3112abcd855bb9860c8525f057c16d7b3e798895de6c2addcc"
     "3064292f82be0b6bd9f3cc44aaf36156ee618321497c15f05b5ecf9e6225d79b0ab7730c"
     "190a4be0af82daf67cf3112abcd855bb9860c8525f057c16d7b3e79889d5e6c2addcc306"
     "4292f82be0b6bd9f3cc44aaf36156ee618321497c15f05b5ecf9e6229579b0ab7730c190"
     "a4be0af82daf67cf311cabcd855bb9860c8525f057c16d7b3e7988a55e6c2addcc306429"
     "2f82be0b6bd9f3cc492af36156ee618321497c15f05b5ecf9e6289579b0ab7730c190a4b"
     "e0af82daf67cf31c4abcd855bb9860c8525f057c16d7b3e798a255e6c2addcc3064292f8"
     "2be0b6bd9f3cc912af36156ee618321497c15f05b5ecf9e6889579b0ab7730c190a4be0a"
     "f82daf67cf3c44abcd855bb9860c8525f057c16d7b3e79e2255e6c2addcc3064292f82be"
     "0b6bd9f3cb112af36156ee618321497c15f05b5ecf9e9889579b0ab7730c190a4be0af82"
     "daf67cfcc44abcd855bb9860c8525f057c16d7b3e7e62255e6c2addcc3064292f82be0b6"
     "bd9f3f3112af36156ee618321497c15f05b5ecf9f9889579b0ab7730c190a4be0af82daf"
     "67cbcc44abcd855bb9860c8525f057c16d7b3e9e62255e6c2addcc3064292f82be0b6bd9"
     "fcf3112af36156ee618321497c15f05b5ecfe79889579b0ab7730c190a4be0af82daf67f"
     "3cc44abcd855bb9860c8525f057c16d7b3f9e62255e6c2addcc3064292f82be0b6bd9fcf"
     "3112af36156ee618321497c15f05b5ecbe79889579b0ab7730c190a4be0af82daf69f3cc"
     "44abcd855bb9860c8525f057c16d7bcf9e62255e6c2addcc3064292f82be0b6bde7cf311"
     "2af36156ee618321497c15f05b5eb3e79889579b0ab7730c190a4be0af82dafd9f3cc44a"
     "bcd855bb9860c8525f057c16d7ecf9e62255e6c2addcc3064292f82be0b6bf67cf3112af"
     "36156ee618321497c15f05b5fb3e79889579b0ab7730c190a4be0af82dabd9f3cc44abcd"
     "855bb9860c8525f057c16ddecf9e62255e6c2addcc3064292f82be0b6af67cf3112af361"
     "56ee618321497c15f05bd7b3e79889579b0ab7730c190a4be0af82debd9f3cc44abcd855"
     "bb9860c8525f057c16b5ecf9e62255e6c2addcc3064292f82be0bdaf67cf3112af36156e"
     "e618321497c15f05ed7b3e79889579b0ab7730c190a4be0af82b6bd9f3cc44abcd855bb9"
     "860c8525f057c1db5ecf9e62255e6c2addcc3064292f82be0adaf67cf3112af36156ee61"
     "8321497c15f096d7b3e79889579b0ab7730c190a4be0af88b6bd9f3cc44abcd855bb9860"
     "c8525f057c85b5ecf9e62255e6c2addcc3064292f82be82daf67cf3112af36156ee61832"
     "1497c15fc16d7b3e79889579b0ab7730c190a4be0afe0b6bd9f3cc44abcd855bb9860c85"
     "25f057f05b5ecf9e62255e6c2addcc3064292f82bf82daf67cf3112af36156ee61832149"
     "7c15fc16d7b3e79889579b0ab7730c190a4be0abe0b6bd9f3cc44abcd855bb9860c8525f"
     "05df05b5ecf9e62255e6c2addcc3064292f82af82daf67cf3112af36156ee618321497c1"
     "d7c16d7b3e79889579b0ab7730c190a4be0abe0b6bd9f3cc44abcd855bb9860c8525f095"
     "f05b5ecf9e62255e6c2addcc3064292f88af82daf67cf3112af36156ee618321497c857c"
     "16d7b3e79889579b0ab7730c190a4be82be0b6bd9f3cc44abcd855bb9860c8525fc15f05"
     "b5ecf9e62255e6c2addcc3064292fe0af82daf67cf3112af36156ee618321497f057c16d"
     "7b3e79889579b0ab7730c190a4bf82be0b6bd9f3cc44abcd855bb9860c8525fc15f05b5e"
     "cf9e62255e6c2addcc3064292be0af82daf67cf3112af36156ee61832149df057c16d7b3"
     "e79889579b0ab7730c190a4af82be0b6bd9f3cc44abcd855bb9860c85297c15f05b5ecf9"
     "e62255e6c2addcc306429cbe0af82daf67cf3112af36156ee6183214a5f057c16d7b3e79"
     "889579b0ab7730c190a92f82be0b6bd9f3cc44abcd855bb9860c85c97c15f05b5ecf9e62"
     "255e6c2addcc30642a4be0af82daf67cf3112af36156ee618321d25f057c16d7b3e79889"
     "579b0ab7730c190a92f82be0b6bd9f3cc44abcd855bb9860c89497c15f05b5ecf9e62255"
     "e6c2addcc30648a4be0af82daf67cf3112af36156ee618328525f057c16d7b3e79889579"
     "b0ab7730c19c292f82be0b6bd9f3cc44abcd855bb9860ca1497c15f05b5ecf9e62255e6c"
     "2addcc30690a4be0af82daf67cf3112af36156ee6183c8525f057c16d7b3e79889579b0a"
     "b7730c1e4292f82be0b6bd9f3cc44abcd855bb9860b21497c15f05b5ecf9e62255e6c2ad"
     "dcc30990a4be0af82daf67cf3112af36156ee6188c8525f057c16d7b3e79889579b0ab77"
     "30c864292f82be0b6bd9f3cc44abcd855bb9868321497c15f05b5ecf9e62255e6c2addcc"
     "3c190a4be0af82daf67cf3112af36156ee61e0c8525f057c16d7b3e79889579b0ab7730b"
     "064292f82be0b6bd9f3cc44abcd855bb9898321497c15f05b5ecf9e62255e6c2addcc8c1"
     "90a4be0af82daf67cf3112af36156ee6860c8525f057c16d7b3e79889579b0ab773c3064"
     "292f82be0b6bd9f3cc44abcd855bb9e18321497c15f05b5ecf9e62255e6c2addcb0c190a"
     "4be0af82daf67cf3112af36156ee9860c8525f057c16d7b3e79889579b0ab77cc3064292"
     "f82be0b6bd9f3cc44abcd855bbe618321497c15f05b5ecf9e62255e6c2addf30c190a4be"
     "0af82daf67cf3112af36156eb9860c8525f057c16d7b3e79889579b0ab7dcc3064292f82"
     "be0b6bd9f3cc44abcd855bee618321497c15f05b5ecf9e62255e6c2adf730c190a4be0af"
     "82daf67cf3112af36156bb9860c8525f057c16d7b3e79889579b0abddcc3064292f82be0"
     "b6bd9f3cc44abcd855eee618321497c15f05b5ecf9e62255e6c2ab7730c190a4be0af82d"
     "af67cf3112af3615dbb9860c8525f057c16d7b3e79889579b0aaddcc3064292f82be0b6b"
     "d9f3cc44abcd85d6ee618321497c15f05b5ecf9e62255e6c2ab7730c190a4be0af82daf6"
     "7cf3112af361d5bb9860c8525f057c16d7b3e79889579b0aaddcc3064292f82be0b6bd9f"
     "3cc44abcd8956ee618321497c15f05b5ecf9e62255e6c8ab7730c190a4be0af82daf67cf"
     "3112af36855bb9860c8525f057c16d7b3e79889579bc2addcc3064292f82be0b6bd9f3cc"
     "44abcde156ee618321497c15f05b5ecf9e62255e6b0ab7730c190a4be0af82daf67cf311"
     "2af3"},
    {156,
     "e504c320a7e2614a191f9a2909459c6a0edc158f282619053f130a50c8fcd1484a2ca350"
     "76e0acf94130c829f898528647e68a4251611a83b70567ca0986415fc4c294321f345212"
     "8b08d41db82b3e504c320afe2614a190f9a290945c46a0edc159f282619047f130a50ca7"
     "cd1484a2e235076e0a4f94130c823f898528673e68a4251311a83b705a7ca0986411fc4c"
     "294319f3452128d88d41db8253e504c3208fe2614a1acf9a290942c46a0edc129f282619"
     "047f130a50d67cd1484a56235076e014f94130c923f8985284b3e68a4252b11a83b700a7"
     "ca0986591fc4c294059f3452129588d41db8053e504c32c8fe2614a22cf9a29090ac46a0"
     "edc829f282618647f130a51167cd1484856235076e414f94130c323f89852a8b3e68a420"
     "2b11a83b720a7ca0986191fc4c295459f3452141588d41db9053e504c30c8fe26148a2cf"
     "9a290e0ac46a0edc829f282608647f130a65167cd14870562350766414f941314323f898"
     "5128b3e68a4382b11a83b320a7ca098a191fc4c289459f34525c1588d41d19053e504c50"
     "c8fe26144a2cf9a296e0ac46a0e0c829f282728647f130825167cd14b70562350786414f"
     "941294323f8986128b3e68a5b82b11a83c320a7ca094a191fc4c109459f3456dc1588d41"
     "619053e504a50c8fe26084a2cf9a2f6e0ac46a030c829f282528647f132425167cd13b70"
     "562350986414f940294323f8992128b3e689db82b11a84c320a7ca014a191fc4e909459f"
     "340edc1588d42619053e510a50c8fe25484a2cf9a076e0ac46a130c829f298528647f10a"
     "425167cd03b70562350986414f94c294323f8852128b3e6c1db82b11a04c320a7ca614a1"
     "91fc62909459f320edc1588d82619053e530a50c8fe11484a2cf9d076e0ac464130c829f"
     "298528647f28a425167ca83b705623a0986414f84c294323fb452128b3e541db82b11504"
     "c320a7c2614a191fda2909459f6a0edc1588282619053f130a50c8fcd1484a2cfb5076e0"
     "ac494130c829f898528647e68a4251679a83b70562ca0986414fc4c294323f3452128b38"
     "d41db82b10ecf5af371ca0986414dcaf891f53f3452128b30767ad79b9e504c320a6e57c"
     "48fa9f9a290945903b3d6bcddf28261905372be247d4fcd1484a2c01d9eb5e6ef94130c8"
     "2bb95f123ea3e68a4251680ecf5af367ca0986415dcaf891f51f3452128bc0767ad79b3e"
     "504c3208ee57c48facf9a290945e03b3d6bcc9f28261906772be247d67cd1484a2701d9e"
     "b5e74f94130c813b95f123eb3e68a4251b80ecf5af2a7ca0986429dcaf891f59f3452128"
     "dc0767ad7853e504c3214ee57c48facf9a290946e03b3d6bc29f2826192a772be247967c"
     "d1484a3701d9eb5e14f94130cb53b95f1238b3e68a4259b80ecf5ae0a7ca09867a9dcaf8"
     "91c59f345212cdc0767ad7053e504c33d4ee57c48a2cf9a2909e6e03b3d6a829f28261be"
     "a772be245167cd1484f3701d9eb4414f94130df53b95f1228b3e68a4279b80ecf5b20a7c"
     "a0984fa9dcaf891459f34521bcdc0767ad9053e504c07d4ee57c4ca2cf9a2905e6e03b3d"
     "6c829f282623ea772be225167cd148af3701d9ea6414f941311f53b95f1128b3e68a4d79"
     "b80ecf4320a7ca0988fa9dcaf889459f34526bcdc0767a19053e504e47d4ee57c04a2cf9"
     "a29b5e6e03b3d0c829f282523ea772be425167cd145af3701d9f86414f941091f53b95f2"
     "128b3e68aad79b80ecec320a7ca0848fa9dcaf909459f345d6bcdc0766619053e506247d"
     "4ee57c84a2cf9a2eb5e6e03b330c829f283123ea772ba425167cd1f5af3701d8986414f9"
     "43891f53b95d2128b3e687ad79b80ec4c320a7ca3c48fa9dcaa909459f343d6bcdc07626"
     "19053e53e247d4ee51484a2cf9a9eb5e6e03a130c829f29f123ea7728a425167cdcf5af3"
     "701c0986414f96f891f53b9452128b3e667ad79b80f04c320a7c97c48fa9dca2909459f3"
     "b3d6bcdc0682619053e6be247d4ee51484a2cf9d9eb5e6e034130c829f15f123ea7768a4"
     "25167cecf5af3700a0986414f8af891f53bb452128b3e767ad79b80504c320a7e57c48fa"
     "9d9a2909459f3b3d6bcdc1282619053f2be247d4ecd1484a2cf1d9eb5e6e194130c829f9"
     "5f123ea7668a4251671975bdae991a83b7056394130c8298767ad79b80cbaded74c8d41d"
     "b82b3ca098641483b3d6bcdc065d6f6ba646a0edc15be504c320a01d9eb5e6e832eb7b5d"
     "2235076e0adf2826190500ecf5af37c1975bdae911a83b7054f94130c82c0767ad79b60c"
     "baded7588d41db82a7ca098641603b3d6bcd3065d6f6bac46a0edc153e504c320f01d9eb"
     "5e69832eb7b5d6235076e0a9f2826190380ecf5af34c1975bdaeb11a83b7054f94130c85"
     "c0767ad79a60cbaded7588d41db80a7ca098646e03b3d6bcd3065d6f6aac46a0edc053e5"
     "04c323701d9eb5ee9832eb7b456235076e029f2826191b80ecf5af74c1975bda2b11a83b"
     "7014f94130ccdc0767ad7ba60cbadec1588d41dba0a7ca098666e03b3d6b5d3065d6f60a"
     "c46a0edd053e504c373701d9eb5ae9832eb7b056235076c829f28261f9b80ecf5ad74c19"
     "75bd82b11a83b6414f94130bcdc0767ad6ba60cbadfc1588d41db20a7ca0985e6e03b3d6"
     "b5d3065d6ee0ac46a0ed9053e504c2f3701d9ebdae9832eb77056235074c829f2826579b"
     "80ecf5ed74c1975bb82b11a8386414f94136bcdc0767af6ba60cbacdc1588d41c320a7ca"
     "09b5e6e03b3d7b5d3065d76e0ac46a0e19053e504daf3701d9ebdae9832ebb7056235070"
     "c829f2822d79b80ecfded74c1975db82b11a8186414f94156bcdc07676f6ba60cbaedc15"
     "88d40c320a7ca0eb5e6e03b3b7b5d3065c76e0ac46a2619053e5075af3701d95bdae9832"
     "e3b7056235130c829f287ad79b80ecaded74c1961db82b11a8986414f943d6bcdc076d6f"
     "6ba60ca0edc1588d44c320a7ca1eb5e6e03beb7b5d3065076e0ac4682619053e54f5af37"
     "01d75bdae983283b7056234130c829f2e7ad79b80ebaded74c1941db82b11a0986414f93"
     "3d6bcdc075d6f6ba60ca0edc1588d04c320a7cd9eb5e6e032eb7b5d3075076e0ac468261"
     "9053e6cf5af3701975bdae983a83b7056214130c829f767ad79b80cbaded74c0d41db82b"
     "10a0986414fbb3d6bcdc065d6f6ba606a0edc158a504c320a79d9eb5e6e032eb7b5d3035"
     "076e0ac72826190538ecf5af37072be247d4e32eb7b5d33c4c294323f282619053b95f12"
     "3ea61975bdae9be2614a191f94130c829dcaf891f520cbaded74ff130a50c8fca0986414"
     "ee57c48fa9065d6f6ba7f898528643e504c320a772be247d5832eb7b5d1fc4c294321f28"
     "2619053b95f123eac1975bdae8fe2614a194f94130c829dcaf891f460cbaded747f130a5"
     "0ca7ca0986414ee57c48fb3065d6f6ba3f898528653e504c320a772be247c9832eb7b5d1"
     "fc4c294329f282619053b95f123f4c1975bdac8fe2614a194f94130c8a9dcaf891fa60cb"
     "aded647f130a508a7ca09864d4ee57c48fd3065d6f6b23f898528053e504c32ea772be24"
     "6e9832eb7b591fc4c294029f282619f53b95f12374c1975bd8c8fe2614a414f94130cfa9"
     "dcaf890ba60cbadec647f130a520a7ca09867d4ee57c495d3065d6f4323f898529053e50"
     "4c33ea772be25ae9832eb7a191fc4c294829f282611f53b95f12d74c1975bd0c8fe2614e"
     "414f941308fa9dcaf896ba60cbade8647f130a320a7ca09847d4ee57c5b5d3065d6d4323"
     "f898519053e504c23ea772be3dae9832eb4a191fc4c28c829f282691f53b95f1ed74c197"
     "5a50c8fe26106414f941348fa9dcaf8f6ba60cbad28647f130c320a7ca09247d4ee57d7b"
     "5d3065d694323f898619053e504123ea772bfbdae9832e94a191fc4c30c829f282891f53"
     "b95eded74c1974a50c8fe26186414f941c48fa9dcaf6f6ba60cb8528647f134c320a7ca0"
     "e247d4ee56b7b5d3065c294323f89a619053e50f123ea772b5bdae9832e14a191fc4930c"
     "829f28f891f53b95aded74c1970a50c8fe20986414f947c48fa9dcbd6f6ba60c98528647"
     "f104c320a7cabe247d4ee4eb7b5d3064c294323f882619053e55f123ea77375bdae98326"
     "14a191fc4130c829f2af891f53b8baded74c1930a50c8fe20986414f957c48fa9dc5d6f6"
     "ba60c98528647f504c320a7c2be247d4ef2eb7b5d3044c294323fa82619053e95f123ea7"
     "7975bdae9822614a191f94130c829fcaf891f53acbaded74c3130a50c8fca0986414fe57"
     "c48fa9c65d6f6ba63898528647e504c320a7"},
    {172,
     "8cf5d9baf31bf0a6d943f7acaf42f535e3d260192f1467aecdd799df8536ca1fbd657a17"
     "a9af1e9300c978233d766ebccefc29b650ffeb2bd0bd4d38f498064bc119ebb375e777e1"
     "4db287df595e85ea69c7a4c0325e88cf5d9baf3bbf0a6d943efacaf42f530e3d260192fc"
     "467aecdd79ddf8536ca1d7d657a17a9c71e9300c976233d766ebdeefc29b650ebeb2bd0b"
     "d4e38f498064b3119ebb375ff77e14db2875f595e85ea71c7a4c0325988cf5d9baffbbf0"
     "a6d941afacaf42f578e3d260192cc467aecdd6fddf8536ca0d7d657a17abc71e9300c9e6"
     "233d766ea7eefc29b6526beb2bd0bd5e38f498064f3119ebb3743f77e14db2935f595e85"
     "eaf1c7a4c0327988cf5d9ba1fbbf0a6d969afacaf42f178e3d26019bcc467aecdd0fddf8"
     "536c94d7d657a17cbc71e9300c5e6233d766e87eefc29b66a6beb2bd0ba5e38f49806af3"
     "119ebb3743f77e14db3535f595e8592f1c7a4c03d7988cf5d9aa1fbbf0a6dba9afacaf42"
     "c978e3d2601ebcc467aecc50fddf8536fd4d7d657a164bc71e930075e6233d767287eefc"
     "29b5ea6beb2bd0b25e38f4980baf3119ebb3943f77e14daf535f595e8192f1c7a4c0dd79"
     "88cf5d8ca1fbbf0a6d7a9afacaf40c978e3d2606ebcc467aed650fddf8534bd4d7d657a0"
     "64bc71e930375e6233d77b287eefc2985ea6beb2bd0325e38f4989baf3119ebad943f77e"
     "14c2f535f595e8192f1c7a4ccdd7988cf5d6ca1fbbf0a617a9afacaf00c978e3d2666ebc"
     "c467afb650fddf8510bd4d7d6578064bc71e93b375e6233d6db287eefc2a85ea6beb2bc0"
     "325e38f49d9baf3119ea6d943f77e1742f535f595e0192f1c7a4ecdd7988cf536ca1fbbf"
     "0ba17a9afacab00c978e3d2766ebcc467a9b650fddf87d0bd4d7d6518064bc71e9bb375e"
     "6233d4db287eefc1e85ea6beb2cc0325e38f45d9baf3119ea6d943f77e2f42f535f59260"
     "192f1c7aaecdd7988ce536ca1fbbf17a17a9afac9300c978e3dd766ebcc46629b650fddf"
     "abd0bd4d7d6498064bc71eebb375e623214db287eefd5e85ea6beb24c0325e38ff5d9baf"
     "31190a6d943f77caf42f535f5d260192f1c77aecdd7988d8536ca1fbbe57a17a9afae930"
     "0c978e33d766ebcc47c29b650fddf2bd0bd4d7d7498064bc719ebb375e623e14db287eed"
     "95e85ea6befa4c0325e38cf5d9baf311f0a6d943f76caf42f535f3d260192f1c67aecdd7"
     "989f8536ca1fb9657a17a9af9e9300c978e33d766ebcc4fc29b650fdeb2bd0bd4d78f498"
     "064bc719ebb375e637e14db287ef595e85ea6bc7a4c0325e3207ac935e0519ebb375e60e"
     "16cff36877595e85ea6b103d649af028cf5d9baf3070b67f9b43facaf42f535881eb24d7"
     "80467aecdd79a385b3fcda1fd657a17a9a440f5926bc0233d766ebcf1c2d9fe6d0beb2bd"
     "0bd4d2207ac935e1119ebb375e78e16cff3685f595e85ea61103d649af188cf5d9baf1c7"
     "0b67f9b42facaf42f530881eb24d78c467aecdd78e385b3fcda57d657a17a90440f5926b"
     "c6233d766ebc71c2d9fe6d6beb2bd0bd402207ac935f3119ebb375c38e16cff36b5f595e"
     "85ea81103d649af988cf5d9bae1c70b67f9b1afacaf42f5c0881eb24d7cc467aecdd50e3"
     "85b3fcdcd7d657a17ae0440f5926be6233d766ea871c2d9fe6a6beb2bd0bdf02207ac934"
     "f3119ebb377438e16cff3535f595e85e781103d649b7988cf5d9b9a1c70b67f9a9afacaf"
     "42fbc0881eb24cbcc467aecded0e385b3fcd4d7d657a175e0440f59275e6233d766f6871"
     "c2d9fe6a6beb2bd0baf02207ac93af3119ebb35b438e16cff7535f595e85d781103d649d"
     "7988cf5d98da1c70b67ffa9afacaf426bc0881eb24ebcc467aece6d0e385b3fbd4d7d657"
     "a135e0440f59375e6233d76736871c2d9fdea6beb2bd09af02207ac9baf3119ebb39b438"
     "e16cfaf535f595e84d781103d64dd7988cf5dbcda1c70b6797a9afacaf426bc0881eb26e"
     "bcc467aefe6d0e385b38bd4d7d657a935e0440f59375e6233d77f36871c2d985ea6beb2b"
     "d49af02207ad9baf3119ebbf9b438e16cc2f535f595e24d781103d6cdd7988cf5ffcda1c"
     "70b6217a9afacaf926bc0881eb66ebcc467adfe6d0e385b50bd4d7d657c935e0440f5b37"
     "5e6233d4ff36871c2de85ea6beb2b649af02207bd9baf3119ea7f9b438e16f42f535f595"
     "b24d781103cecdd7988cf73fcda1c70b7a17a9afaca5926bc0881f766ebcc46799fe6d0e"
     "385bd0bd4d7d65ac935e0440ebb375e6233ecff36871c2de85ea6beb2d649af022075d9b"
     "af3119f67f9b438e12f42f535f59eb24d781103aecdd7988cdb3fcda1c70d7a17a9afacf"
     "5926bc0881d766ebcc466d9fe6d0e382bd0bd4d7d67ac935e0441ebb375e62316cff3687"
     "1c15e85ea6beb3d649af0220f5d9baf3118b67f9b438e4af42f535f51eb24d781107aecd"
     "d7988c5b3fcda1c7657a17a9afa0f5926bc0893d766ebcc442d9fe6d0e3b2bd0bd4d7d07"
     "ac935e0459ebb375e62216cff36871d95e85ea6be03d649af022cf5d9baf3130b67f9b43"
     "8acaf42f535f81eb24d781067aecdd798b85b3fcda1c5657a17a9af40f5926bc0833d766"
     "ebcc5c2d9fe6d0e6b2bd0bd4d714d42f42b298f498064bc633d766ebcc103d649af020a6"
     "a17a1595c7a4c0325e119ebb375e6081eb24d78105350bd0acae3d260192f08cf5d9baf3"
     "440f5926bc0829a85e856471e9300c978467aecdd79a207ac935e0414d42f42b238f4980"
     "64be233d766ebc9103d649af0a0a6a17a1591c7a4c0325f119ebb375e0881eb24d785053"
     "50bd0ad8e3d260192d88cf5d9baf0440f5926bc2829a85e857c71e9300c94c467aecdd78"
     "2207ac935e9414d42f42be38f498064a6233d766eb81103d649afca0a6a17a14f1c7a4c0"
     "3273119ebb375c0881eb24d76505350bd0b78e3d260193988cf5d9bae0440f5926bb2829"
     "a85e84bc71e9300cbcc467aecdd702207ac93559414d42f425e38f498065e6233d766ef8"
     "1103d649aaca0a6a17a12f1c7a4c032f3119ebb373c0881eb24d56505350bd0978e3d260"
     "197988cf5d9bde0440f59262b2829a85e84bc71e9300ebcc467aecdaf02207ac93159414"
     "d42f525e38f498075e6233d766d781103d6490aca0a6a17b92f1c7a4c03af3119ebb36bc"
     "0881eb24856505350bcc978e3d2601d7988cf5d9b5e0440f59242b2829a85e64bc71e930"
     "2ebcc467aec9af02207ac9a159414d42e325e38f498375e6233d764d781103d64d0aca0a"
     "6a16192f1c7a4c1baf3119ebb26bc0881eb2e856505350a0c978e3d260dd7988cf5d935e"
     "0440f59f42b2829a84064bc71e9326ebcc467aec9af02207ac7a159414d420325e38f49b"
     "375e6233d724d781103d6bd0aca0a6a00192f1c7a4d9baf3119eb926bc0881eb5e856505"
     "35100c978e3d26cdd7988cf5c935e0440f52f42b2829a98064bc71e9366ebcc467ae49af"
     "02207a17a159414d4c0325e38f4bb375e6233d324d781103d0bd0aca0a6a60192f1c7a5d"
     "9baf3119ed926bc0881e85e85650535300c978e3d2ecdd7988cf2c935e0440f42f42b282"
     "9a98064bc71e9766ebcc467d649af02207a17a159414c4c0325e38f6bb375e6233eb24d7"
     "8110350bd0aca0a7260192f1c7b5d9baf3119f5926bc0881a85e85650529300c978e3fae"
     "cdd7988cfac935e0440d42f42b2829498064bc71fd766ebcc463d649af02206a17a15941"
     "5a4c0325e38debb375e6231eb24d78110350bd0aca0bd260192f1c4f5d9baf3118f5926b"
     "c0889a85e856505e9300c978e27aecdd798887ac935e0444d42f42b282f498064bc733d7"
     "66ebcc403d649af022a6a17a159407a4c0325e399ebb375e6201eb24d78115350bd0aca0"
     "3d260192f1ccf5d9baf3140f5926bc0829a85e856511e9300c978c67aecdd798a07ac935"
     "e04385b3fcda1c29a85e856537e14db287ec67aecdd7981c2d9fe6d0e14d42f42b2bbf0a"
     "6d943f233d766ebcc8e16cff36860a6a17a1595df8536ca1f919ebb375e6c70b67f9b430"
     "5350bd0acaefc29b650f88cf5d9baf3e385b3fcda0829a85e856777e14db287c467aecdd"
     "7971c2d9fe6d1414d42f42b3bbf0a6d943e233d766ebc38e16cff368a0a6a17a15bddf85"
     "36ca1b119ebb375e1c70b67f9b4505350bd0afeefc29b650988cf5d9baf0e385b3fcdb28"
     "29a85e857f77e14db284c467aecdd7871c2d9fe6d9414d42f429fbbf0a6d9466233d766e"
     "b438e16cff36ca0a6a17a14fddf8536ca73119ebb375a1c70b67f9b6505350bd087eefc2"
     "9b657988cf5d9bad0e385b3fccb2829a85e843f77e14db2bcc467aecdd6871c2d9fe7594"
     "14d42f421fbbf0a6d95e6233d766eb438e16cff2aca0a6a17a10fddf8536caf3119ebb37"
     "da1c70b67f856505350bd287eefc29b657988cf5d9b6d0e385b3fc2b2829a85e943f77e1"
     "4db6bcc467aecd36871c2d9fe159414d42f4a1fbbf0a6df5e6233d7669b438e16cff0aca"
     "0a6a17a50fddf8536baf3119ebb3cda1c70b67e856505350bf287eefc29b5d7988cf5d9e"
     "6d0e385b3f42b2829a85d943f77e14deebcc467aecf36871c2d9fa159414d42eca1fbbf0"
     "a6b75e6233d76f9b438e16cfd0aca0a6a17650fddf8531baf3119ebbfcda1c70b67e8565"
     "053509b287eefc29cdd7988cf5dfe6d0e385b2f42b2829a86d943f77e14e6ebcc467aeff"
     "36871c2d97a159414d436ca1fbbf0a3375e6233d77f9b438e16cbd0aca0a6a1b650fddf8"
     "559baf3119eb3fcda1c70b65e856505350db287eefc2ecdd7988cf59fe6d0e385a2f42b2"
     "829aa6d943f77e1766ebcc467acff36871c2c17a159414d536ca1fbbf0bb375e6233d67f"
     "9b438e170bd0aca0a6a9b650fddf85d9baf3119eb3fcda1c70a85e856505354db287eefc"
     "2ecdd7988cfd9fe6d0e38542f42b28298a6d943f77e5766ebcc4676cff36871c2a17a159"
     "414c536ca1fbbf6bb375e6233b67f9b438e150bd0aca0a429b650fddff5d9baf31195b3f"
     "cda1c71a85e856505214db287eeffaecdd7988c2d9fe6d0e38d42f42b282b0a6d943f77b"
     "d766ebcc4616cff36871c6a17a1594178536ca1fbb9ebb375e6230b67f9b438f350bd0ac"
     "a0bc29b650fddcf5d9baf31185b3fcda1c69a85e856507e14db287eee7aecdd7988c2d9f"
     "e6d0e34d42f42b283f0a6d943f733d766ebcc4e16cff36870a6a17a15941f8536ca1fb99"
     "ebb375e6270b67f9b4385350bd0aca2fc29b650fd8cf5d9baf31"},
};

const std::vector<double>& Tabulated(int64_t k) {
  static const std::map<int64_t, std::vector<double>>* cache = [] {
    auto* m = new std::map<int64_t, std::vector<double>>();
    for (const auto& t : kHadamardTables) {
      std::vector<double> h(static_cast<size_t>(t.k * t.k));
      auto nibble = [](char c) -> int {
        return c <= '9' ? c - '0' : c - 'a' + 10;
      };
      for (int64_t idx = 0; idx < t.k * t.k; ++idx) {
        const int64_t byte = idx >> 3;
        const int v =
            (nibble(t.hex[2 * byte]) << 4) | nibble(t.hex[2 * byte + 1]);
        h[static_cast<size_t>(idx)] = ((v >> (7 - (idx & 7))) & 1) ? 1.0 : -1.0;
      }
      (*m)[t.k] = std::move(h);
    }
    return m;
  }();
  return cache->at(k);
}

// Sylvester entry (np.block([[h, h], [h, -h]]) doubling): (-1)^popcount(r&c).
inline double SylvesterEntry(uint64_t r, uint64_t c) {
  uint64_t v = r & c;
  int parity = 0;
  while (v) {
    parity ^= 1;
    v &= v - 1;
  }
  return parity ? -1.0 : 1.0;
}

std::vector<double> Sylvester(int64_t n) {
  std::vector<double> h(static_cast<size_t>(n * n));
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t c = 0; c < n; ++c) {
      h[static_cast<size_t>(r * n + c)] = SylvesterEntry(r, c);
    }
  }
  return h;
}

}  // namespace

const std::vector<int64_t>& KnownHadamardSizes() {
  static const std::vector<int64_t> sizes = {172, 156, 140, 108, 60, 52,
                                             40,  36,  28,  20,  12};
  return sizes;
}

int64_t HadamardFactorOrder(int64_t n) {
  if (IsPow2(n)) return 1;
  for (int64_t k : KnownHadamardSizes()) {
    if (n > 0 && n % k == 0 && IsPow2(n / k)) return k;
  }
  throw std::invalid_argument(
      "Could not find an Hadamard matrix for the size n=" + std::to_string(n) +
      ".");
}

std::vector<double> HadamardFactor(int64_t n, int64_t* k) {
  const int64_t kk = HadamardFactorOrder(n);
  if (k) *k = kk;
  if (kk == 1) return Sylvester(n);
  return Tabulated(kk);
}

std::vector<double> HadamardMatrix(int64_t n) {
  const int64_t k = HadamardFactorOrder(n);
  if (k == 1) return Sylvester(n);
  const auto& hk = Tabulated(k);
  const int64_t p = n / k;
  // np.kron(H_K, H_p)[i * p + r, j * p + c] = H_K[i, j] * H_p[r, c]
  std::vector<double> h(static_cast<size_t>(n * n));
  for (int64_t i = 0; i < k; ++i) {
    for (int64_t r = 0; r < p; ++r) {
      double* row = &h[static_cast<size_t>((i * p + r) * n)];
      for (int64_t j = 0; j < k; ++j) {
        const double a = hk[static_cast<size_t>(i * k + j)];
        for (int64_t c = 0; c < p; ++c)
          row[j * p + c] = a * SylvesterEntry(r, c);
      }
    }
  }
  return h;
}

std::vector<double> HadamardRotation(int64_t n,
                                     const std::vector<double>* signs,
                                     std::optional<double> sqrt_n,
                                     std::optional<double> sqrt_n_f32) {
  HadamardFactorOrder(n);  // the size error comes first, as in Python
  if (signs != nullptr) {
    bool ok = static_cast<int64_t>(signs->size()) == n;
    for (size_t i = 0; ok && i < signs->size(); ++i) {
      ok = std::fabs((*signs)[i]) == 1.0;
    }
    if (!ok) {
      throw std::invalid_argument("signs must be " + std::to_string(n) +
                                  " values of +-1");
    }
  }
  std::vector<double> h = HadamardMatrix(n);
  if (signs == nullptr) {
    // h * (1.0 / sqrt(n)) in float64
    const double inv =
        1.0 / (sqrt_n ? *sqrt_n : std::sqrt(static_cast<double>(n)));
    for (double& v : h) v *= inv;
  } else {
    // (s[:, None] * h) / float32 sqrt(n)
    const double s32 =
        sqrt_n_f32 ? *sqrt_n_f32
                   : static_cast<double>(std::sqrt(static_cast<float>(n)));
    for (int64_t r = 0; r < n; ++r) {
      const double s = (*signs)[static_cast<size_t>(r)];
      double* row = &h[static_cast<size_t>(r * n)];
      for (int64_t c = 0; c < n; ++c) row[c] = (s * row[c]) / s32;
    }
  }
  return h;
}

namespace {

// ---------------------------------------------------------------------------
// Initializer access (numpy_helper.to_array(...).astype(float64) and
// numpy_helper.from_array(arr.astype(float32), name))

float HalfBitsToFloat(uint16_t h);

std::vector<int64_t> Dims(const onnx::TensorProto& t) {
  return std::vector<int64_t>(t.dims().begin(), t.dims().end());
}

std::vector<double> ReadAsDouble(const onnx::TensorProto& t) {
  if (t.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::invalid_argument("initializer " + PyRepr(t.name()) +
                                " has external data, which is not loaded");
  }
  const size_t n = static_cast<size_t>(Numel(Dims(t)));
  std::vector<double> out;
  out.reserve(n);
  switch (t.data_type()) {
    case onnx::TensorProto::FLOAT:
      if (t.has_raw_data()) {
        for (float v : DecodeLE<float>(t.raw_data())) out.push_back(v);
      } else {
        for (float v : t.float_data()) out.push_back(v);
      }
      break;
    case onnx::TensorProto::DOUBLE:
      if (t.has_raw_data()) {
        out = DecodeLE<double>(t.raw_data());
      } else {
        out.assign(t.double_data().begin(), t.double_data().end());
      }
      break;
    case onnx::TensorProto::FLOAT16:
      if (t.has_raw_data()) {
        for (uint16_t v : DecodeLE<uint16_t>(t.raw_data())) {
          out.push_back(HalfBitsToFloat(v));
        }
      } else {
        for (int32_t v : t.int32_data()) {
          out.push_back(HalfBitsToFloat(static_cast<uint16_t>(v)));
        }
      }
      break;
    default:
      throw std::invalid_argument(
          "initializer " + PyRepr(t.name()) + " has data type " +
          std::to_string(t.data_type()) +
          "; only float32 / float64 / float16 tensors can be rotated");
  }
  if (out.size() != n) {
    throw std::invalid_argument("initializer " + PyRepr(t.name()) + " holds " +
                                std::to_string(out.size()) +
                                " values for shape " + PyShape(Dims(t)));
  }
  return out;
}

void WriteFloat32(onnx::TensorProto* t, const std::vector<int64_t>& dims,
                  const std::vector<double>& v) {
  const std::string name = t->name();
  t->Clear();  // CopyFrom(from_array(...)) replaces every field
  for (int64_t d : dims) t->add_dims(d);
  t->set_data_type(onnx::TensorProto::FLOAT);
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = static_cast<float>(v[i]);
  t->set_raw_data(EncodeLE(f));
  t->set_name(name);
}

// ---------------------------------------------------------------------------
// float64 matrix products. Each output accumulates one std::fma per term in
// increasing index order, starting from 0 -- what OpenBLAS's dgemm/dgemv
// kernels do for these sizes -- so the float32-rounded weights equal the
// numpy original's.

// out[.., j, c] = sum_i R[i, j] * W[.., i, c]   (R^T W, W [.., d, cols])
std::vector<double> LeftRt(const std::vector<double>& r, int64_t d,
                           const std::vector<double>& w, int64_t batch,
                           int64_t cols) {
  std::vector<double> out(w.size(), 0.0);
  for (int64_t b = 0; b < batch; ++b) {
    const double* wb = &w[static_cast<size_t>(b * d * cols)];
    double* ob = &out[static_cast<size_t>(b * d * cols)];
    for (int64_t i = 0; i < d; ++i) {
      const double* wrow = wb + i * cols;
      const double* rrow = &r[static_cast<size_t>(i * d)];
      for (int64_t j = 0; j < d; ++j) {
        const double a = rrow[j];
        double* orow = ob + j * cols;
        for (int64_t c = 0; c < cols; ++c)
          orow[c] = std::fma(a, wrow[c], orow[c]);
      }
    }
  }
  return out;
}

// out[.., row, j] = sum_i W[.., row, i] * R[i, j]   (W R, W [.., rows, d])
std::vector<double> RightR(const std::vector<double>& w, int64_t batch,
                           int64_t rows, const std::vector<double>& r,
                           int64_t d) {
  std::vector<double> out(w.size(), 0.0);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t row = 0; row < rows; ++row) {
      const double* wrow = &w[static_cast<size_t>((b * rows + row) * d)];
      double* orow = &out[static_cast<size_t>((b * rows + row) * d)];
      for (int64_t i = 0; i < d; ++i) {
        const double a = wrow[i];
        const double* rrow = &r[static_cast<size_t>(i * d)];
        for (int64_t j = 0; j < d; ++j) orow[j] = std::fma(a, rrow[j], orow[j]);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// The rotator (quark_quarot._Rotator)

struct Tensor {
  std::vector<int64_t> dims;
  std::vector<double> data;
};

class Rotator {
 public:
  Rotator(const onnx::ModelProto& model, const std::vector<double>& r,
          int64_t d)
      : m_(model), r_(r), d_(d) {
    auto* g = m_.mutable_graph();
    for (int i = 0; i < g->initializer_size(); ++i) {
      inits_[g->initializer(i).name()] = g->mutable_initializer(i);
    }
    for (const auto& n : g->node()) {
      if (!n.name().empty()) nodes_[n.name()] = &n;
    }
  }

  onnx::ModelProto Run(const json::Value& pairs) {
    std::set<std::string> readers_seen;
    const auto& list = pairs.AsArray("R1_pairs");
    for (size_t pair_idx = 0; pair_idx < list.size(); ++pair_idx) {
      const auto& pair = list[pair_idx].AsObject("an R1_pairs entry");
      std::vector<const onnx::NodeProto*> prevs = Nodes(pair, "prev_nodes");
      std::vector<const onnx::NodeProto*> nexts = Nodes(pair, "next_nodes");
      for (const auto* n : nexts) {
        if (!readers_seen.insert(n->name()).second) {
          throw std::invalid_argument(PyRepr(n->name()) +
                                      " is a next_node of more than one pair");
        }
      }
      const auto norm = pair.find("norm_node");
      if (norm != pair.end() && Truthy(norm->second)) {
        FoldNorm(Node(norm->second), nexts);
      }
      for (size_t node_idx = 0; node_idx < prevs.size(); ++node_idx) {
        const bool first_gather = pair_idx == 0 && node_idx == 0 &&
                                  prevs[node_idx]->op_type() == "Gather";
        RotateWriter(*prevs[node_idx], first_gather);
      }
      for (const auto* n : nexts) RotateReader(*n);
    }
    return std::move(m_);
  }

 private:
  static bool Truthy(const json::Value& v) {
    switch (v.type()) {
      case json::Value::Type::kNull:
        return false;
      case json::Value::Type::kBool:
        return v.AsBool();
      case json::Value::Type::kNumber:
        return v.AsDouble() != 0.0;
      case json::Value::Type::kString:
        return !v.AsString().empty();
      case json::Value::Type::kArray:
        return !v.AsArray().empty();
      case json::Value::Type::kObject:
        return !v.AsObject().empty();
    }
    return false;
  }

  const onnx::NodeProto* Node(const json::Value& name) const {
    const std::string shown =
        name.is_string() ? PyRepr(name.AsString()) : name.Dump();
    if (name.is_string()) {
      const auto it = nodes_.find(name.AsString());
      if (it != nodes_.end()) return it->second;
    }
    throw std::invalid_argument("node " + shown + " not found in the model");
  }

  std::vector<const onnx::NodeProto*> Nodes(
      const std::map<std::string, json::Value>& pair,
      const std::string& key) const {
    std::vector<const onnx::NodeProto*> out;
    const auto it = pair.find(key);
    if (it == pair.end() || it->second.is_null()) return out;
    for (const auto& v : it->second.AsArray(key)) out.push_back(Node(v));
    return out;
  }

  // Constant float32 inputs; rank: 1 = exactly rank 1, else >= rank.
  std::vector<std::string> FloatInits(const onnx::NodeProto& node,
                                      int rank) const {
    std::vector<std::string> out;
    for (const auto& x : node.input()) {
      const auto it = inits_.find(x);
      if (it == inits_.end() ||
          it->second->data_type() != onnx::TensorProto::FLOAT) {
        continue;
      }
      const int dims = it->second->dims_size();
      if (rank == 1 ? dims == 1 : dims >= rank) out.push_back(x);
    }
    return out;
  }

  std::string WeightName(const onnx::NodeProto& node) const {
    if (node.op_type() == "Gather") {
      if (node.input_size() < 1 || !inits_.count(node.input(0))) {
        throw std::invalid_argument("Gather " + PyRepr(node.name()) +
                                    " has no constant data table");
      }
      return node.input(0);
    }
    if ((node.op_type() == "MatMul" || node.op_type() == "Gemm") &&
        node.input_size() >= 2) {
      if (inits_.count(node.input(1))) return node.input(1);
      throw std::invalid_argument(node.op_type() + " " + PyRepr(node.name()) +
                                  ": weight (input 1) is not constant");
    }
    const auto cands = FloatInits(node, 2);
    if (cands.empty()) {
      throw std::invalid_argument("node " + PyRepr(node.name()) +
                                  " has no constant weight");
    }
    return cands[0];
  }

  // (in_axis, out_axis) into the weight: Gemm(transB=1) is [out, in].
  static bool InIsLast(const onnx::NodeProto& node) {
    if (node.op_type() != "Gemm") return false;
    for (const auto& a : node.attribute()) {
      if (a.name() == "transB" && a.i()) return true;
    }
    return false;
  }

  std::string BiasName(const onnx::NodeProto& node) const {
    if (node.op_type() == "Gemm" && node.input_size() >= 3 &&
        inits_.count(node.input(2))) {
      return node.input(2);
    }
    return "";
  }

  Tensor Get(const std::string& name) const {
    const auto* t = inits_.at(name);
    return {Dims(*t), ReadAsDouble(*t)};
  }

  void Put(const std::string& name, const Tensor& t) {
    WriteFloat32(inits_.at(name), t.dims, t.data);
  }

  void CheckRank2(const onnx::NodeProto& node, const Tensor& w) const {
    if (w.dims.size() < 2) {
      throw std::invalid_argument(PyRepr(node.name()) + ": weight of shape " +
                                  PyShape(w.dims) + " is not a matrix");
    }
  }

  void RotateReader(const onnx::NodeProto& node) {
    const std::string wname = WeightName(node);
    Tensor w = Get(wname);
    CheckRank2(node, w);
    const bool in_last = InIsLast(node);
    const int64_t rows = w.dims[w.dims.size() - 2];
    const int64_t cols = w.dims.back();
    const int64_t in_dim = in_last ? cols : rows;
    if (in_dim != d_) {
      throw std::invalid_argument(PyRepr(node.name()) + ": input dimension " +
                                  std::to_string(in_dim) +
                                  " != rotation size " + std::to_string(d_));
    }
    const int64_t batch = Numel(w.dims) / std::max<int64_t>(rows * cols, 1);
    // in_axis == -2: W [.., in, out] -> R^T W ;  in_axis == -1: W [out, in] ->
    // W R
    w.data = in_last ? RightR(w.data, batch, rows, r_, d_)
                     : LeftRt(r_, d_, w.data, batch, cols);
    Put(wname, w);
  }

  void RotateWriter(const onnx::NodeProto& node, bool direct) {
    (void)direct;  // W @ R and (R^T W^T)^T accumulate identically here
    if (!writers_done_.insert(node.name()).second) {
      throw std::invalid_argument(
          PyRepr(node.name()) +
          " is a prev_node of more than one pair (it would be rotated twice)");
    }
    const std::string wname = WeightName(node);
    Tensor w = Get(wname);
    CheckRank2(node, w);
    const bool out_first = InIsLast(node);  // Gemm(transB=1): [out, in]
    const int64_t rows = w.dims[w.dims.size() - 2];
    const int64_t cols = w.dims.back();
    const int64_t out_dim = out_first ? rows : cols;
    if (out_dim != d_) {
      throw std::invalid_argument(PyRepr(node.name()) + ": output dimension " +
                                  std::to_string(out_dim) +
                                  " != rotation size " + std::to_string(d_));
    }
    const int64_t batch = Numel(w.dims) / std::max<int64_t>(rows * cols, 1);
    // out_axis == -1: W [.., in, out] -> W R ;  out_axis == -2: W [out, in] ->
    // R^T W
    w.data = out_first ? LeftRt(r_, d_, w.data, batch, cols)
                       : RightR(w.data, batch, rows, r_, d_);
    Put(wname, w);
    const std::string b = BiasName(node);
    if (!b.empty()) {
      Tensor bias = Get(b);
      if (!bias.dims.empty() && bias.dims.back() == d_) {
        // np.matmul(R.T, bias): a vector, or R^T times each [d, cols] matrix
        if (bias.dims.size() == 1) {
          bias.data = LeftRt(r_, d_, bias.data, 1, 1);
        } else {
          const int64_t brows = bias.dims[bias.dims.size() - 2];
          if (brows != d_) {
            throw std::invalid_argument(
                PyRepr(node.name()) + ": bias of shape " + PyShape(bias.dims) +
                " cannot be rotated");
          }
          bias.data = LeftRt(r_, d_, bias.data,
                             Numel(bias.dims) / (brows * bias.dims.back()),
                             bias.dims.back());
        }
        Put(b, bias);
      }
    }
  }

  void FoldNorm(const onnx::NodeProto* norm,
                const std::vector<const onnx::NodeProto*>& nexts) {
    const auto vecs = FloatInits(*norm, 1);
    if (vecs.empty()) {
      throw std::invalid_argument("norm node " + PyRepr(norm->name()) +
                                  " has no constant scale");
    }
    const std::string gamma_name = vecs[0];
    const std::string beta_name = vecs.size() > 1 ? vecs[1] : "";
    const Tensor gamma = Get(gamma_name);
    Tensor beta;
    if (!beta_name.empty()) beta = Get(beta_name);
    if (gamma.dims != std::vector<int64_t>{d_}) {
      throw std::invalid_argument("norm node " + PyRepr(norm->name()) +
                                  ": scale has shape " + PyShape(gamma.dims) +
                                  ", expected (" + std::to_string(d_) + ",)");
    }
    for (const auto* nxt : nexts) {
      const std::string wname = WeightName(*nxt);
      Tensor w = Get(wname);
      CheckRank2(*nxt, w);
      const bool in_last = InIsLast(*nxt);
      const int64_t rows = w.dims[w.dims.size() - 2];
      const int64_t cols = w.dims.back();
      const int64_t in_dim = in_last ? cols : rows;
      if (in_dim != d_) {
        throw std::invalid_argument(PyRepr(nxt->name()) + ": input dimension " +
                                    std::to_string(in_dim) +
                                    " != rotation size " + std::to_string(d_));
      }
      if (!beta_name.empty()) {
        if (beta.dims != std::vector<int64_t>{d_} || w.dims.size() != 2) {
          throw std::invalid_argument("norm node " + PyRepr(norm->name()) +
                                      ": bias of shape " + PyShape(beta.dims) +
                                      " cannot be folded into " +
                                      PyRepr(nxt->name()));
        }
        // x_n W = (x_hat * gamma) W + beta W : the beta term needs the
        // *unscaled* weight. beta @ W ([in, out]) or W @ beta ([out, in]).
        const int64_t n_out = in_last ? rows : cols;
        std::vector<double> contrib(static_cast<size_t>(n_out), 0.0);
        if (in_last) {
          for (int64_t o = 0; o < rows; ++o) {
            double acc = 0.0;
            for (int64_t i = 0; i < d_; ++i) {
              acc = std::fma(w.data[static_cast<size_t>(o * cols + i)],
                             beta.data[static_cast<size_t>(i)], acc);
            }
            contrib[static_cast<size_t>(o)] = acc;
          }
        } else {
          for (int64_t i = 0; i < d_; ++i) {
            const double bi = beta.data[static_cast<size_t>(i)];
            for (int64_t o = 0; o < cols; ++o) {
              contrib[static_cast<size_t>(o)] =
                  std::fma(bi, w.data[static_cast<size_t>(i * cols + o)],
                           contrib[static_cast<size_t>(o)]);
            }
          }
        }
        const std::string b = BiasName(*nxt);
        if (b.empty()) {
          throw std::invalid_argument(
              "norm node " + PyRepr(norm->name()) + " has a bias but " +
              PyRepr(nxt->name()) +
              " has no constant bias to fold it into (use a Gemm with a bias)");
        }
        Tensor bias = Get(b);
        // bias + contrib with numpy broadcasting of a trailing [n_out]
        const int64_t last = bias.dims.empty() ? 1 : bias.dims.back();
        if (last != n_out && last != 1) {
          throw std::invalid_argument(
              "bias " + PyRepr(b) + " of shape " + PyShape(bias.dims) +
              " does not broadcast with (" + std::to_string(n_out) + ",)");
        }
        std::vector<int64_t> out_dims = bias.dims;
        if (out_dims.empty()) {
          out_dims = {n_out};
        } else {
          out_dims.back() = n_out;
        }
        const int64_t outer = Numel(out_dims) / std::max<int64_t>(n_out, 1);
        std::vector<double> sum(static_cast<size_t>(Numel(out_dims)));
        for (int64_t o = 0; o < outer; ++o) {
          for (int64_t c = 0; c < n_out; ++c) {
            const double bv =
                bias.data[static_cast<size_t>(last == 1 ? o : o * n_out + c)];
            sum[static_cast<size_t>(o * n_out + c)] =
                bv + contrib[static_cast<size_t>(c)];
          }
        }
        Put(b, Tensor{out_dims, std::move(sum)});
      }
      // W * gamma[:, None] ([in, out]) or W * gamma[None, :] ([out, in])
      for (size_t idx = 0; idx < w.data.size(); ++idx) {
        const int64_t e = static_cast<int64_t>(idx);
        const int64_t ch = in_last ? e % cols : (e / cols) % rows;
        w.data[idx] *= gamma.data[static_cast<size_t>(ch)];
      }
      Put(wname, w);
    }
    Put(gamma_name,
        Tensor{gamma.dims, std::vector<double>(gamma.data.size(), 1.0)});
    if (!beta_name.empty()) {
      Put(beta_name,
          Tensor{beta.dims, std::vector<double>(beta.data.size(), 0.0)});
    }
  }

  onnx::ModelProto m_;
  const std::vector<double>& r_;
  int64_t d_;
  std::unordered_map<std::string, onnx::TensorProto*> inits_;
  std::unordered_map<std::string, const onnx::NodeProto*> nodes_;
  std::set<std::string> writers_done_;
};

}  // namespace

onnx::ModelProto QuarkRotateModel(const onnx::ModelProto& model,
                                  const std::string& rotation_config_json,
                                  const std::vector<double>& r, int64_t d) {
  if (d < 1 || static_cast<int64_t>(r.size()) != d * d) {
    throw std::invalid_argument("rotation must be a square matrix of " +
                                std::to_string(d) + "x" + std::to_string(d) +
                                " values");
  }
  const json::Value config = json::Parse(rotation_config_json);
  const auto& obj = config.AsObject("rotation_config");
  const auto it = obj.find("R1_pairs");
  Rotator rot(model, r, d);
  if (it == obj.end() || it->second.is_null()) {
    return rot.Run(json::Value::Array());
  }
  return rot.Run(it->second);
}

// ---------------------------------------------------------------------------
// Block formats (quark_block_formats.py)

namespace {

inline uint32_t Bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

inline float FromBits(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

inline int64_t ExpField(float f) { return (Bits(f) >> 23) & 0xFF; }

// np.minimum / np.maximum: a NaN operand (the first, if both) wins; on ties
// (e.g. -0.0 vs 0.0) the second operand is returned.
inline float NpMin(float a, float b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a < b ? a : b;
}
inline float NpMax(float a, float b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a > b ? a : b;
}

// np.sign for floats: +-1, 0.0 for +-0, NaN for NaN.
inline float NpSign(float v) {
  if (v > 0) return 1.0f;
  if (v < 0) return -1.0f;
  if (v == 0) return 0.0f;
  return v;
}

enum class Rounding { kStd, kDpu, kPy3 };

Rounding ParseRounding(const std::string& mode) {
  if (mode == "py3") return Rounding::kPy3;
  if (mode == "std") return Rounding::kStd;
  if (mode == "dpu") return Rounding::kDpu;
  throw std::invalid_argument("unknown rounding mode " + PyRepr(mode));
}

// _round in float32
inline float RoundF(float v, Rounding mode) {
  switch (mode) {
    case Rounding::kPy3:
      return std::nearbyint(v);  // numpy rounds half to even
    case Rounding::kStd:
      return NpSign(v) * std::floor(std::fabs(v) + 0.5f);
    case Rounding::kDpu:
      return std::floor(v + 0.5f);
  }
  return v;
}

// The layout of a blocked axis: outer * len * inner.
struct Blocking {
  int64_t outer = 1, len = 1, inner = 1;
};

Blocking MakeBlocking(const std::vector<int64_t>& shape, size_t numel,
                      int64_t axis, int64_t block_size) {
  if (shape.empty()) {
    throw std::invalid_argument("scalar input has no block axis");
  }
  if (block_size <= 0) {
    throw std::invalid_argument("block_size must be positive");
  }
  if (static_cast<size_t>(Numel(shape)) != numel) {
    throw std::invalid_argument("data size does not match shape " +
                                PyShape(shape));
  }
  const int64_t nd = static_cast<int64_t>(shape.size());
  const int64_t a = ((axis % nd) + nd) % nd;
  Blocking b;
  for (int64_t i = 0; i < a; ++i) b.outer *= shape[static_cast<size_t>(i)];
  b.len = shape[static_cast<size_t>(a)];
  for (int64_t i = a + 1; i < nd; ++i) b.inner *= shape[static_cast<size_t>(i)];
  return b;
}

// Calls fn(idx, count) for every block: idx[k] is the flat index of the
// block's k-th element (count <= block_size; the zero padding of the
// original contributes nothing to shared exponents and is cropped).
template <typename Fn>
void ForEachBlock(const Blocking& b, int64_t block_size, Fn&& fn) {
  std::vector<size_t> idx(static_cast<size_t>(block_size));
  for (int64_t o = 0; o < b.outer; ++o) {
    for (int64_t in = 0; in < b.inner; ++in) {
      for (int64_t start = 0; start < b.len; start += block_size) {
        const int64_t count = std::min(block_size, b.len - start);
        for (int64_t k = 0; k < count; ++k) {
          idx[static_cast<size_t>(k)] =
              static_cast<size_t>((o * b.len + start + k) * b.inner + in);
        }
        fn(idx, count);
      }
    }
  }
}

// max biased exponent, Inf/NaN (255) counted as 0
int64_t SharedExpFinite(const std::vector<float>& x,
                        const std::vector<size_t>& idx, int64_t count) {
  int64_t m = 0;
  for (int64_t k = 0; k < count; ++k) {
    int64_t e = ExpField(x[idx[static_cast<size_t>(k)]]);
    if (e == 255) e = 0;
    m = std::max(m, e);
  }
  return m;
}

// _round_bits: drop `tail` low bits of `x` with rounding, never past `upper`.
inline int64_t RoundBits(bool neg, int64_t x, int64_t tail, int64_t upper,
                         Rounding mode) {
  const int64_t t = std::clamp<int64_t>(tail, 0, 40);
  const int64_t ret = x >> std::min<int64_t>(t, 62);
  const int64_t half = t > 0 ? (int64_t{1} << std::max<int64_t>(t - 1, 0)) : 0;
  const int64_t rem = x & ((int64_t{1} << t) - 1);
  int64_t tie = ret;
  switch (mode) {
    case Rounding::kStd:
      tie = ret + 1;
      break;
    case Rounding::kDpu:
      tie = neg ? ret : ret + 1;
      break;
    case Rounding::kPy3:
      tie = (ret % 2 == 1) ? ret + 1 : ret;
      break;
  }
  int64_t rounded = rem < half ? ret : (rem > half ? ret + 1 : tie);
  if (ret == upper) rounded = ret;
  if (tail == 0) rounded = x;
  if (tail > 25) rounded = 0;
  return rounded;
}

// _fake_quantize_minifloat for one float32 value
float FakeQuantizeMinifloat(float e, float max_norm, int64_t ebits,
                            int64_t mbits) {
  const int64_t bits = Bits(e);
  const int64_t exp = (bits >> 23) & 0xFF;
  const int64_t new_bias = (int64_t{1} << (ebits - 1)) - 1;
  int64_t mant = bits & 0x7FFFFF;
  const bool full = exp != 0;
  if (full) mant |= int64_t{1} << 23;
  const int64_t mant_bits = full ? 24 : 23;
  const int64_t new_exp = exp - 127 + new_bias;
  const int64_t exp_shift = new_exp > 0 ? 0 : 1 - new_exp;
  const int64_t tail = 23 - mbits + exp_shift;

  const int64_t t = std::clamp<int64_t>(tail, 0, 40);
  const int64_t ret = mant >> std::min<int64_t>(t, 62);
  const int64_t half = t > 0 ? (int64_t{1} << std::max<int64_t>(t - 1, 0)) : 0;
  const int64_t rem = mant & ((int64_t{1} << t) - 1);
  int64_t rounded =
      rem < half ? ret
                 : (rem > half ? ret + 1 : (ret % 2 == 1 ? ret + 1 : ret));
  if (tail == 0) rounded = mant;
  if (tail > 25) rounded = 0;

  const bool zero = rounded == 0;
  int64_t shifted = rounded << std::clamp<int64_t>(tail, 0, 40);
  const bool overflow = shifted >= (int64_t{1} << mant_bits);
  if (overflow && full) shifted >>= 1;
  const int64_t exp2 = overflow ? exp + 1 : exp;
  float mag = FromBits(static_cast<uint32_t>(
      ((exp2 << 23) + (shifted & 0x7FFFFF)) & 0xFFFFFFFF));
  mag = NpMin(mag, max_norm);
  float out = FromBits(static_cast<uint32_t>(
      (static_cast<int64_t>(Bits(mag)) + ((bits >> 31) << 31)) & 0xFFFFFFFF));
  if (zero) out = 0.0f;
  if (exp == 255) out = e;
  return out;
}

struct MxFormat {
  const char* name;
  int64_t ebits, mbits, emax;
  float max_norm, min_norm;
};

const MxFormat kMxFormats[] = {
    // sorted by name, as Python's sorted(_MX_FORMATS) lists them
    {"fp4_e2m1", 2, 1, 2, 6.0f, -6.0f},
    {"fp6_e2m3", 2, 3, 2, 7.5f, -7.5f},
    {"fp6_e3m2", 3, 2, 4, 28.0f, -28.0f},
    {"fp8_e4m3", 4, 3, 8, 448.0f, -448.0f},
    {"fp8_e5m2", 5, 2, 15, 57344.0f, -57344.0f},
    {"int8", 0, 8, 0, 127.0f, -128.0f},
};

}  // namespace

std::vector<float> Bfp16(const std::vector<float>& x,
                         const std::vector<int64_t>& shape, int64_t bit_width,
                         int64_t block_size, int64_t axis,
                         const std::string& rounding) {
  const Blocking b = MakeBlocking(shape, x.size(), axis, block_size);
  const Rounding mode = ParseRounding(rounding);
  const int64_t m_bits = bit_width - 9;
  std::vector<float> out(x.size());
  ForEachBlock(
      b, block_size, [&](const std::vector<size_t>& idx, int64_t count) {
        const int64_t shared = SharedExpFinite(x, idx, count);
        // np.exp2(float64).astype(float32); max_v = (2**(e+1) - scale) in
        // float64
        const float scale = static_cast<float>(
            std::ldexp(1.0, static_cast<int>(shared - 127 - (m_bits - 1))));
        const float max_v = static_cast<float>(
            std::ldexp(1.0, static_cast<int>(shared - 127 + 1)) -
            static_cast<double>(scale));
        for (int64_t k = 0; k < count; ++k) {
          const size_t i = idx[static_cast<size_t>(k)];
          const float v = x[i];
          if (ExpField(v) == 255) {
            out[i] = v;
            continue;
          }
          const float q = RoundF(v / scale, mode) * scale;
          out[i] = NpMax(-max_v, NpMin(q, max_v));
        }
      });
  return out;
}

std::vector<float> BfpPrime(const std::vector<float>& x,
                            const std::vector<int64_t>& shape,
                            int64_t bit_width, int64_t block_size,
                            int64_t sub_block_size,
                            int64_t sub_block_shift_bits, int64_t axis,
                            const std::string& rounding) {
  if (sub_block_size <= 0) {
    throw std::invalid_argument("sub_block_size must be positive");
  }
  if (block_size % sub_block_size) {
    throw std::invalid_argument(
        "block_size must be a multiple of sub_block_size");
  }
  const Blocking b = MakeBlocking(shape, x.size(), axis, block_size);
  const Rounding mode = ParseRounding(rounding);
  const int64_t m_bfp = bit_width - 9;
  const int64_t bound = (int64_t{1} << sub_block_shift_bits) - 1;
  const int64_t upper = (int64_t{1} << m_bfp) - 1;
  std::vector<float> out(x.size());
  ForEachBlock(
      b, block_size, [&](const std::vector<size_t>& idx, int64_t count) {
        int64_t shared = 0;  // raw: Inf/NaN (255) included
        for (int64_t k = 0; k < count; ++k) {
          shared = std::max(shared, ExpField(x[idx[static_cast<size_t>(k)]]));
        }
        for (int64_t s0 = 0; s0 < count; s0 += sub_block_size) {
          const int64_t s1 = std::min(count, s0 + sub_block_size);
          int64_t sub_max = 0;
          for (int64_t k = s0; k < s1; ++k) {
            sub_max =
                std::max(sub_max, ExpField(x[idx[static_cast<size_t>(k)]]));
          }
          const int64_t shift = std::min(shared - sub_max, bound);
          // (sign * 2**(shared - 127 - shift + 1 - m)) in float64, times mant
          const double pow2 = std::ldexp(
              1.0, static_cast<int>(shared - 127 - shift + 1 - m_bfp));
          for (int64_t k = s0; k < s1; ++k) {
            const size_t i = idx[static_cast<size_t>(k)];
            if (shared == 255) {
              out[i] = std::numeric_limits<float>::quiet_NaN();
              continue;
            }
            const int64_t bits = Bits(x[i]);
            const int64_t exp = (bits >> 23) & 0xFF;
            int64_t mant =
                exp == 0 ? 0 : ((bits & 0x7FFFFF) | (int64_t{1} << 23));
            const int64_t tail = shared - shift - exp + 23 - m_bfp + 1;
            const bool neg = (bits >> 31) == 1;
            mant = RoundBits(neg, mant, tail, upper, mode);
            const double sign = neg ? -1.0 : 1.0;
            const double prod = sign * pow2;
            out[i] = static_cast<float>(prod * static_cast<double>(mant));
          }
        }
      });
  return out;
}

std::vector<float> Mx(const std::vector<float>& x,
                      const std::vector<int64_t>& shape,
                      const std::string& element_dtype, int64_t block_size,
                      int64_t axis, const std::string& rounding) {
  const MxFormat* fmt = nullptr;
  for (const auto& f : kMxFormats) {
    if (element_dtype == f.name) fmt = &f;
  }
  if (fmt == nullptr) {
    std::string known;
    for (const auto& f : kMxFormats) {
      known += known.empty() ? "[" : ", ";
      known += PyRepr(f.name);
    }
    throw std::invalid_argument("unknown element_dtype " +
                                PyRepr(element_dtype) + "; known: " + known +
                                "]");
  }
  const Blocking b = MakeBlocking(shape, x.size(), axis, block_size);
  // only the int8 elements use the rounding mode (as in the original)
  const Rounding mode =
      fmt->ebits > 0 ? Rounding::kPy3 : ParseRounding(rounding);
  std::vector<float> out(x.size());
  const float implicit = 0.015625f;  // 2**-6
  ForEachBlock(
      b, block_size, [&](const std::vector<size_t>& idx, int64_t count) {
        const int64_t shared = SharedExpFinite(x, idx, count);
        const float scale = static_cast<float>(
            std::ldexp(1.0, static_cast<int>(shared - 127 - fmt->emax)));
        for (int64_t k = 0; k < count; ++k) {
          const size_t i = idx[static_cast<size_t>(k)];
          const float v = x[i];
          if (ExpField(v) == 255) {
            out[i] = v;
            continue;
          }
          const float element = v / scale;
          float q;
          if (fmt->ebits > 0) {
            q = FakeQuantizeMinifloat(element, fmt->max_norm, fmt->ebits,
                                      fmt->mbits);
          } else {
            q = RoundF(element / implicit, mode);
            q = NpMax(fmt->min_norm, NpMin(q, fmt->max_norm));
            q = q * implicit;
          }
          out[i] = scale * q;
        }
      });
  return out;
}

namespace {

// numpy's npy_floatbits_to_halfbits (round half to even; NaN payloads kept
// as (sig >> 13), forced non-zero).
uint16_t FloatBitsToHalfBits(uint32_t f) {
  const uint16_t h_sgn = static_cast<uint16_t>((f & 0x80000000u) >> 16);
  uint32_t f_exp = f & 0x7f800000u;
  uint32_t f_sig;
  if (f_exp >= 0x47800000u) {
    if (f_exp == 0x7f800000u) {
      f_sig = f & 0x007fffffu;
      if (f_sig != 0) {
        uint16_t ret = static_cast<uint16_t>(0x7c00u + (f_sig >> 13));
        if (ret == 0x7c00u) ++ret;
        return static_cast<uint16_t>(h_sgn + ret);
      }
      return static_cast<uint16_t>(h_sgn + 0x7c00u);
    }
    return static_cast<uint16_t>(h_sgn + 0x7c00u);  // overflow to inf
  }
  if (f_exp <= 0x38000000u) {
    if (f_exp < 0x33000000u) return h_sgn;  // underflow to signed zero
    f_exp >>= 23;
    f_sig = 0x00800000u + (f & 0x007fffffu);
    f_sig >>= (113 - f_exp);
    if (((f_sig & 0x00003fffu) != 0x00001000u) || (f & 0x000007ffu)) {
      f_sig += 0x00001000u;
    }
    const uint16_t h_sig = static_cast<uint16_t>(f_sig >> 13);
    return static_cast<uint16_t>(h_sgn + h_sig);
  }
  const uint16_t h_exp = static_cast<uint16_t>((f_exp - 0x38000000u) >> 13);
  f_sig = f & 0x007fffffu;
  if ((f_sig & 0x00003fffu) != 0x00001000u) f_sig += 0x00001000u;
  const uint16_t h_sig = static_cast<uint16_t>(f_sig >> 13);
  return static_cast<uint16_t>(h_sgn + h_exp + h_sig);
}

// numpy's npy_halfbits_to_floatbits
uint32_t HalfBitsToFloatBits(uint16_t h) {
  const uint16_t h_exp = h & 0x7c00u;
  const uint32_t f_sgn = static_cast<uint32_t>(h & 0x8000u) << 16;
  switch (h_exp) {
    case 0x0000u: {  // zero or subnormal
      uint16_t h_sig = h & 0x03ffu;
      if (h_sig == 0) return f_sgn;
      h_sig <<= 1;
      int e = 0;
      while ((h_sig & 0x0400u) == 0) {
        h_sig <<= 1;
        ++e;
      }
      const uint32_t f_exp = static_cast<uint32_t>(127 - 15 - e) << 23;
      const uint32_t f_sig = static_cast<uint32_t>(h_sig & 0x03ffu) << 13;
      return f_sgn + f_exp + f_sig;
    }
    case 0x7c00u:  // inf or NaN
      return f_sgn + 0x7f800000u + (static_cast<uint32_t>(h & 0x03ffu) << 13);
    default:
      return f_sgn + ((static_cast<uint32_t>(h & 0x7fffu) + 0x1c000u) << 13);
  }
}

float HalfBitsToFloat(uint16_t h) { return FromBits(HalfBitsToFloatBits(h)); }

}  // namespace

std::vector<float> Fp16Round(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = HalfBitsToFloat(FloatBitsToHalfBits(Bits(x[i])));
  }
  return out;
}

std::vector<float> Bf16Round(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    if (std::isnan(x[i])) {
      out[i] = x[i];
      continue;
    }
    const uint64_t bits = Bits(x[i]);
    out[i] = FromBits(static_cast<uint32_t>(
        (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000u));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Registration

namespace {

// Builds the [d, d] rotation for the passes: the "r1_initializer" (removed
// from the model) or Quark's Hadamard matrix of r_matrix_dim.
std::vector<double> SignsOption(const PassArgs& a, bool* has) {
  *has = a.Has("signs");
  return *has ? a.GetFloatList("signs") : std::vector<double>();
}

// allclose(r.T @ r, I, rtol=1e-05, atol=1e-6)
bool IsOrthogonal(const std::vector<double>& r, int64_t d) {
  std::vector<double> g(static_cast<size_t>(d * d), 0.0);
  for (int64_t k = 0; k < d; ++k) {
    const double* row = &r[static_cast<size_t>(k * d)];
    for (int64_t i = 0; i < d; ++i) {
      const double a = row[i];
      double* grow = &g[static_cast<size_t>(i * d)];
      for (int64_t j = 0; j < d; ++j) grow[j] += a * row[j];
    }
  }
  for (int64_t i = 0; i < d; ++i) {
    for (int64_t j = 0; j < d; ++j) {
      const double want = i == j ? 1.0 : 0.0;
      const double v = g[static_cast<size_t>(i * d + j)];
      if (!(std::fabs(v - want) <= 1e-6 + 1e-5 * want)) return false;
    }
  }
  return true;
}

onnx::ModelProto MatrixModel(const std::vector<double>* h, int64_t n) {
  onnx::ModelProto m;
  m.set_ir_version(8);
  auto* op = m.add_opset_import();
  op->set_domain("");
  op->set_version(17);
  auto* g = m.mutable_graph();
  g->set_name("hadamard");
  if (h != nullptr) {
    auto* t = g->add_initializer();
    t->set_name("H");
    t->add_dims(n);
    t->add_dims(n);
    t->set_data_type(onnx::TensorProto::DOUBLE);
    t->set_raw_data(EncodeLE(*h));
  }
  return m;
}

std::vector<float> ReadFloat32(const onnx::TensorProto& t) {
  std::vector<float> out;
  if (t.has_raw_data()) {
    out = DecodeLE<float>(t.raw_data());
  } else {
    out.assign(t.float_data().begin(), t.float_data().end());
  }
  if (static_cast<int64_t>(out.size()) != Numel(Dims(t))) {
    throw std::invalid_argument("initializer " + PyRepr(t.name()) + " holds " +
                                std::to_string(out.size()) +
                                " values for shape " + PyShape(Dims(t)));
  }
  return out;
}

// Applies `fn(data, shape)` to the float32 initializers named in "tensors"
// (all non-scalar float32 initializers when empty).
template <typename Fn>
PassResult FakeQuantizeInitializers(const PassArgs& a, bool scalars_ok,
                                    Fn&& fn) {
  onnx::ModelProto m = a.model(0);
  const auto wanted = a.GetStringList("tensors");
  std::set<std::string> want(wanted.begin(), wanted.end());
  std::set<std::string> found;
  std::vector<json::Value> done;
  for (auto& t : *m.mutable_graph()->mutable_initializer()) {
    const bool named = want.count(t.name()) > 0;
    if (!want.empty() && !named) continue;
    if (t.data_type() != onnx::TensorProto::FLOAT) {
      if (named) {
        throw std::invalid_argument("initializer " + PyRepr(t.name()) +
                                    " is not float32");
      }
      continue;
    }
    if (!named && !scalars_ok && t.dims_size() == 0) continue;
    if (t.data_location() == onnx::TensorProto::EXTERNAL) {
      throw std::invalid_argument("initializer " + PyRepr(t.name()) +
                                  " has external data, which is not loaded");
    }
    const auto shape = Dims(t);
    const std::vector<float> out = fn(ReadFloat32(t), shape);
    t.clear_float_data();
    t.set_raw_data(EncodeLE(out));
    found.insert(t.name());
    done.push_back(json::Value::String(t.name()));
  }
  for (const auto& w : wanted) {
    if (!found.count(w)) {
      throw std::invalid_argument("no initializer named " + PyRepr(w));
    }
  }
  PassResult r;
  r.model = std::move(m);
  r.info.MutableObject()["tensors"] = json::Value::Array(std::move(done));
  return r;
}

PassOptionSpec TensorsOpt() {
  return Opt("tensors", PassOptionType::kStringList, "[]",
             "names of the float32 initializers to fake-quantize (empty: every "
             "float32 initializer of rank >= 1)");
}

PassOptionSpec RoundingOpt() {
  return OptString("rounding", "py3",
                   "\"std\" (half away from zero), \"dpu\" (half up) or "
                   "\"py3\" (half to even, Quark's default)");
}

const char* kSqrtDoc =
    "float64 sqrt(n) to normalize by (default: correctly rounded; Quark "
    "uses torch's, which can differ by 1 ulp)";
const char* kSqrt32Doc =
    "float32 sqrt(n) the random Hadamard divides by (default: correctly "
    "rounded)";

}  // namespace

void RegisterQuarkRotationPasses() {
  {
    PassInfo p;
    p.name = "hadamard_rotation";
    p.category = "transform";
    p.model_inputs = {};
    p.description =
        "Quark's QuaRot R1 Hadamard matrix of size n, as the float64 [n, n] "
        "initializer \"H\" of an otherwise empty model: the Sylvester matrix "
        "for a power of two, else kron(H_K, H_{n/K}) with the largest of "
        "Quark's tabulated orders K (12, 20, 28, 36, 40, 52, 60, 108, 140, "
        "156, 172) dividing n with a power-of-two quotient; any other n "
        "fails with Quark's \"Could not find an Hadamard matrix\" error. "
        "part selects the normalized rotation (default; with signs: Quark's "
        "random Hadamard diag(signs) @ H / float32 sqrt(n)), the +-1 matrix, "
        "the +-1 factor H_K (the Sylvester matrix for a power of two), or "
        "none (only validate n). info: {k}. Port of onnxsim/quark_hadamard.py "
        "hadamard_rotation / hadamard_matrix / hadamard_factor.";
    p.options = {
        Opt("n", PassOptionType::kInt, "", "matrix size"),
        OptString("part", "rotation",
                  "\"rotation\", \"matrix\", \"factor\" or \"none\""),
        Opt("signs", PassOptionType::kFloatList, "null",
            "n values of +-1 multiplying the rows (random Hadamard)"),
        Opt("sqrt_n", PassOptionType::kFloat, "null", kSqrtDoc),
        Opt("sqrt_n_f32", PassOptionType::kFloat, "null", kSqrt32Doc),
    };
    p.run = [](const PassArgs& a) {
      const int64_t n = a.GetInt("n");
      const std::string part = a.GetString("part");
      int64_t k = 0;
      PassResult r;
      if (part == "none") {
        k = HadamardFactorOrder(n);
        r.model = MatrixModel(nullptr, 0);
      } else if (part == "factor") {
        const auto h = HadamardFactor(n, &k);
        r.model = MatrixModel(&h, k == 1 ? n : k);
      } else if (part == "matrix") {
        k = HadamardFactorOrder(n);
        const auto h = HadamardMatrix(n);
        r.model = MatrixModel(&h, n);
      } else if (part == "rotation") {
        k = HadamardFactorOrder(n);
        bool has_signs = false;
        const auto signs = SignsOption(a, &has_signs);
        const auto h = HadamardRotation(n, has_signs ? &signs : nullptr,
                                        a.GetOptionalFloat("sqrt_n"),
                                        a.GetOptionalFloat("sqrt_n_f32"));
        r.model = MatrixModel(&h, n);
      } else {
        throw std::invalid_argument("unknown part " + PyRepr(part) +
                                    " (rotation, matrix, factor or none)");
      }
      r.info.MutableObject()["k"] = json::Value::Int(k);
      return r;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_rotate_model";
    p.category = "quantization";
    p.description =
        "QuaRot-style R1 residual-stream rotation folded offline into the "
        "weights, shaped after Quark's QuaRotConfig / rotation_transforms "
        "(the float model computes the same function in a rotated basis "
        "with fewer outlier channels). rotation_config is the JSON of "
        "Quark's config, {\"R1_pairs\": [{\"prev_nodes\", \"next_nodes\", "
        "\"norm_node\"}, ...]}: a norm's constant scale (and bias) is folded "
        "into its next_nodes, prev_nodes' output channels are rotated (W R), "
        "next_nodes' input channels inversely (R^T W). The rotation is the "
        "float32/float64 [d, d] initializer named r1_initializer (removed "
        "from the result; checked to be orthogonal), else Quark's Hadamard "
        "matrix of r_matrix_dim (see hadamard_rotation; signs make it a "
        "random Hadamard). Port of onnxsim/quark_quarot.py rotate_model.";
    p.options = {
        OptString("rotation_config", "{}",
                  "the rotation config as JSON text ({\"R1_pairs\": [...]})"),
        Opt("r_matrix_dim", PassOptionType::kInt, "null",
            "size of the Hadamard rotation (or the expected size of "
            "r1_initializer)"),
        OptString("r1_initializer", "",
                  "name of an initializer holding a custom [d, d] rotation"),
        Opt("signs", PassOptionType::kFloatList, "null",
            "r_matrix_dim values of +-1: use Quark's random Hadamard "
            "diag(signs) @ H"),
        Opt("sqrt_n", PassOptionType::kFloat, "null", kSqrtDoc),
        Opt("sqrt_n_f32", PassOptionType::kFloat, "null", kSqrt32Doc),
    };
    p.run = [](const PassArgs& a) {
      const std::string r1_name = a.GetString("r1_initializer");
      const std::optional<int64_t> dim = a.GetOptionalInt("r_matrix_dim");
      std::vector<double> r;
      int64_t d = 0;
      onnx::ModelProto input;
      const onnx::ModelProto* model = &a.model(0);
      if (!r1_name.empty()) {
        input = a.model(0);
        auto* inits = input.mutable_graph()->mutable_initializer();
        int found = -1;
        for (int i = 0; i < inits->size(); ++i) {
          if (inits->Get(i).name() == r1_name) found = i;
        }
        if (found < 0) {
          throw std::invalid_argument("no initializer named " +
                                      PyRepr(r1_name) + " (r1_initializer)");
        }
        const auto dims = Dims(inits->Get(found));
        r = ReadAsDouble(inits->Get(found));
        inits->DeleteSubrange(found, 1);
        model = &input;
        if (dims.size() != 2 || dims[0] != dims[1]) {
          throw std::invalid_argument(
              "rotation must be a square matrix, got shape " + PyShape(dims));
        }
        d = dims[0];
        if (!IsOrthogonal(r, d)) {
          throw std::invalid_argument("rotation matrix is not orthogonal");
        }
        if (dim && *dim != d) {
          throw std::invalid_argument("r1 is " + std::to_string(d) + "x" +
                                      std::to_string(d) +
                                      ", r_matrix_dim=" + std::to_string(*dim));
        }
      } else {
        if (!dim) throw std::invalid_argument("pass either r1 or r_matrix_dim");
        d = *dim;
        if (d < 1) throw std::invalid_argument("dim must be >= 1");
        bool has_signs = false;
        const auto signs = SignsOption(a, &has_signs);
        r = HadamardRotation(d, has_signs ? &signs : nullptr,
                             a.GetOptionalFloat("sqrt_n"),
                             a.GetOptionalFloat("sqrt_n_f32"));
      }
      PassResult res;
      res.model =
          QuarkRotateModel(*model, a.GetString("rotation_config"), r, d);
      return res;
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_bfp16";
    p.category = "quantization";
    p.description =
        "Block floating point (Quark's BFP16) fake quantization of float32 "
        "initializers: per block along axis one shared 8-bit exponent (the "
        "block's largest finite one) and a (bit_width - 9)-bit signed "
        "mantissa per element; Inf/NaN pass through. info: {tensors}. Port "
        "of onnxsim/quark_block_formats.py bfp16.";
    p.options = {TensorsOpt(), OptInt("bit_width", 16), OptInt("block_size", 8),
                 OptInt("axis", 1), RoundingOpt()};
    p.run = [](const PassArgs& a) {
      return FakeQuantizeInitializers(
          a, false,
          [&](const std::vector<float>& x, const std::vector<int64_t>& s) {
            return Bfp16(x, s, a.GetInt("bit_width"), a.GetInt("block_size"),
                         a.GetInt("axis"), a.GetString("rounding"));
          });
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_bfp_prime";
    p.category = "quantization";
    p.description =
        "Shared-microexponent block format fake quantization of float32 "
        "initializers (Quark's MX4 / MX6 / MX9 for bit_width 11 / 13 / 16): "
        "blocks share an exponent, sub-blocks a shift of up to "
        "2**sub_block_shift_bits - 1; an Inf/NaN makes its block NaN. info: "
        "{tensors}. Port of onnxsim/quark_block_formats.py bfp_prime.";
    p.options = {TensorsOpt(),
                 OptInt("bit_width", 13),
                 OptInt("block_size", 16),
                 OptInt("sub_block_size", 2),
                 OptInt("sub_block_shift_bits", 1),
                 OptInt("axis", 1),
                 RoundingOpt()};
    p.run = [](const PassArgs& a) {
      return FakeQuantizeInitializers(
          a, false,
          [&](const std::vector<float>& x, const std::vector<int64_t>& s) {
            return BfpPrime(x, s, a.GetInt("bit_width"), a.GetInt("block_size"),
                            a.GetInt("sub_block_size"),
                            a.GetInt("sub_block_shift_bits"), a.GetInt("axis"),
                            a.GetString("rounding"));
          });
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_mx";
    p.category = "quantization";
    p.description =
        "OCP microscaling fake quantization of float32 initializers: blocks "
        "share a power-of-two scale 2**(max_exp - emax); elements are int8, "
        "fp8 (e5m2 / e4m3), fp6 (e3m2 / e2m3) or fp4 (e2m1), the float "
        "elements rounded half to even. Inf/NaN pass through. info: "
        "{tensors}. Port of onnxsim/quark_block_formats.py mx.";
    p.options = {TensorsOpt(),
                 OptString("element_dtype", "int8",
                           "fp8_e5m2, fp8_e4m3, fp6_e3m2, fp6_e2m3, fp4_e2m1 "
                           "or int8"),
                 OptInt("block_size", 32), OptInt("axis", 1), RoundingOpt()};
    p.run = [](const PassArgs& a) {
      return FakeQuantizeInitializers(
          a, false,
          [&](const std::vector<float>& x, const std::vector<int64_t>& s) {
            return Mx(x, s, a.GetString("element_dtype"),
                      a.GetInt("block_size"), a.GetInt("axis"),
                      a.GetString("rounding"));
          });
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_fp16_round";
    p.category = "quantization";
    p.description =
        "Rounds float32 initializers to the nearest float16 (ties to even, "
        "overflow -> inf) and back -- Quark's FP16 fake quantization. info: "
        "{tensors}. Port of onnxsim/quark_block_formats.py fp16_round.";
    p.options = {TensorsOpt()};
    p.run = [](const PassArgs& a) {
      return FakeQuantizeInitializers(
          a, true,
          [](const std::vector<float>& x, const std::vector<int64_t>&) {
            return Fp16Round(x);
          });
    };
    RegisterPass(std::move(p));
  }
  {
    PassInfo p;
    p.name = "quark_bf16_round";
    p.category = "quantization";
    p.description =
        "Rounds float32 initializers to the nearest bfloat16 (ties to even, "
        "overflow -> inf, NaN kept) and back -- Quark's BF16 fake "
        "quantization. info: {tensors}. Port of "
        "onnxsim/quark_block_formats.py bf16_round.";
    p.options = {TensorsOpt()};
    p.run = [](const PassArgs& a) {
      return FakeQuantizeInitializers(
          a, true,
          [](const std::vector<float>& x, const std::vector<int64_t>&) {
            return Bf16Round(x);
          });
    };
    RegisterPass(std::move(p));
  }
}

}  // namespace onnxsim
