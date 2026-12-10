#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The wire protocol (framing in this header, ops and manifest in README.md "Worker contract"). A worker reports it as its
// capabilities manifest's "protocol" (and "protocol_version"); onnxsim's executor, the gateways and discovery refuse any other.
// Workers outside this repository (the Hexagon cDSP and AXCL workers live in nfcxx, tools/onnx-remote-workers) vendor this
// header and remote_transport.cpp and are checked by python/worker_conformance.py.
#define ONNX_REMOTE_PROTOCOL "onnx-remote-v5"
#define ONNX_REMOTE_PROTOCOL_VERSION 5
#define ONNX_REMOTE_PROTOCOL_VERSION_STR "5"

namespace onnx_remote {

constexpr const char* kProtocol = ONNX_REMOTE_PROTOCOL;
constexpr uint32_t kProtocolVersion = ONNX_REMOTE_PROTOCOL_VERSION;

struct Tensor {
  std::vector<int64_t> shape;
  // Float32 data remains the second aggregate member for source compatibility
  // with the original transport API.
  std::vector<float> data;
  // ONNX TensorProto.DataType value. Float32 is the default. Non-float
  // tensors store their little-endian payload in raw_data.
  uint8_t dtype = 1;
  std::vector<uint8_t> raw_data;
};

// Bytes per element of an ONNX TensorProto.DataType the transport carries; 0 for an unsupported one.
size_t dtype_bytes(uint8_t dtype);

enum class ProfilingLevel : uint8_t {
  Off = 0,
  Summary = 1,
  Detailed = 2,
};

struct ProfileEvent {
  std::string name;
  std::string category;
  // Timestamps are microseconds relative to the beginning of the request on
  // the worker. The client anchors them to its local trace clock.
  uint64_t start_us = 0;
  uint64_t duration_us = 0;
  // Short human-readable metadata. It is deliberately not a JSON blob so the
  // constrained worker never needs a JSON library.
  std::string detail;
};

struct Request {
  // Caller-owned correlation token. Zero is valid for simple one-shot users;
  // native clients should assign a non-zero value when multiplexing.
  uint64_t request_id = 0;
  std::string op;
  // Optional serialized ONNX ModelProto. A model handle can be used instead
  // by leaving this empty and putting the handle in `op`.
  std::vector<uint8_t> model;
  // External compiler/runner contract. `artifact_id` may refer to an artifact
  // already cached by the worker; `artifact` is optional inline bytes for a
  // stateless runner or first-use upload.
  std::string artifact_id;
  std::vector<uint8_t> artifact;
  std::vector<Tensor> inputs;
  ProfilingLevel profiling = ProfilingLevel::Off;
};

// Canonical operation name for a serialized ONNX subgraph. The graph bytes
// use Request::model and remain opaque to the v5 transport, allowing a
// compiler/runner to choose ONNX ModelProto or a backend-specific envelope
// without changing the tensor wire format.
constexpr const char* kSubgraphOperation = "subgraph";

inline Request MakeSubgraphRequest(
    uint64_t request_id, const std::vector<uint8_t>& serialized_graph,
    const std::vector<Tensor>& inputs,
    ProfilingLevel profiling = ProfilingLevel::Off) {
  Request request;
  request.request_id = request_id;
  request.op = kSubgraphOperation;
  request.model = serialized_graph;
  request.inputs = inputs;
  request.profiling = profiling;
  return request;
}

struct Response {
  // Echoes Request::request_id, including on error responses.
  uint64_t request_id = 0;
  bool ok = false;
  std::string error;
  std::vector<Tensor> outputs;
  std::vector<ProfileEvent> profile;
  // A successful compile response returns these fields. The manifest is an
  // opaque UTF-8 document (normally JSON/YAML) owned by the compiler.
  std::string artifact_id;
  std::vector<uint8_t> artifact;
  std::string manifest;
};

// The implementation uses one request per connected socket. These limits are
// deliberately conservative for an embedded endpoint and prevent a malformed
// peer from turning a length field into an unbounded allocation.
constexpr uint32_t kMaxOpBytes = 128;
constexpr uint32_t kMaxProfileNameBytes = 128;
constexpr uint32_t kMaxProfileDetailBytes = 512;
constexpr uint32_t kMaxProfileEvents = 256;
constexpr uint32_t kMaxArtifactIdBytes = 256;
constexpr uint32_t kMaxManifestBytes = 64 * 1024;
constexpr uint32_t kMaxTensors = 256;  // a whole decoder in one program: PLaMo 3 is 24 layers x 2 caches + inputs
constexpr uint32_t kMaxRank = 8;
constexpr uint64_t kMaxTensorBytes = 256ull * 1024ull * 1024ull;
// 2 GB: a whole decoder's artifact (PLaMo 3's 24 layers + head, int4, ~1.4 GB) loads as one program
constexpr uint64_t kMaxMessageBytes = 2048ull * 1024ull * 1024ull;
constexpr uint64_t kMaxArtifactBytes = kMaxMessageBytes;

int listen_tcp(uint16_t port, int backlog = 16);
int accept_tcp(int listener);
int connect_tcp(const std::string& host, uint16_t port);
// A non-positive timeout preserves the blocking connect behavior. The timeout
// is only for establishing the socket; callers may additionally configure
// their own I/O deadline around send/receive.
int connect_tcp_timeout(const std::string& host, uint16_t port,
                        int timeout_ms);
// Set send/receive deadlines on an established socket. A non-positive value
// leaves the platform defaults unchanged.
bool set_socket_io_timeout(int fd, int timeout_ms);
// True when fd has bytes to read (or the peer closed it) within timeout_ms: a worker keeping a connection open for the
// client's next request waits this long before it goes back to accept().
bool wait_readable(int fd, int timeout_ms);
void close_socket(int fd);

bool receive_request(int fd, Request& request, std::string& error);
bool send_request(int fd, const Request& request, std::string& error);
bool receive_response(int fd, Response& response, std::string& error);
bool send_response(int fd, const Response& response, std::string& error);

// Payload-only helpers for message-oriented adapters such as DORA. The
// returned bytes omit the TCP transport header; a DORA UInt8 message can carry
// them directly as one `run` input or `result` output.
bool encode_request_payload(const Request& request, std::vector<uint8_t>& payload,
                            std::string& error);
bool decode_request_payload(const uint8_t* data, size_t size, Request& request,
                            std::string& error);
bool encode_response_payload(const Response& response,
                             std::vector<uint8_t>& payload, std::string& error);
bool decode_response_payload(const uint8_t* data, size_t size,
                             Response& response, std::string& error);

}  // namespace onnx_remote
