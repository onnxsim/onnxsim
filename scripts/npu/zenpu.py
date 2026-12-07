"""Run and compile Intel NPU graphs through the Level Zero driver directly, without OpenVINO.

The NPU's Level Zero driver (`libze_intel_npu.so`, reached through `libze_loader.so`) has a graph extension,
`ZE_extension_graph` (`ze_graph_ext.h` in OpenVINO's NPU plugin sources). It takes either a compiled blob
(`ZE_GRAPH_FORMAT_NATIVE`, what OpenVINO's `export_model` writes) or an OpenVINO IR that the driver's own compiler
(`intel-driver-compiler-npu`, `libopenvino_intel_npu_compiler.so`, shipped with the driver) compiles
(`ZE_GRAPH_FORMAT_NGRAPH_LITE`). This module wraps both with ctypes; `ov_ir.py` writes the IR from ONNX.

    npu = Device()
    g = npu.graph(open("model.blob", "rb").read())            # or npu.compile(xml, weights)
    out = g({"x": x})                                         # numpy in, numpy out
"""

import contextlib
import ctypes as C
import fcntl
import os

import numpy as np

STYPE_CONTEXT_DESC, STYPE_QUEUE_DESC, STYPE_LIST_DESC, STYPE_HOST_MEM = 0xD, 0xE, 0xF, 0x16
STYPE_QUEUE_GROUP_PROPS = 0x6
G_DESC, G_PROPS, G_ARG_PROPS3, G_DEVICE_PROPS = 0x2, 0x3, 0xD, 0x1
FORMAT_NATIVE, FORMAT_NGRAPH_LITE = 1, 2
QUEUE_GROUP_COMPUTE = 1
QUEUE_MODE_SYNCHRONOUS = 1

PRECISION = {0x01: np.float32, 0x02: np.float16, 0x09: "bf16", 0x10: np.uint64, 0x0A: np.uint32, 0x03: np.uint16,
             0x04: np.uint8, 0x11: np.int64, 0x05: np.int32, 0x06: np.int16, 0x07: np.int8, 0x0E: np.bool_,
             0x0F: np.float64}
INPUT, OUTPUT = 0, 1

H = C.c_void_p


class ContextDesc(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("flags", C.c_uint32)]


class QueueDesc(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("ordinal", C.c_uint32), ("index", C.c_uint32),
                ("flags", C.c_uint32), ("mode", C.c_uint32), ("priority", C.c_uint32)]


class ListDesc(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("ordinal", C.c_uint32), ("flags", C.c_uint32)]


class QueueNpuDesc(C.Structure):  # ze_command_queue_desc_npu_ext_t, chained to the queue descriptor
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("turbo", C.c_bool)]


class HostMemDesc(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("flags", C.c_uint32)]


class QueueGroupProps(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("flags", C.c_uint32), ("maxMemoryFillPatternSize", C.c_size_t),
                ("numQueues", C.c_uint32)]


class ExtensionProps(C.Structure):
    _fields_ = [("name", C.c_char * 256), ("version", C.c_uint32)]


class CompilerVersion(C.Structure):
    _fields_ = [("major", C.c_uint16), ("minor", C.c_uint16)]


class DeviceGraphProps(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("graphExtensionVersion", C.c_uint32),
                ("compilerVersion", CompilerVersion), ("graphFormatsSupported", C.c_uint32),
                ("maxOVOpsetVersionSupported", C.c_uint32)]


class GraphDesc(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("format", C.c_uint32), ("inputSize", C.c_size_t),
                ("pInput", H), ("pBuildFlags", C.c_char_p)]


class GraphProps(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("numGraphArgs", C.c_uint32)]


class ArgProps(C.Structure):  # ze_graph_argument_properties_3_t
    _fields_ = [("stype", C.c_uint32), ("pNext", H), ("name", C.c_char * 256), ("type", C.c_uint32),
                ("dims", C.c_uint32 * 5), ("networkPrecision", C.c_uint32), ("networkLayout", C.c_uint32),
                ("devicePrecision", C.c_uint32), ("deviceLayout", C.c_uint32), ("quantReverseScale", C.c_float),
                ("quantZeroPoint", C.c_uint8), ("dims_count", C.c_uint32), ("debug_friendly_name", C.c_char * 256),
                ("associated_tensor_names", (C.c_char * 256) * 32), ("associated_tensor_names_count", C.c_uint32)]


R = C.c_uint32  # ze_result_t
DDI = ["Create", "Destroy", "GetProperties", "GetArgumentProperties", "SetArgumentValue", "AppendGraphInitialize",
       "AppendGraphExecute", "GetNativeBinary", "DeviceGetGraphProperties", "GetArgumentMetadata",
       "GetArgumentProperties2", "GetArgumentProperties3", "QueryNetworkCreate", "QueryNetworkDestroy",
       "QueryNetworkGetSupportedLayers", "BuildLogGetString"]
DDI_TYPES = {
    "Create": [H, H, C.POINTER(GraphDesc), C.POINTER(H)],
    "Destroy": [H],
    "GetProperties": [H, C.POINTER(GraphProps)],
    "GetArgumentProperties3": [H, C.c_uint32, C.POINTER(ArgProps)],
    "SetArgumentValue": [H, C.c_uint32, H],
    "AppendGraphInitialize": [H, H, H, C.c_uint32, H],
    "AppendGraphExecute": [H, H, H, H, C.c_uint32, H],
    "GetNativeBinary": [H, C.POINTER(C.c_size_t), H],
    "DeviceGetGraphProperties": [H, C.POINTER(DeviceGraphProps)],
    "BuildLogGetString": [H, C.POINTER(C.c_uint32), C.c_char_p],
}


class ZeError(RuntimeError):
    pass


def check(result, what, log=None):
    if result:
        raise ZeError("%s failed: 0x%x%s" % (what, result, ("\n" + log) if log else ""))


class Device:
    """The first NPU the Level Zero loader finds: a context, one synchronous compute queue and the graph extension."""

    def __init__(self, loader=None, turbo=False):
        ze = self.ze = C.CDLL(loader or os.environ.get("ZE_LOADER", "libze_loader.so.1"))
        for name in ["zeInit", "zeDriverGet", "zeDeviceGet", "zeContextCreate", "zeCommandQueueCreate",
                     "zeCommandListCreate", "zeCommandListClose", "zeCommandListReset",
                     "zeCommandQueueExecuteCommandLists", "zeCommandQueueSynchronize", "zeMemAllocHost", "zeMemFree",
                     "zeDriverGetExtensionProperties", "zeDriverGetExtensionFunctionAddress",
                     "zeDeviceGetCommandQueueGroupProperties", "zeCommandListDestroy", "zeDeviceGetProperties",
                     "zeCommandListAppendBarrier", "zeCommandListAppendMemoryCopy"]:
            getattr(ze, name).restype = R
        ze.zeCommandListAppendMemoryCopy.argtypes = [H, H, H, C.c_size_t, H, C.c_uint32, H]
        check(ze.zeInit(0), "zeInit")
        self.driver, self.device, self.graph_ext = self._find_npu()
        self.ctx = H()
        desc = ContextDesc(STYPE_CONTEXT_DESC, None, 0)
        check(ze.zeContextCreate(self.driver, C.byref(desc), C.byref(self.ctx)), "zeContextCreate")
        self.ordinal = self._compute_ordinal()
        self.queue = H()
        self._turbo = QueueNpuDesc(1, None, turbo)  # what OpenVINO's NPU_TURBO sets
        qd = QueueDesc(STYPE_QUEUE_DESC, C.cast(C.pointer(self._turbo), H) if turbo else None, self.ordinal, 0, 0,
                       QUEUE_MODE_SYNCHRONOUS, 0)
        check(ze.zeCommandQueueCreate(self.ctx, self.device, C.byref(qd), C.byref(self.queue)), "zeCommandQueueCreate")
        props = DeviceGraphProps(G_DEVICE_PROPS, None)
        check(self.g.DeviceGetGraphProperties(self.device, C.byref(props)), "zeDeviceGetGraphProperties")
        self.compiler_version = (props.compilerVersion.major, props.compilerVersion.minor)
        self.max_opset = props.maxOVOpsetVersionSupported

    def _find_npu(self):
        ze = self.ze
        n = C.c_uint32()
        check(ze.zeDriverGet(C.byref(n), None), "zeDriverGet")
        drivers = (H * n.value)()
        ze.zeDriverGet(C.byref(n), drivers)
        for drv in drivers:
            m = C.c_uint32()
            ze.zeDriverGetExtensionProperties(H(drv), C.byref(m), None)
            exts = (ExtensionProps * m.value)()
            ze.zeDriverGetExtensionProperties(H(drv), C.byref(m), exts)
            names = sorted((e.name.decode(), e.version) for e in exts if e.name.decode().startswith("ZE_extension_graph"))
            graph = [nm for nm, _ in names if nm == "ZE_extension_graph"]
            if not graph:
                continue
            version = dict(names)["ZE_extension_graph"]
            table = H()
            # The table is looked up by name and minor version, e.g. "ZE_extension_graph_1_19".
            key = "ZE_extension_graph_%d_%d" % (version >> 16, version & 0xFFFF)
            check(ze.zeDriverGetExtensionFunctionAddress(H(drv), key.encode(), C.byref(table)), key)
            nd = C.c_uint32()
            ze.zeDeviceGet(H(drv), C.byref(nd), None)
            devices = (H * nd.value)()
            ze.zeDeviceGet(H(drv), C.byref(nd), devices)
            self._bind(table.value)
            return H(drv), H(devices[0]), key
        raise ZeError("no Level Zero driver with ZE_extension_graph (is intel-level-zero-npu installed?)")

    def _bind(self, table):
        class Table:
            pass

        self.g = Table()
        slots = C.cast(table, C.POINTER(H))
        for i, name in enumerate(DDI):
            if name in DDI_TYPES:
                fn = C.CFUNCTYPE(R, *DDI_TYPES[name])(slots[i])
                setattr(self.g, name, fn)

    def _compute_ordinal(self):
        n = C.c_uint32()
        self.ze.zeDeviceGetCommandQueueGroupProperties(self.device, C.byref(n), None)
        groups = (QueueGroupProps * n.value)(*[QueueGroupProps(STYPE_QUEUE_GROUP_PROPS) for _ in range(n.value)])
        self.ze.zeDeviceGetCommandQueueGroupProperties(self.device, C.byref(n), groups)
        for i, gp in enumerate(groups):
            if gp.flags & QUEUE_GROUP_COMPUTE:
                return i
        return 0

    def alloc(self, nbytes):
        ptr = H()
        desc = HostMemDesc(STYPE_HOST_MEM, None, 0)
        check(self.ze.zeMemAllocHost(self.ctx, C.byref(desc), max(nbytes, 1), 4096, C.byref(ptr)), "zeMemAllocHost")
        return ptr.value

    def graph(self, blob, flags=""):
        """A compiled blob (OpenVINO's export_model, or Graph.native())."""
        return Graph(self, FORMAT_NATIVE, blob, flags)

    def compile(self, xml, weights, flags=""):
        """Compile an OpenVINO IR (xml text, weights bytes) with the driver's compiler."""
        xml = xml.encode() if isinstance(xml, str) else xml
        v = CompilerVersion(*self.compiler_version)
        buf = bytes(v) + np.uint32(2).tobytes() + np.uint64(len(xml)).tobytes() + xml + \
            np.uint64(len(weights)).tobytes() + bytes(weights)
        return Graph(self, FORMAT_NGRAPH_LITE, buf, flags)


class Graph:
    """One graph: host-memory buffers for every argument, bound once, and a command list that runs it."""

    def __init__(self, dev, fmt, data, flags):
        self.dev, g = dev, dev.g
        src = C.create_string_buffer(bytes(data), len(data))
        desc = GraphDesc(G_DESC, None, fmt, len(data), C.cast(src, H), flags.encode())
        self.handle = H()
        r = g.Create(dev.ctx, dev.device, C.byref(desc), C.byref(self.handle))
        if r:
            check(r, "zeGraphCreate", self._log())
        props = GraphProps(G_PROPS, None)
        check(g.GetProperties(self.handle, C.byref(props)), "zeGraphGetProperties")
        self.inputs, self.outputs, self.args, self.ptrs = {}, {}, [], []
        for i in range(props.numGraphArgs):
            a = ArgProps(G_ARG_PROPS3, None)
            check(g.GetArgumentProperties3(self.handle, i, C.byref(a)), "zeGraphGetArgumentProperties3")
            dtype = PRECISION.get(a.devicePrecision)
            if dtype is None or isinstance(dtype, str):
                raise ZeError("argument %s: precision 0x%x not handled" % (a.name.decode(), a.devicePrecision))
            shape = tuple(a.dims[k] for k in range(a.dims_count))
            if os.environ.get("ZENPU_DEBUG"):
                print(a.name, list(a.dims), a.dims_count, a.debug_friendly_name,
                      [a.associated_tensor_names[k].value for k in range(a.associated_tensor_names_count)])
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            ptr = dev.alloc(nbytes)
            self.ptrs.append(ptr)
            check(g.SetArgumentValue(self.handle, i, H(ptr)), "zeGraphSetArgumentValue")
            arr = np.ctypeslib.as_array((C.c_uint8 * nbytes).from_address(ptr)).view(dtype).reshape(shape)
            name = a.name.decode()
            self.args.append((name, a.type, arr))
            (self.inputs if a.type == INPUT else self.outputs)[name] = arr
        self.list = H()
        ld = ListDesc(STYPE_LIST_DESC, None, dev.ordinal, 0)
        check(dev.ze.zeCommandListCreate(dev.ctx, dev.device, C.byref(ld), C.byref(self.list)), "zeCommandListCreate")
        check(g.AppendGraphInitialize(self.list, self.handle, None, 0, None), "zeAppendGraphInitialize")
        check(dev.ze.zeCommandListClose(self.list), "zeCommandListClose")
        self._submit()
        check(dev.ze.zeCommandListReset(self.list), "zeCommandListReset")
        check(g.AppendGraphExecute(self.list, self.handle, None, None, 0, None), "zeAppendGraphExecute")
        check(dev.ze.zeCommandListClose(self.list), "zeCommandListClose")
        self.names = [n for n, _, _ in self.args]

    def _log(self):
        n = C.c_uint32()
        if self.dev.g.BuildLogGetString(self.handle, C.byref(n), None) or not n.value:
            return None
        s = C.create_string_buffer(n.value)
        self.dev.g.BuildLogGetString(self.handle, C.byref(n), s)
        return s.value.decode(errors="replace")

    def _submit(self, timeout=None):
        lists = (H * 1)(self.list)
        check(self.dev.ze.zeCommandQueueExecuteCommandLists(self.dev.queue, 1, lists, None), "ExecuteCommandLists")
        ns = 2**64 - 1 if timeout is None else int(timeout * 1e9)
        check(self.dev.ze.zeCommandQueueSynchronize(self.dev.queue, C.c_uint64(ns)), "zeCommandQueueSynchronize")

    def view(self, name, shape):
        """The argument's buffer as an array of `shape` (the driver's dims lose the rank)."""
        arr = self.inputs.get(name, self.outputs.get(name))
        return arr.reshape(shape)

    def run(self, timeout=None):
        """One inference on the bound buffers; `timeout` in seconds raises ZeError instead of waiting forever."""
        self._submit(timeout)

    def __call__(self, feeds):
        for name, value in feeds.items():
            dst = self.inputs[name]
            np.copyto(dst, np.ascontiguousarray(value, dtype=dst.dtype).reshape(-1))
        self._submit()
        return {name: arr.copy() for name, arr in self.outputs.items()}

    def close(self):
        """Free the command list, the graph and the argument buffers."""
        ze = self.dev.ze
        if getattr(self, "list", None):
            ze.zeCommandListDestroy(self.list)
            self.list = None
        if getattr(self, "handle", None):
            self.dev.g.Destroy(self.handle)
            self.handle = None
        for ptr in getattr(self, "ptrs", []):
            ze.zeMemFree(self.dev.ctx, H(ptr))
        self.ptrs = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def native(self):
        """The compiled blob (what OpenVINO's export_model would write)."""
        n = C.c_size_t()
        check(self.dev.g.GetNativeBinary(self.handle, C.byref(n), None), "zeGraphGetNativeBinary")
        buf = (C.c_uint8 * n.value)()
        check(self.dev.g.GetNativeBinary(self.handle, C.byref(n), C.cast(buf, H)), "zeGraphGetNativeBinary")
        return bytes(buf)


class Sequence:
    """Graphs and copies between their argument buffers in one command list, each step after the one before (a barrier
    between): one submit runs them all, where Graph.run() is one submit a graph.

        s = Sequence(dev); s.execute(g0); s.copy(dst, src); s.execute(g1); s.close(); s.run()
    """

    def __init__(self, dev):
        self.dev, self.steps = dev, 0
        self.list = H()
        ld = ListDesc(STYPE_LIST_DESC, None, dev.ordinal, 0)
        check(dev.ze.zeCommandListCreate(dev.ctx, dev.device, C.byref(ld), C.byref(self.list)), "zeCommandListCreate")

    def _step(self):
        if self.steps:
            check(self.dev.ze.zeCommandListAppendBarrier(self.list, None, 0, None), "zeCommandListAppendBarrier")
        self.steps += 1

    def execute(self, graph):
        self._step()
        check(self.dev.g.AppendGraphExecute(self.list, graph.handle, None, None, 0, None), "zeAppendGraphExecute")

    def copy(self, dst, src):
        """Copy numpy array `src` into `dst` (both views of argument buffers, contiguous, the same number of bytes)."""
        if dst.nbytes != src.nbytes or not (dst.flags.c_contiguous and src.flags.c_contiguous):
            raise ValueError("copy: %d bytes into %d, or not contiguous" % (src.nbytes, dst.nbytes))
        self._step()
        check(self.dev.ze.zeCommandListAppendMemoryCopy(self.list, H(dst.ctypes.data), H(src.ctypes.data), src.nbytes,
                                                        None, 0, None), "zeCommandListAppendMemoryCopy")

    def close(self):
        check(self.dev.ze.zeCommandListClose(self.list), "zeCommandListClose")

    def run(self, timeout=None):
        lists = (H * 1)(self.list)
        check(self.dev.ze.zeCommandQueueExecuteCommandLists(self.dev.queue, 1, lists, None), "ExecuteCommandLists")
        ns = 2**64 - 1 if timeout is None else int(timeout * 1e9)
        check(self.dev.ze.zeCommandQueueSynchronize(self.dev.queue, C.c_uint64(ns)), "zeCommandQueueSynchronize")

    def __del__(self):
        if getattr(self, "list", None):
            self.dev.ze.zeCommandListDestroy(self.list)
            self.list = None


def compile_onnx(model, input_precision=None, output_precision=None, turbo=False, device=None):
    """An ONNX model (path or ModelProto) compiled by the driver; what OpenVINO's compile_tool -ip/-op does."""
    import onnx

    import ov_ir

    if isinstance(model, (str, os.PathLike)):
        model = onnx.load(model)
    xml, weights, io = ov_ir.to_ir(model, input_precision, output_precision)
    return (device or default_device(turbo)).compile(xml, weights, ov_ir.build_flags(io, turbo=turbo))


def compile_tool(path, blob, input_precision=None, output_precision=None):
    """compile_tool -m path -o blob -ip P -op P, without OpenVINO."""
    data = compile_onnx(path, input_precision, output_precision).native()
    with open(blob + ".part", "wb") as f:
        f.write(data)
    os.replace(blob + ".part", blob)
    return blob


_DEVICES = {}


def default_device(turbo=False):
    """One Device (context and queue) per turbo setting, shared by the process."""
    if turbo not in _DEVICES:
        _DEVICES[turbo] = Device(turbo=turbo)
    return _DEVICES[turbo]


# The part of OpenVINO's Python API our NPU scripts use, over Level Zero.

class Tensor:
    def __init__(self, array):
        self.data = array


class Outputs(dict):
    """Results by output name, or by index like OpenVINO's."""

    def __init__(self, names, arrays):
        super().__init__(zip(names, arrays))
        self.order = names

    def __getitem__(self, key):
        return dict.__getitem__(self, self.order[key] if isinstance(key, int) else key)


class InferRequest:
    def __init__(self, graph):
        self.graph = graph
        self.in_names = list(graph.inputs)
        self.out_names = list(graph.outputs)

    def get_input_tensor(self, i=0):
        return Tensor(self.graph.inputs[self.in_names[i]])

    def get_output_tensor(self, i=0):
        return Tensor(self.graph.outputs[self.out_names[i]])

    def infer(self, inputs=None, share_inputs=False, share_outputs=False):
        if inputs is not None:
            if not isinstance(inputs, dict):
                inputs = dict(enumerate(inputs if isinstance(inputs, (list, tuple)) else [inputs]))
            for key, value in inputs.items():
                dst = self.graph.inputs[self.in_names[key] if isinstance(key, int) else key]
                np.copyto(dst, np.asarray(value).reshape(dst.shape), casting="unsafe")
        self.graph.run()
        arrays = [self.graph.outputs[n] for n in self.out_names]
        return Outputs(self.out_names, arrays if share_outputs else [a.copy() for a in arrays])


class CompiledModel:
    def __init__(self, graph):
        self.graph = graph

    def create_infer_request(self):
        return InferRequest(self.graph)

    def export_model(self):
        import io

        return io.BytesIO(self.graph.native())


class Core:
    """openvino.Core's import_model / compile_model / read_model for the NPU, over Level Zero."""

    @staticmethod
    def _turbo(config):
        return bool(config) and str(config.get("NPU_TURBO", "NO")).upper() in ("YES", "TRUE", "1")

    def import_model(self, blob, device="NPU", config=None):
        if hasattr(blob, "getvalue"):
            blob = blob.getvalue()
        return CompiledModel(default_device(self._turbo(config)).graph(bytes(blob)))

    def read_model(self, path):
        import onnx

        return onnx.load(path)

    def compile_model(self, model, device="NPU", config=None):
        turbo = self._turbo(config)
        return CompiledModel(compile_onnx(model, turbo=turbo, device=default_device(turbo)))


@contextlib.contextmanager
def npu_lock():
    """Hold the host's NPU lock file (NPU_LOCK, default ~/cache/npu.lock) when it exists: one device job at a time."""
    path = os.environ.get("NPU_LOCK") or os.path.expanduser("~/cache/npu.lock")
    if not os.path.isdir(os.path.dirname(path)):
        yield
        return
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def infer_tool(blob, *inputs, timeout=300, turbo=False):
    """Run a blob once on `inputs` (in argument order) under the NPU lock; returns each output flattened, as the
    infer_tool command's output files read back with np.fromfile were."""
    graph = default_device(turbo).graph(bytes(blob))
    try:
        for name, x in zip(graph.inputs, inputs):
            dst = graph.inputs[name]
            np.copyto(dst, np.asarray(x).reshape(dst.shape), casting="unsafe")
        with npu_lock():
            graph.run(timeout)
        return [a.reshape(-1).copy() for a in graph.outputs.values()]
    finally:
        graph.close()


def infer_files(blob, input_paths, timeout=120):
    """infer_tool -m blob -i a.bin,b.bin: each input's raw bytes from a file; returns the first output flattened, or None
    when the driver refuses the blob or the run fails (a probe's patched blob may do either)."""
    try:
        graph = default_device().graph(bytes(blob))
    except ZeError:
        return None
    try:
        for name, path in zip(graph.inputs, input_paths):
            dst = graph.inputs[name].reshape(-1).view(np.uint8)
            raw = np.fromfile(path, np.uint8)
            dst[:len(raw)] = raw[:dst.size]
        with npu_lock():
            graph.run(timeout)
        return next(iter(graph.outputs.values())).reshape(-1).copy()
    except ZeError:
        return None
    finally:
        graph.close()
