"""How many copies of a model ``simplify`` holds at once."""

import os
import subprocess
import sys
import sysconfig
import tracemalloc

import numpy as np
import onnx
import pytest
from onnx import numpy_helper, parser

import onnxsim

# In a process of its own, as the peak of this one may come from other tests.
_CHILD = """
import os, re, sys
import onnx, onnxsim

def peak():  # Unlike ru_maxrss, this does not start from that of the parent.
    status = open("/proc/self/status").read()
    return int(re.search(r"VmHWM:\\s+(\\d+) kB", status)[1]) * 1024

size = os.path.getsize(sys.argv[1])
before = peak()
model = onnx.load(sys.argv[1])
_, ok = onnxsim.simplify(model, check_n=int(sys.argv[2]))
assert ok
print((peak() - before) / size)
"""


def _matmuls(layers, width):
    body = "".join(
        f"m{i} = MatMul(x{i}, w{i})\nx{i + 1} = Relu(m{i})\n" for i in range(layers)
    )
    model = parser.parse_model(
        f"""<ir_version: 8, opset_import: ["": 17]>
        g (float[1,{width}] x0) => (float[1,{width}] x{layers}) {{ {body} }}"""
    )
    rng = np.random.default_rng(0)
    model.graph.initializer.extend(
        numpy_helper.from_array(rng.random((width, width), np.float32), f"w{i}")
        for i in range(layers)
    )
    return model


def _simplify_binding(source):
    return onnxsim.onnx_simplifier.C.simplify(
        onnxsim.onnx_simplifier._get_model_executor(None),
        source,
        skip_optimizers=[],
        tensor_size_threshold=1024,
        target_opset_version=None,
        rewriter=None,
        overwrite_input_shapes=None,
        unused_output=None,
        extra_optimizers=None,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
@pytest.mark.skipif(
    bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    reason="free-threaded Python keeps freed memory, so a process's memory does "
    "not show it; test_binding_frees_the_serialized_model covers it there",
)
@pytest.mark.parametrize("check_n, copies", [(0, 4), (1, 4.5)])
def test_simplify_holds_few_copies_of_the_weights(tmp_path, check_n, copies):
    """The caller's model, the simplified one and its serialized form: 3 copies.

    The serialized original and a second copy of the result used to add two.
    Checking serializes a model once more (two copies while it does); giving
    onnxruntime those bytes instead of a file used to add a fifth.
    """
    if check_n:
        pytest.importorskip("onnxruntime")
    path = tmp_path / "model.onnx"
    onnx.save(_matmuls(layers=32, width=1000), path)
    # AddressSanitizer, if this runs under it, must not hold on to freed memory.
    asan = "quarantine_size_mb=0:thread_local_quarantine_size_kb=0"
    options = [o for o in (os.environ.get("ASAN_OPTIONS"), asan) if o]
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), str(check_n)],
        capture_output=True,
        text=True,
        env={**os.environ, "ASAN_OPTIONS": ":".join(options)},
    )
    assert run.returncode == 0, run.stderr
    assert float(run.stdout.split()[-1]) < copies


def test_binding_frees_the_serialized_model():
    """Python's live objects, unlike a process's memory, don't depend on the build."""

    class Model:
        def SerializeToString(self):
            data = model.SerializeToString()
            self.size = len(data)
            tracemalloc.reset_peak()  # Serializing may need copies of its own.
            return data

    model = _matmuls(layers=4, width=500)
    source = Model()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        result = _simplify_binding(source)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert len(result) > 0.9 * source.size
    assert peak < 1.5 * source.size  # The input and the result, not both at once.


def test_binding_takes_a_model_or_its_bytes():
    model = parser.parse_model(
        """<ir_version: 8, opset_import: ["": 17]>
        g (float[2] x) => (float[2] y) { a = Identity(x) y = Relu(a) }"""
    )
    for source in (model, model.SerializeToString()):
        simplified = onnx.load_from_string(_simplify_binding(source))
        assert [n.op_type for n in simplified.graph.node] == ["Relu"]
