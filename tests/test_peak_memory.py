"""How many copies of a model ``simplify`` holds at once."""

import subprocess
import sys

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
_, ok = onnxsim.simplify(model)
assert ok
print((peak() - before) / size)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_simplify_holds_few_copies_of_the_weights(tmp_path):
    """The caller's model, the simplified one and its serialized form: 3 copies.

    The serialized original and a second copy of the result used to add two.
    """
    layers, width = 32, 1000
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
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path)], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert float(run.stdout.split()[-1]) < 4


def test_binding_takes_a_model_or_its_bytes():
    model = parser.parse_model(
        """<ir_version: 8, opset_import: ["": 17]>
        g (float[2] x) => (float[2] y) { a = Identity(x) y = Relu(a) }"""
    )

    def run(source):
        result = onnxsim.onnx_simplifier.C.simplify(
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
        return onnx.load_from_string(result)

    for source in (model, model.SerializeToString()):
        assert [n.op_type for n in run(source).graph.node] == ["Relu"]
