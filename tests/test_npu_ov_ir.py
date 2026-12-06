"""scripts/npu/ov_ir.py: the OpenVINO IR it writes from ONNX for the NPU driver's compiler, checked without a device.

On the NPU these IRs compile to blobs equal to OpenVINO's own (PLaMo 3's layers and head, the int8 conv blocks of
dpu-probes); here the checks are on the IR: the operator forms the frontend uses, weights kept packed, the constants laid
out in the weights buffer, and the build flags."""

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper, parser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "npu"))
import ov_ir  # noqa: E402


def _model(body, initializer=(), opset=17, ir_version=9):
    model = parser.parse_model(
        '<ir_version: %d, opset_import: ["" : %d]> %s' % (ir_version, opset, body)
    )
    model.graph.initializer.extend(initializer)
    return model


class IR:
    """The written IR: layers by id, the producer of each input port, and the weights buffer."""

    def __init__(self, model, *precisions):
        text, self.weights, self.io = ov_ir.to_ir(model, *precisions)
        root = ET.fromstring(text)
        self.layers = {int(layer.get("id")): layer for layer in root.find("layers")}
        self.inputs = {}
        for e in root.find("edges"):
            self.inputs.setdefault(int(e.get("to-layer")), {})[
                int(e.get("to-port"))
            ] = int(e.get("from-layer"))

    def of_type(self, kind):
        return [layer for layer in self.layers.values() if layer.get("type") == kind]

    def types(self):
        return sorted(layer.get("type") for layer in self.layers.values())

    def source(self, layer, port):
        return self.layers[self.inputs[int(layer.get("id"))][port]]

    def const(self, layer, dtype):
        d = layer.find("data")
        offset, size = int(d.get("offset")), int(d.get("size"))
        return np.frombuffer(self.weights[offset : offset + size], dtype)


def test_frontend_rewrites():
    """Sigmoid(x)*x -> Swish, Neg -> Multiply by -1, a last-two-axes Transpose folded into MatMul, Identity dropped,
    and the same Gather written once."""
    table = numpy_helper.from_array(np.arange(32, dtype=np.float32).reshape(8, 4), "T")
    model = _model(
        """
    g (float[2, 4] x, int64[2] p) => (float[4, 2] y) {
        s = Sigmoid(x)
        a = Mul(x, s)
        g1 = Gather<axis = 0>(T, p)
        g2 = Gather<axis = 0>(T, p)
        b = Add(a, g1)
        c = Mul(b, g2)
        n = Neg(c)
        t = Transpose<perm = [1, 0]>(n)
        m = MatMul(t, n)
        i = Identity(m)
        y = Slice(i, st, en, ax)
    }""",
        [table]
        + [
            numpy_helper.from_array(np.array(v, np.int64), k)
            for k, v in (("st", [0]), ("en", [2]), ("ax", [1]))
        ],
    )
    ir = IR(model)
    kinds = ir.types()
    assert (
        "Sigmoid" not in kinds and "Transpose" not in kinds and "Negative" not in kinds
    )
    assert kinds.count("Swish") == 1 and kinds.count("Gather") == 1
    (mm,) = ir.of_type("MatMul")
    assert (
        mm.find("data").get("transpose_a") == "true"
        and mm.find("data").get("transpose_b") == "false"
    )
    negs = [m for m in ir.of_type("Multiply") if ir.source(m, 1).get("type") == "Const"]
    assert [ir.const(ir.source(m, 1), np.float32).tolist() for m in negs] == [[-1.0]]
    # the graph output keeps its name on the producing layer (the driver names outputs after it)
    (res,) = ir.of_type("Result")
    assert ir.source(res, 0).get("name") == "y"


def test_int4_weights_stay_packed():
    rng = np.random.default_rng(0)
    q = rng.integers(-8, 8, (4, 6)).astype(np.int8)
    lo, hi = (
        (q.reshape(-1)[0::2] & 15).astype(np.uint8),
        (q.reshape(-1)[1::2] & 15).astype(np.uint8),
    )
    raw = (lo | (hi << 4)).tobytes()
    packed = helper.make_tensor("w", TensorProto.INT4, q.shape, raw, raw=True)
    scale = numpy_helper.from_array(rng.uniform(0.5, 1, 6).astype(np.float32), "s")
    model = _model(
        """
    g (float[3, 4] x) => (float[3, 6] y) {
        wf = DequantizeLinear<axis = 1>(w, s)
        y = MatMul(x, wf)
    }""",
        [packed, scale],
        opset=21,
        ir_version=10,
    )
    ir = IR(model)
    (w,) = [c for c in ir.of_type("Const") if c.get("name") == "w"]
    assert (
        w.find("data").get("element_type") == "i4"
        and w.find("data").get("shape") == "4, 6"
    )
    assert (
        ir.const(w, np.uint8).tobytes() == raw
    )  # the bytes as ONNX packs them, first element in the low half
    (mul,) = ir.of_type("Multiply")
    assert ir.source(mul, 0).get("type") == "Convert"
    s = ir.source(mul, 1)
    assert s.find("data").get("shape") == "1, 6"
    np.testing.assert_array_equal(ir.const(s, np.float32), numpy_helper.to_array(scale))


def test_int8_cast_of_a_weight_is_not_folded():
    """Folding Cast(int8 constant) would write the weights as float: twice the blob, half the speed."""
    w = numpy_helper.from_array(np.ones((4, 6), np.int8), "w")
    s = numpy_helper.from_array(np.full((1, 6), 0.5, np.float32), "s")
    model = _model(
        """
    g (float[3, 4] x) => (float[3, 6] y) {
        wf = Cast<to = 1>(w)
        ws = Mul(wf, s)
        y = MatMul(x, ws)
    }""",
        [w, s],
    )
    ir = IR(model)
    (c,) = [c for c in ir.of_type("Const") if c.get("name") == "w"]
    assert c.find("data").get("element_type") == "i8"
    assert ir.types().count("Convert") == 1


def test_quantized_conv_block_and_io_precision():
    """QuantizeLinear -> FakeQuantize(0..255) -> Convert; DequantizeLinear subtracts its zero point even when 0, from a
    Convert of the zero point in its own type; -ip/-op U8 make the I/O uint8 with Converts, as compile_tool does."""
    rng = np.random.default_rng(1)
    inits = [
        numpy_helper.from_array(
            rng.integers(-127, 128, (8, 4, 1, 1)).astype(np.int8), "W"
        ),
        numpy_helper.from_array(np.full(8, 0.01, np.float32), "ws"),
        numpy_helper.from_array(np.zeros(8, np.int8), "wz"),
        numpy_helper.from_array(np.float32(0.02), "xs"),
        numpy_helper.from_array(np.uint8(128), "xz"),
        numpy_helper.from_array(np.float32(0.05), "ys"),
        numpy_helper.from_array(np.uint8(3), "yz"),
    ]
    model = _model(
        """
    g (float[1, 4, 4, 4] x) => (float[1, 8, 4, 4] y) {
        xq = QuantizeLinear(x, xs, xz)
        xd = DequantizeLinear(xq, xs, xz)
        wd = DequantizeLinear<axis = 0>(W, ws, wz)
        c = Conv<kernel_shape = [1, 1]>(xd, wd)
        cq = QuantizeLinear(c, ys, yz)
        y = DequantizeLinear(cq, ys, yz)
    }""",
        inits,
    )
    ir = IR(model, "U8", "U8")
    (param,) = ir.of_type("Parameter")
    assert param.find("data").get("element_type") == "u8"
    fq = ir.of_type("FakeQuantize")
    assert len(fq) == 2
    ranges = [
        [ir.const(ir.source(f, k), np.float32)[0] for k in (1, 2, 3, 4)] for f in fq
    ]
    np.testing.assert_allclose(ranges[0], [-128 * 0.02, 127 * 0.02, 0, 255], rtol=1e-6)
    np.testing.assert_allclose(ranges[1], [-3 * 0.05, 252 * 0.05, 0, 255], rtol=1e-6)
    assert len(ir.of_type("Subtract")) == 3  # x, weights (zero point 0), conv output
    wz = [
        s
        for s in ir.of_type("Subtract")
        if ir.source(ir.source(s, 1), 0).find("data").get("shape") == "8, 1, 1, 1"
    ]
    assert (
        len(wz) == 1
        and ir.source(ir.source(wz[0], 1), 0).find("data").get("element_type") == "i8"
    )
    (res,) = ir.of_type("Result")
    last = ir.source(res, 0)
    assert (
        last.get("type") == "Convert"
        and last.find("data").get("destination_type") == "u8"
    )
    assert ov_ir.build_flags(ir.io) == (
        '--inputs_precisions="0:U8" --inputs_layouts="0:NCHW" --outputs_precisions="0:U8" --outputs_layouts="0:NCHW" '
        '--config NPU_MAX_TILES="1" NPU_STEPPING="1" NPU_BATCH_MODE="COMPILER" NPU_PLATFORM="5020"'
    )


def test_weights_are_laid_out_after_pruning():
    """Constants are written in layer order into one buffer; those no output needs are not written."""
    a = numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "A")
    unused = numpy_helper.from_array(np.ones((2, 3), np.float32), "U")
    model = _model(
        """
    g (float[2, 3] x) => (float[2, 3] y) {
        s = Sigmoid(x)
        y = Add(x, A)
        z = Mul(s, U)
    }""",
        [a, unused],
    )
    ir = IR(model)
    consts = ir.of_type("Const")
    assert [c.get("name") for c in consts] == ["A"] and len(ir.weights) == 24
    np.testing.assert_array_equal(ir.const(consts[0], np.float32), np.arange(6))


def test_unsupported_operator_is_reported():
    with pytest.raises(NotImplementedError, match="LRN"):
        ov_ir.to_ir(
            _model(
                "g (float[1, 4, 2, 2] x) => (float[1, 4, 2, 2] y) { y = LRN<size = 3>(x) }"
            )
        )


def test_blocked_dequantize():
    """Opset-21 block_size: the axis is split into (blocks, block) around the scale's Multiply; a single block spanning
    the axis is per-column and written without the reshapes (the form the compiler keeps packed)."""
    rng = np.random.default_rng(2)
    q = numpy_helper.from_array(rng.integers(-8, 8, (8, 6)).astype(np.int8), "q")
    for block, blocks in ((4, 2), (8, 1)):
        s = numpy_helper.from_array(
            rng.uniform(0.5, 1, (blocks, 6)).astype(np.float32), "s"
        )
        model = _model(
            """
        g (float[3, 8] x) => (float[3, 6] y) {
            w = DequantizeLinear<axis = 0, block_size = %d>(q, s)
            y = MatMul(x, w)
        }"""
            % block,
            [q, s],
            opset=21,
            ir_version=10,
        )
        ir = IR(model)
        (mul,) = ir.of_type("Multiply")
        if blocks == 1:
            assert "Reshape" not in ir.types()
            assert ir.source(mul, 1).find("data").get("shape") == "1, 6"
        else:
            assert ir.types().count("Reshape") == 2
            assert ir.source(mul, 1).find("data").get("shape") == "2, 1, 6"


def test_fp16_neg():
    """Neg of an fp16 tensor multiplies by an fp16 -1 (an f32 constant fails the compiler's element type check)."""
    model = _model(
        """
    g (float16[1, 2, 4] x) => (float16[1, 2, 4] y) {
        y = Neg(x)
    }"""
    )
    ir = IR(model)
    (mul,) = ir.of_type("Multiply")
    c = ir.source(mul, 1)
    assert c.find("data").get("element_type") == "f16"
    assert ir.const(c, np.float16).tolist() == [-1.0]
