"""The C++ shape_cost / index_facts passes (onnxsim/ported_shape_cost.cpp), through
``onnxsim.run_pass`` and through the Python wrappers in ``onnxsim.shape_cost`` and
``onnxsim.index_facts`` that now delegate to them."""

import dataclasses
import json

import numpy as np
import onnx
from onnx import numpy_helper, parser

import onnxsim
from onnxsim import index_facts as IF
from onnxsim import shape_cost as SC
from onnxsim import shape_ranges as sr


def _model(body, initializer=(), opset=17, ir_version=8):
    m = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )
    m.graph.initializer.extend(initializer)
    return m


def _w(name, *shape):
    rng = np.random.default_rng(0)
    return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)


def _conv_net():
    return _model(
        """g (float[N,3,H,W] x) => (float[N,10] y) {
          c1 = Conv<pads=[1,1,1,1]>(x, W1)
          r1 = Relu(c1)
          p1 = MaxPool<kernel_shape=[2,2], strides=[2,2]>(r1)
          gp = GlobalAveragePool(p1)
          fl = Flatten(gp)
          y = Gemm<transB=1>(fl, W3)
        }""",
        [_w("W1", 8, 3, 3, 3), _w("W3", 10, 8)],
    )


def test_passes_are_registered():
    names = {p["name"] for p in onnxsim.list_passes()}
    assert {
        "shape_cost_bounds",
        "shape_cost_node",
        "shape_cost_verify_arena",
        "index_facts",
    } <= names


def test_bounds_pass_info():
    dims = {"N": [1, 4], "H": [8, 32], "W": [8, 32]}
    info = onnxsim.run_pass(
        "shape_cost_bounds", _conv_net(), dim_ranges=json.dumps(dims)
    ).info
    tensors = {t["name"]: t for t in info["tensors"]}
    assert tensors["c1"]["bytes"] == [1 * 8 * 8 * 8 * 4, 4 * 8 * 32 * 32 * 4]
    assert tensors["p1"]["shape"][2] == [4, 16, None]
    assert tensors["W1"]["kind"] == "weight" and tensors["x"]["kind"] == "input"
    lo = 8 * 8 * 8 * 27 + 10 * 8
    hi = 4 * 8 * 32 * 32 * 27 + 4 * 10 * 8
    assert info["macs"] == [lo, hi]
    assert info["arena"]["verified"] and info["complete"]
    assert info["notes"] == []


def test_bounds_wrapper_matches_pass():
    m = _conv_net()
    cb = SC.bounds(m, {"N": (1, 4), "H": (8, 32), "W": (8, 32)})
    assert cb.tensors["c1"].bytes == SC.Bound(2048, 131072)
    assert cb.tensors["c1"].shape == (
        sr.Dim(1, 4),
        sr.Dim(8, 8),
        sr.Dim(8, 32),
        sr.Dim(8, 32),
    )
    assert cb.macs.hi == 4 * 8 * 32 * 32 * 27 + 320
    assert cb.flops == cb.macs.scale(2)
    assert cb.arena is not None and cb.arena.verified
    for name, (off, size) in cb.arena.tensor_offsets.items():
        assert size >= cb.tensors[name].bytes.hi
        assert off + size <= cb.arena.arena_bytes
    # nodes in graph order, Relu has no MACs
    assert [n.op_type for n in cb.nodes][:2] == ["Conv", "Relu"]
    assert cb.nodes[1].macs is None


def test_unranged_dim_is_noted_and_unbounded():
    cb = SC.bounds(_conv_net(), {"N": (1, 4)})
    assert cb.peak_live_bytes.hi is None and cb.arena is None
    assert cb.notes[0] == "dimension(s) without a range, treated as unbounded: H, W"
    assert "x" in cb.unbounded_tensors


def test_input_shapes_and_value_ranges():
    m = _model(
        """g (float[N,10] x, int64[1] k) => (float[N,K] v, int64[N,K] i) {
          v, i = TopK<axis=1>(x, k)
        }"""
    )
    cb = SC.bounds(m, input_shapes={"x": [(1, 3), 10]}, input_ranges={"k": (2, 5)})
    assert cb.tensors["v"].shape == (sr.Dim(1, 3), sr.Dim(2, 5))
    # an array value range travels in the annotation encoding
    cb2 = SC.bounds(
        m,
        input_shapes={"x": [(1, 3), 10]},
        input_ranges={"k": (np.array([3]), np.array([4]))},
    )
    assert cb2.tensors["v"].shape == (sr.Dim(1, 3), sr.Dim(3, 4))


def test_dtype_widths():
    m = _model(
        """g (bfloat16[4,4] x, int4[8] q, string[3] s) => (bfloat16[4,4] y) {
          y = Relu(x)
        }""",
        opset=21,
        ir_version=10,
    )
    cb = SC.bounds(m)
    assert cb.tensors["x"].bytes == SC.Bound(32, 32)
    assert cb.tensors["q"].bytes == SC.Bound(4, 4)
    assert cb.tensors["s"].bytes.hi is None
    assert cb.tensors["s"].note == "element type has no fixed width"


def test_shape_fallback_rules_through_the_node_pass():
    m = _model(
        """g (float[N,2,H,W] x) => (float y) {
          y = Resize<mode="nearest">(x, roi, sc)
        }""",
        [
            numpy_helper.from_array(np.zeros(0, np.float32), "roi"),
            numpy_helper.from_array(np.array([1, 1, 1.5, 2], np.float32), "sc"),
        ],
        opset=13,
    )
    node = m.graph.node[0]
    iv = {
        t.name: (numpy_helper.to_array(t), numpy_helper.to_array(t))
        for t in m.graph.initializer
    }
    x = (sr.Dim(1, 3), sr.Dim(2, 2), sr.Dim(4, 9), sr.Dim(2, 5))
    out = SC.shape_fallback(node, [x, None, None], iv)
    assert out == [(sr.Dim(1, 3), sr.Dim(2, 2), sr.Dim(5, 14), sr.Dim(4, 10))]
    # an op without a rule: unknown outputs
    other = onnx.helper.make_node("NoSuchOp", ["x"], ["a", "b"])
    assert SC.shape_fallback(other, [x], {}) == [None, None]


def test_node_macs_and_alias():
    node = onnx.helper.make_node("Gemm", ["a", "b"], ["y"], transB=1)
    shapes = {"a": (sr.Dim(1, 4), sr.exact(8)), "b": (sr.exact(10), sr.exact(8))}
    assert SC._node_macs(node, shapes.get) == SC.Bound(80, 320)
    relu = onnx.helper.make_node("Relu", ["x"], ["y"])
    assert SC._node_macs(relu, shapes.get) is None
    assert SC._alias_allowed(relu, "x", "y", {})
    add = onnx.helper.make_node("Add", ["r", "b"], ["y"])
    t = {
        n: SC.TensorBound(n, "activation", s, 32, SC.Bound(8, 8), SC.Bound(32, 32))
        for n, s in (("r", sr.from_ints([2, 4])), ("y", sr.from_ints([2, 4])))
    }
    assert SC._alias_allowed(add, "r", "y", t)
    t["r"] = dataclasses.replace(t["r"], shape=(sr.Dim(1, 2), sr.exact(4)))
    assert not SC._alias_allowed(add, "r", "y", t)


def test_verify_arena_pass_and_wrapper():
    m = _model(
        """g (float[N,8] a, float[M,8] b) => (float[Q,8] y) {
          r = Relu(a)
          s = Add(r, b)
          y = Relu(s)
        }"""
    )
    cb = SC.bounds(m, {"N": (1, 4), "M": (1, 4)})
    assert cb.arena is not None and cb.arena.verified
    bad = {"a": (0, 128), "b": (128, 128), "r": (256, 128), "s": (256, 128)}
    bad["y"] = (384, 128)
    ok, why = SC._verify_plan(m, bad, 1024, cb.tensors, {"a", "b"}, {"y"})
    assert not ok and why == "'r' and 's' are live together and overlap"
    info = onnxsim.run_pass(
        "shape_cost_verify_arena",
        m,
        offsets=json.dumps({"a": [0, 4]}),
        arena_bytes=8,
        tensors=json.dumps(
            [{"name": "a", "kind": "input", "shape": None, "bytes_hi": 16}]
        ),
        inputs=["a"],
        outputs=[],
    ).info
    assert info == {
        "ok": False,
        "why": "slot of 'a' (4) is smaller than its upper bound (16)",
    }


def test_check_budget_and_control_flow():
    m = _conv_net()
    dims = {"N": (1, 2), "H": (8, 8), "W": (8, 8)}
    cb = SC.bounds(m, dims)
    v = SC.check_budget(m, dims, memory_bytes=cb.peak_live_bytes.hi, macs=1)
    assert v.fits is False  # macs provably exceeds 1
    flow = _model(
        """g (float[2,3] x, bool c) => (float[2,3] y) {
          y = If(c) <then_branch = g1 () => (float[2,3] t) { t = Relu(x) },
                     else_branch = g2 () => (float[2,3] e) { e = Neg(x) }>
        }"""
    )
    cf = SC.bounds(flow)
    assert not cf.complete and cf.macs.hi is None and cf.arena is None
    assert "control-flow subgraph" in cf.notes[0]


def test_index_facts_pass_and_wrapper():
    m = _model(
        """g (float[4,5] x, int64[3] i, int64[2] s) => (float y, float z) {
          y = Gather<axis=0>(x, i)
          z = Slice(x, s, e)
        }""",
        [numpy_helper.from_array(np.array([9, 9], np.int64), "e")],
    )
    rep = IF.index_facts(
        m, {"i": (0, 3), "s": (np.array([5.0, -1.0]), np.array([7.0, np.inf]))}
    )
    assert [f.verdict for f in rep.facts] == [
        IF.IN_RANGE,
        IF.OUT_OF_RANGE,
        IF.UNKNOWN,
    ]
    assert rep.facts[0].detail == "index in [0, 3] is valid for axis size >= 4"
    assert rep.facts[0].size == sr.Dim(4, 4)
    assert rep.facts[2].index_hull == (-1.0, float("inf"))
    assert not rep.proved
    info = onnxsim.run_pass(
        "index_facts",
        m,
        input_ranges=json.dumps({"i": {"min": 0, "max": 3}}),
    ).info
    assert info["facts"][0]["verdict"] == "in_range"
    assert info["facts"][0]["index_hull"] == [0.0, 3.0]
