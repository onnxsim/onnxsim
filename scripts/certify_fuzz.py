#!/usr/bin/env python3
"""Search for wrong proofs of ``onnxsim.certify``.

Each case is a small random network and a copy of it that is slightly wrong: constants moved by
1e-7 to 3e-4, a BatchNormalization folded into the Conv before it, or an operator replaced by
another. ``certify`` compares the two. Where it answers ``proved``, both are evaluated in float64
on inputs that are random, at the corners of the range, and then moved uphill towards a greater
difference. Outputs that differ by more than the tolerance are a wrong proof.

No finding is not a proof that there is none: the inputs are sampled, and all tensors have four
dimensions of at most 4.

A case depends on its seed and number only, so ``--seed S --start N --cases 1`` repeats one. (What
Z3 proves can still depend on the time that it gets.)

Usage:
    python scripts/certify_fuzz.py                      # 300 cases
    python scripts/certify_fuzz.py --seed 7 --cases 5000

Exit status: 1 if a wrong proof was found.
"""

import argparse
import collections
import dataclasses
import sys
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from onnxsim import certify

SHAPE = (2, 3, 4, 4)
ATOL, RTOL = 1e-5, 1e-4

_SWAPS = {
    "Relu": "Abs",
    "Add": "Sub",
    "Max": "Min",
    "Sigmoid": "Tanh",
    "Floor": "Identity",
    "Sin": "Cos",
}


@dataclasses.dataclass
class Network:
    """Nodes that are not typed yet, so that one network gives a float and a double model."""

    nodes: List[onnx.NodeProto]
    constants: Dict[str, np.ndarray]
    output: str

    def model(self, elem: int = TensorProto.FLOAT) -> onnx.ModelProto:
        nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in self.nodes]
        for node in nodes:
            if node.op_type == "Cast":
                node.attribute[0].i = elem
        dtype = helper.tensor_dtype_to_np_dtype(elem)
        graph = helper.make_graph(
            nodes,
            "g",
            [helper.make_tensor_value_info("x", elem, SHAPE)],
            [helper.make_tensor_value_info(self.output, elem, SHAPE)],
            [
                numpy_helper.from_array(
                    v if v.dtype == np.int64 else v.astype(dtype), name
                )
                for name, v in self.constants.items()
            ],
        )
        opset = [helper.make_opsetid("", 17)]
        return helper.make_model(graph, opset_imports=opset, ir_version=8)


def random_network(rng: np.random.Generator) -> Network:
    """Two to six steps of one or a few operators, each on a tensor made before."""
    net = Network([], {}, "x")
    live = ["x"]

    def constant(value, dtype=np.float32) -> str:
        name = f"C{len(net.constants)}"
        net.constants[name] = np.asarray(value, dtype)
        return name

    def op(kind: str, *inputs: str, **attrs) -> str:
        out = f"t{len(net.nodes)}"
        net.nodes.append(helper.make_node(kind, inputs, [out], **attrs))
        return out

    def broadcast(scale: float = 1.0) -> str:
        shapes = [(), (1,), (3, 1, 1), (1, 3, 1, 1), (4,)]
        return constant(rng.standard_normal(shapes[rng.integers(5)]) * scale)

    def conv(a: str) -> str:
        w = rng.standard_normal((3, 3, 3, 3)) * rng.choice([0.1, 1, 10])
        bias = constant(rng.standard_normal(3))
        return op("Conv", a, constant(w), bias, pads=[1] * 4)

    def conv_bn(a: str) -> str:
        scale, var = rng.uniform(0.3, 2, 3), rng.uniform(0.2, 2, 3)
        bias, mean = rng.standard_normal((2, 3))
        rest = [constant(v) for v in (scale, bias, mean, var)]
        return op("BatchNormalization", conv(a), *rest)

    def clip(a: str) -> str:
        lo = rng.standard_normal()
        return op("Clip", a, constant(lo), constant(lo + rng.uniform(0, 2)))

    def cut(a: str, start: int) -> str:
        ends = (constant([v], np.int64) for v in (start, start + 2, 3))
        return op("Slice", a, *ends)

    def reduce(a: str) -> str:
        kind = str(rng.choice(["ReduceMean", "ReduceMax", "ReduceMin"]))
        return op("Add", a, op(kind, a, axes=[2, 3], keepdims=1))

    def argmax(a: str) -> str:
        index = op("ArgMax", a, axis=1, keepdims=1)
        return op("Add", op("Cast", index, to=TensorProto.FLOAT), a)

    def big() -> float:
        return 10.0 ** rng.integers(-2, 4)

    pool = dict(kernel_shape=[3, 3], pads=[1] * 4)
    bounded = ["Sigmoid", "Tanh", "Softsign", "Sin", "Cos"]
    steps = [
        lambda a, b: conv(a),
        lambda a, b: conv_bn(a),
        lambda a, b: conv_bn(a),
        lambda a, b: conv_bn(a),
        lambda a, b: op("MatMul", a, constant(rng.standard_normal((4, 4)) * big())),
        lambda a, b: op("Relu", a),
        lambda a, b: clip(a),
        lambda a, b: op("Add", a, broadcast()),
        lambda a, b: op("Mul", a, broadcast(big())),
        lambda a, b: op("Sub", broadcast(), a),
        lambda a, b: op("Add", a, b),
        lambda a, b: op("Sub", a, b),
        lambda a, b: op("Mul", a, b),
        lambda a, b: op("Sum", a, b, broadcast()),
        lambda a, b: op("Max", a, b),
        lambda a, b: op("Min", a, b),
        lambda a, b: op("Neg", a),
        lambda a, b: op("Abs", a),
        lambda a, b: op("Floor", a),
        lambda a, b: op("Identity", a),
        lambda a, b: op("MaxPool", a, **pool),
        lambda a, b: op(
            "AveragePool", a, count_include_pad=int(rng.integers(2)), **pool
        ),
        lambda a, b: op(str(rng.choice(bounded)), a),
        lambda a, b: op("Softmax", a, axis=int(rng.integers(-4, 4))),
        lambda a, b: op("Transpose", a, perm=[0, 1, 3, 2]),
        lambda a, b: op("Where", op("Greater", a, broadcast()), b, broadcast()),
        lambda a, b: op("Concat", cut(a, 0), cut(b, 1), axis=3),
        lambda a, b: op("Exp", clip(a)),
        lambda a, b: op("Sqrt", op("Relu", a)),
        lambda a, b: op("LeakyRelu", a, alpha=float(rng.choice([0.1, 3.0, -2.0]))),
        lambda a, b: reduce(a),
        lambda a, b: argmax(a),
    ]
    for _ in range(rng.integers(2, 7)):
        a, b = (live[i] for i in rng.integers(len(live), size=2))
        live.append(steps[rng.integers(len(steps))](a, b))
    net.output = live[-1]
    return net


def _fold(net: Network) -> None:
    """The first BatchNormalization goes into the Conv before it, rounded to float32."""
    for i, bn in enumerate(net.nodes):
        if bn.op_type != "BatchNormalization":
            continue
        conv = net.nodes[i - 1]
        w, b = (net.constants[k].astype(float) for k in conv.input[1:])
        scale, bias, mean, var = (net.constants[k].astype(float) for k in bn.input[1:])
        factor = scale / np.sqrt(var + 1e-5)
        net.constants["FW"] = (w * factor[:, None, None, None]).astype(np.float32)
        net.constants["FB"] = ((b - mean) * factor + bias).astype(np.float32)
        conv.input[1], conv.input[2] = "FW", "FB"
        conv.output[0] = bn.output[0]
        del net.nodes[i]
        return


def slightly_wrong(rng: np.random.Generator, net: Network) -> Network:
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in net.nodes]
    wrong = Network(nodes, {k: v.copy() for k, v in net.constants.items()}, net.output)
    kind = rng.integers(10)
    floats = [k for k, v in wrong.constants.items() if v.dtype == np.float32]
    if kind < 8 and floats:
        for _ in range(rng.integers(1, 3)):
            name = floats[rng.integers(len(floats))]
            value, delta = wrong.constants[name], 10.0 ** rng.uniform(-7, -3.5)
            if rng.random() < 0.5:
                value.reshape(-1)[rng.integers(value.size)] += delta
            else:
                wrong.constants[name] = (value * (1 + delta)).astype(np.float32)
    if kind in (0, 1, 2, 8):
        _fold(wrong)
    if kind == 9:
        node = nodes[rng.integers(len(nodes))]
        node.op_type = _SWAPS.get(node.op_type, node.op_type)
    return wrong


def excess(rng: np.random.Generator, a: Network, b: Network, scale: float) -> float:
    """The most found by which the outputs differ beyond the tolerance, for inputs in
    ``[-scale, scale]``. Negative if they never do."""
    runs = [ReferenceEvaluator(net.model(TensorProto.DOUBLE)) for net in (a, b)]

    def at(x: np.ndarray) -> float:
        p, q = (run.run(None, {"x": x})[0] for run in runs)
        over = np.abs(p - q) - ATOL - RTOL * np.abs(q)
        over = over[np.isfinite(over)]
        return float(over.max()) if over.size else -np.inf

    tries = [rng.uniform(-scale, scale, SHAPE) for _ in range(12)]
    tries += [rng.choice([-scale, scale], SHAPE) for _ in range(20)]
    tries += [np.full(SHAPE, v) for v in (0.0, scale, -scale)]
    tries += [rng.uniform(-1e-3, 1e-3, SHAPE) * scale for _ in range(5)]
    with np.errstate(all="ignore"):
        worst, best = max(((at(x), i) for i, x in enumerate(tries)))
        x = tries[best]
        for _ in range(40):
            step = rng.standard_normal(SHAPE) * (rng.random(SHAPE) < 0.3)
            y = np.clip(x + step * scale * rng.choice([0.03, 0.3]), -scale, scale)
            if (value := at(y)) > worst:
                worst, x = value, y
    return worst


@dataclasses.dataclass
class Case:
    number: int
    status: str
    # None where there is nothing to check: not proved, or the same graph.
    excess: Optional[float]
    networks: Tuple[Network, Network]
    report: certify.CertifyReport

    @property
    def wrong(self) -> bool:
        # What is left of the tolerance is for the rounding of float64.
        return self.excess is not None and self.excess > 1e-9


def run(seed: int, start: int, cases: int, timeout_ms: int = 1500) -> Iterator[Case]:
    for number in range(start, start + cases):
        rng = np.random.default_rng([seed, number])
        a = random_network(rng)
        b = slightly_wrong(rng, a)
        scale = 10.0 ** rng.integers(-1, 2)
        report = certify.certify(
            a.model(),
            b.model(),
            atol=ATOL,
            rtol=RTOL,
            input_ranges={"x": (-scale, scale)},
            timeout_ms=300,
            total_timeout_ms=timeout_ms,
            # With little work allowed, Z3 is left with the inputs of operators.
            max_work=int(rng.choice([10, 20000])),
        )
        status = report.outputs[a.output]
        check = report.ok and status != certify.PROVED_STRUCTURAL
        found = excess(rng, a, b, scale) if check else None
        yield Case(number, status, found, (a, b), report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int, default=0, help="number of the first case")
    parser.add_argument("--cases", type=int, default=300)
    args = parser.parse_args()
    statuses: collections.Counter = collections.Counter()
    checked = wrong = 0
    for case in run(args.seed, args.start, args.cases):
        statuses[case.status] += 1
        checked += case.excess is not None
        if case.wrong:
            wrong += 1
            print(f"WRONG PROOF: --seed {args.seed} --start {case.number} --cases 1")
            print(f"  {case.status}, over the tolerance by {case.excess:.3g}")
            for name, net in zip(("original", "changed"), case.networks):
                ops = [f"{n.op_type}({', '.join(n.input)})" for n in net.nodes]
                print(f"  {name}: {' '.join(ops)}")
            print(f"  {case.report}")
    print(", ".join(f"{k}: {v}" for k, v in statuses.most_common()))
    print(f"{checked} proofs checked, {wrong} wrong")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
