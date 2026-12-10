"""Write an OpenVINO IR (v11 xml + weights) from an ONNX model without OpenVINO, for the NPU driver's compiler.

The NPU's Level Zero driver compiles OpenVINO IR (`zenpu.Device.compile`). OpenVINO's ONNX frontend makes that IR from
ONNX; this does the same for the operators our NPU graphs use (the PLaMo 3 layers and head, the int8 convolution and
matmul blocks of `dpu-probes`), following what the frontend emits for each (checked against its IR):

- DequantizeLinear -> Convert -> [Subtract Convert(zero point), when one is given, even 0] -> Multiply by the scale,
  reshaped to broadcast along `axis`; of a constant, the Const stays int8/int4 (the form the compiler keeps compressed).
- QuantizeLinear -> FakeQuantize (levels 256, output range 0..255 or -128..127) -> Convert.
- Sigmoid(x) * x -> Swish; Neg -> Multiply by -1 is left to the compiler (Negative); Identity is dropped.
- Nodes whose inputs are all constants are folded with onnx's reference evaluator, except Cast and DequantizeLinear:
  a weight cast from int8 stays int8 in the IR.

    xml, weights, io = to_ir(onnx.load(path))
    graph = zenpu.Device().compile(xml, weights, build_flags(io))
"""

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

# onnx element type -> (IR element_type, port precision, numpy dtype)
TYPES = {1: ("f32", "FP32", np.float32), 2: ("u8", "U8", np.uint8), 3: ("i8", "I8", np.int8),
         4: ("u16", "U16", np.uint16), 5: ("i16", "I16", np.int16), 6: ("i32", "I32", np.int32),
         7: ("i64", "I64", np.int64), 9: ("boolean", "BOOL", np.bool_), 10: ("f16", "FP16", np.float16),
         11: ("f64", "FP64", np.float64), 12: ("u32", "U32", np.uint32), 13: ("u64", "U64", np.uint64),
         21: ("u4", "U4", np.uint8), 22: ("i4", "I4", np.int8)}
NP_TO_ONNX = {np.dtype(np.float32): 1, np.dtype(np.uint8): 2, np.dtype(np.int8): 3, np.dtype(np.int32): 6,
              np.dtype(np.int64): 7, np.dtype(np.bool_): 9, np.dtype(np.float16): 10, np.dtype(np.float64): 11,
              np.dtype(np.uint16): 4, np.dtype(np.int16): 5, np.dtype(np.uint32): 12, np.dtype(np.uint64): 13}
LEGACY_LAYOUT = {0: "**SCALAR**", 1: "C", 2: "NC", 3: "CHW", 4: "NCHW", 5: "NCDHW"}
ELEMENTWISE = {"Add": "Add", "Sub": "Subtract", "Mul": "Multiply", "Div": "Divide", "Pow": "Power", "Max": "Maximum",
               "Min": "Minimum", "Equal": "Equal", "Greater": "Greater", "Less": "Less", "Where": "Select"}
UNARY = {"Sqrt": "Sqrt", "Relu": "Relu", "Sigmoid": "Sigmoid", "Tanh": "Tanh", "Exp": "Exp", "Erf": "Erf",
         "Abs": "Abs", "Log": "Log", "Floor": "Floor", "Ceil": "Ceiling"}


class Value:
    """An output port: the layer and port that produce it, its shape and its onnx element type."""

    def __init__(self, layer, port, shape, etype):
        self.layer, self.port, self.shape, self.etype = layer, port, tuple(int(d) for d in shape), etype


class Writer:
    def __init__(self):
        self.layers, self.edges, self.weights, self.size = [], [], [], 0  # weights are laid out by prune()

    def add(self, kind, version, data, inputs, outputs, name=None, extra=""):
        """A layer taking `inputs` (Values) and producing `outputs` [(shape, etype, names)]; returns its Values."""
        lid = len(self.layers)
        for port, v in enumerate(inputs):
            self.edges.append((v.layer, v.port, lid, port))
        first_out = len(inputs)
        outs = [Value(lid, first_out + k, s, t) for k, (s, t, _) in enumerate(outputs)]
        self.layers.append(dict(id=lid, name=name or "%s_%d" % (kind, lid), type=kind, version=version, data=data,
                                inputs=[(port, v.shape, v.etype) for port, v in enumerate(inputs)],
                                outputs=[(first_out + k, s, t, names) for k, (s, t, names) in enumerate(outputs)],
                                extra=extra))
        return outs

    def const(self, array, etype=None, name=None, packed=None):
        """A Const layer. `packed` = (shape, bytes) of a 4-bit tensor (two elements a byte, the first in the low half)."""
        if packed is not None:
            shape, raw = packed
        else:
            array = np.asarray(array)
            etype = etype or NP_TO_ONNX[array.dtype]
            shape, raw = array.shape, np.ascontiguousarray(array.astype(TYPES[etype][2])).tobytes()
        data = dict(element_type=TYPES[etype][0], shape=", ".join(str(d) for d in shape), offset=0, size=len(raw))
        v = self.add("Const", "opset1", data, [], [(shape, etype, None)], name)[0]
        self.layers[-1]["raw"] = raw
        return v

    def prune(self):
        """Drop layers no Result depends on (a Sigmoid fused into Swish, a Transpose folded into MatMul) and renumber."""
        feeds = {}
        for f, _, t, _ in self.edges:
            feeds.setdefault(t, []).append(f)
        keep, todo = set(), [l["id"] for l in self.layers if l["type"] == "Result"]
        while todo:
            lid = todo.pop()
            if lid not in keep:
                keep.add(lid)
                todo.extend(feeds.get(lid, []))
        new_id = {old: k for k, old in enumerate(sorted(keep))}
        self.layers = [dict(l, id=new_id[l["id"]]) for l in self.layers if l["id"] in keep]
        self.edges = [(new_id[f], fp, new_id[t], tp) for f, fp, t, tp in self.edges if f in keep and t in keep]
        self.weights, self.size = [], 0
        for l in self.layers:  # the weights of the layers kept, in order
            if "raw" in l:
                l["data"]["offset"] = self.size
                self.weights.append(l["raw"])
                self.size += len(l["raw"])

    def xml(self, rt_info):
        self.prune()
        out = ['<?xml version="1.0"?>', '<net name="onnx_model" version="11">', "\t<layers>"]
        for l in self.layers:
            out.append('\t\t<layer id="%d" name="%s" type="%s" version="%s"%s>' % (
                l["id"], esc(l["name"]), l["type"], l["version"], l["extra"]))
            if l["data"]:
                out.append("\t\t\t<data %s />" % " ".join('%s="%s"' % (k, esc(str(v))) for k, v in l["data"].items()))
            for tag, ports in (("input", l["inputs"]), ("output", l["outputs"])):
                if not ports:
                    continue
                out.append("\t\t\t<%s>" % tag)
                for p in ports:
                    port, shape, etype = p[:3]
                    names = p[3] if len(p) > 3 and p[3] else None
                    out.append('\t\t\t\t<port id="%d" precision="%s"%s>' % (
                        port, TYPES[etype][1], (' names="%s"' % esc(names)) if names else ""))
                    out.extend("\t\t\t\t\t<dim>%d</dim>" % d for d in shape)
                    out.append("\t\t\t\t</port>")
                out.append("\t\t\t</%s>" % tag)
            out.append("\t\t</layer>")
        out.append("\t</layers>")
        out.append("\t<edges>")
        out.extend('\t\t<edge from-layer="%d" from-port="%d" to-layer="%d" to-port="%d" />' % e for e in self.edges)
        out.append("\t</edges>")
        out.append("\t<rt_info>")
        out.extend('\t\t<%s value="%s" />' % (k, v) for k, v in rt_info.items())
        out.append("\t</rt_info>")
        out.append("</net>")
        return "\n".join(out) + "\n"


def esc(s):
    return s.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def attrs_of(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def fold(node, values, opset):
    """Evaluate a node whose inputs are all constants."""
    from onnx.reference import ReferenceEvaluator

    ins = [n for n in node.input if n]
    graph = onnx.helper.make_graph(
        [node], "fold", [onnx.helper.make_tensor_value_info(n, NP_TO_ONNX.get(values[n].dtype, 1), values[n].shape)
                         for n in ins], [onnx.helper.make_tensor_value_info(n, 0, None) for n in node.output])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", opset)])
    res = ReferenceEvaluator(model).run(None, {n: values[n] for n in ins})
    return dict(zip(node.output, res))


PRECISION_NAMES = {"FP32": 1, "U8": 2, "I8": 3, "FP16": 10, "I32": 6, "I64": 7}


def to_ir(model, input_precision=None, output_precision=None):
    """Returns (xml text, weights bytes, io) where io lists ((name, onnx type, shape) of inputs, then of outputs).

    `input_precision` / `output_precision` ("U8", "FP16", ... or an onnx element type) set every input's / output's
    element type with a Convert next to it, as compile_tool's -ip / -op (OpenVINO's PrePostProcessor) do."""
    ip = PRECISION_NAMES.get(input_precision, input_precision)
    op_ = PRECISION_NAMES.get(output_precision, output_precision)
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    inferred = shape_inference.infer_shapes(model, data_prop=True)
    g = inferred.graph
    shapes = {}
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        t = vi.type.tensor_type
        shapes[vi.name] = ([d.dim_value for d in t.shape.dim], t.elem_type)

    w = Writer()
    vals = {}  # onnx name -> Value
    consts = {}  # onnx name -> numpy array (constant)
    packed = {}  # onnx name -> (etype, shape, packed bytes) of 4-bit initializers
    for init in g.initializer:
        if init.data_type in (21, 22):
            dims = tuple(init.dims)
            raw = init.raw_data if init.HasField("raw_data") else bytes(np.asarray(init.int32_data, np.uint8))
            packed[init.name] = (init.data_type, dims, raw)
        else:
            consts[init.name] = numpy_helper.to_array(init)
    init_names = {i.name for i in g.initializer}
    for inp in g.input:
        if inp.name in init_names:
            continue
        shape, etype = shapes[inp.name]
        ptype = ip or etype
        v = w.add("Parameter", "opset1", dict(shape=",".join(map(str, shape)), element_type=TYPES[ptype][0]), [],
                  [(shape, ptype, inp.name)], inp.name)[0]
        if ptype != etype:
            v = w.add("Convert", "opset1", dict(destination_type=TYPES[etype][0]), [v], [(shape, etype, None)])[0]
        vals[inp.name] = v

    def value(name):
        """The Value of an onnx tensor, emitting a Const the first time a constant is used."""
        if name not in vals:
            if name in packed:
                etype, dims, raw = packed[name]
                vals[name] = w.const(None, etype, name, packed=(dims, raw))
            else:
                vals[name] = w.const(consts[name], name=name)
        return vals[name]

    def const(array, etype=None):
        return w.const(np.asarray(array), etype)

    def out(node, k=0):
        name = node.output[k]
        shape, etype = shapes[name]
        return (shape, etype, name)

    def emit(node, kind, version, data, inputs, nouts=1, extra_outs=None):
        outs = extra_outs or [out(node, k) for k in range(nouts)]
        res = w.add(kind, version, data, inputs, outs, node.output[0] if nouts == 1 else node.name or node.output[0])
        for k, v in enumerate(res):
            vals[node.output[k]] = v
        return res

    def i64(xs):
        return const(np.asarray(xs, np.int64))

    # identical nodes on identical inputs (PLaMo gathers the RoPE tables once for q and once for k) become one
    seen, rename, kept = {}, {}, []
    for n in g.node:
        n.input[:] = [rename.get(i, i) for i in n.input]
        key = (n.op_type, n.domain, tuple(n.input), tuple(a.SerializeToString() for a in n.attribute))
        if key in seen and n.op_type != "Constant":
            rename.update(zip(n.output, seen[key].output))
            continue
        seen[key] = n
        kept.append(n)
    outputs = {o.name for o in g.output}
    if any(o in rename for o in outputs):
        raise NotImplementedError("a graph output duplicates another tensor")
    del g.node[:]
    g.node.extend(kept)

    # Sigmoid(x) * x -> Swish(x), as the frontend does
    producers = {o: n for n in g.node for o in n.output}
    swish = {}
    for n in g.node:
        if n.op_type == "Mul":
            for a, b in ((0, 1), (1, 0)):
                p = producers.get(n.input[a])
                if p is not None and p.op_type == "Sigmoid" and p.input[0] == n.input[b]:
                    swish[n.output[0]] = n.input[b]
    aliases = {}

    def broadcast_shape(param_shape, axis, rank):
        """Shape that broadcasts a per-axis scale or zero point (1-D, length param_shape[0]) along `axis`; one already of
        the tensor's rank is kept."""
        if not param_shape:
            return ()
        if len(param_shape) == rank:
            return tuple(param_shape)
        s = [1] * rank
        s[axis % rank] = param_shape[0]
        return tuple(s)

    def dequantize(node, a, ins):
        x = ins[0]
        xshape, xtype = shapes[x] if x in shapes else (None, None)
        if x in packed:
            etype, dims, _ = packed[x]
            xshape = list(dims)
        elif x in consts:
            xshape = list(consts[x].shape)
        rank = len(xshape)
        axis = a.get("axis", 1)
        scale = consts[ins[1]]
        zp = consts[ins[2]] if len(ins) > 2 and ins[2] and ins[2] in consts else None
        cv = w.add("Convert", "opset1", dict(destination_type="f32"), [value(x)], [(xshape, 1, None)])[0]
        block = a.get("block_size", 0)
        if block and block == xshape[axis % rank] and scale.ndim == rank:
            block = 0  # one block along the axis: per-column, the form the compiler keeps packed
        if block:  # blocked (opset 21): split `axis` into (blocks, block) and broadcast the parameters over the block
            ax = axis % rank
            split = xshape[:ax] + [xshape[ax] // block, block] + xshape[ax + 1:]

            def blocked(p):
                return p.reshape(list(p.shape[:ax + 1]) + [1] + list(p.shape[ax + 1:]))

            cv = w.add("Reshape", "opset1", dict(special_zero="false"), [cv, const(np.asarray(split, np.int64))],
                       [(split, 1, None)])[0]
            scale = blocked(scale)
            zp = None if zp is None else blocked(zp)
            full, rank = xshape, rank + 1
            xshape = split
        if zp is not None:  # the frontend subtracts a given zero point even when it is 0, in its own type
            zc = const(zp.reshape(broadcast_shape(list(zp.shape), axis, rank)))
            zc = w.add("Convert", "opset1", dict(destination_type="f32"), [zc], [(zc.shape, 1, None)])[0]
            cv = w.add("Subtract", "opset1", dict(auto_broadcast="numpy"), [cv, zc], [(xshape, 1, None)])[0]
        sc = const(scale.astype(np.float32).reshape(broadcast_shape(list(scale.shape), axis, rank)))
        if block:
            res = w.add("Multiply", "opset1", dict(auto_broadcast="numpy"), [cv, sc], [(xshape, 1, None)])[0]
            res = w.add("Reshape", "opset1", dict(special_zero="false"), [res, const(np.asarray(full, np.int64))],
                        [(full, 1, node.output[0])], node.output[0])[0]
        else:
            res = w.add("Multiply", "opset1", dict(auto_broadcast="numpy"), [cv, sc], [(xshape, 1, node.output[0])],
                        node.output[0])[0]
        vals[node.output[0]] = res

    def quantize(node, a, ins):
        x = ins[0]
        xshape = shapes[x][0]
        rank = len(xshape)
        axis = a.get("axis", 1)
        scale = consts[ins[1]].astype(np.float64)
        zp = consts[ins[2]] if len(ins) > 2 and ins[2] else np.uint8(0)
        etype = NP_TO_ONNX[np.asarray(zp).dtype]
        qmin, qmax = (0, 255) if etype == 2 else (-128, 127)
        zpf = np.asarray(zp).astype(np.float64)
        bshape = broadcast_shape(list(scale.shape), axis, rank) if scale.ndim else ()
        il = const(((qmin - zpf) * scale).astype(np.float32).reshape(bshape))
        ih = const(((qmax - zpf) * scale).astype(np.float32).reshape(bshape))
        ol, oh = const(np.float32(qmin)), const(np.float32(qmax))
        fq = w.add("FakeQuantize", "opset1", dict(levels=256, auto_broadcast="numpy"), [value(x), il, ih, ol, oh],
                   [(xshape, 1, None)])[0]
        res = w.add("Convert", "opset1", dict(destination_type=TYPES[etype][0]), [fq],
                    [(xshape, etype, node.output[0])], node.output[0])[0]
        vals[node.output[0]] = res

    def conv(node, a, ins):
        wshape = list(shapes[ins[1]][0]) if ins[1] in shapes else list(consts[ins[1]].shape)
        k = len(wshape) - 2
        pads = a.get("pads", [0] * 2 * k)
        data = dict(strides=",".join(map(str, a.get("strides", [1] * k))),
                    dilations=",".join(map(str, a.get("dilations", [1] * k))),
                    pads_begin=",".join(map(str, pads[:k])), pads_end=",".join(map(str, pads[k:])), auto_pad="explicit")
        group = a.get("group", 1)
        oshape, otype = shapes[node.output[0]]
        has_bias = len(ins) > 2 and ins[2]
        name = node.output[0] + ("/conv" if has_bias else "")
        names = None if has_bias else node.output[0]
        if group == 1:
            c = w.add("Convolution", "opset1", data, [value(ins[0]), value(ins[1])], [(oshape, otype, names)], name)[0]
        else:
            gw = [group, wshape[0] // group] + wshape[1:]
            r = w.add("Reshape", "opset1", dict(special_zero="false"), [value(ins[1]), i64(gw)], [(gw, 1, None)])[0]
            c = w.add("GroupConvolution", "opset1", data, [value(ins[0]), r], [(oshape, otype, names)], name)[0]
        if has_bias:
            b = consts[ins[2]] if ins[2] in consts else None
            bshape = [1, wshape[0]] + [1] * k
            bias = const(b.reshape(bshape)) if b is not None else w.add(
                "Reshape", "opset1", dict(special_zero="false"), [value(ins[2]), i64(bshape)], [(bshape, 1, None)])[0]
            c = w.add("Add", "opset1", dict(auto_broadcast="numpy"), [c, bias], [(oshape, otype, node.output[0])],
                      node.output[0])[0]
        vals[node.output[0]] = c

    for node in g.node:
        node.input[:] = [aliases.get(n, n) for n in node.input]
        a = attrs_of(node)
        op = node.op_type
        ins = [n for n in node.input]
        if op == "Identity":
            aliases[node.output[0]] = ins[0]
            if ins[0] in consts:
                consts[node.output[0]] = consts[ins[0]]
            continue
        if op == "Constant":
            consts[node.output[0]] = numpy_helper.to_array(a["value"]) if "value" in a else np.asarray(
                a.get("value_float", a.get("value_int")))
            continue
        if all((not n) or n in consts for n in ins) and op not in ("DequantizeLinear", "Cast"):
            consts.update(fold(node, consts, opset))
            continue
        if node.output[0] in swish:
            emit(node, "Swish", "opset4", {}, [value(swish[node.output[0]])])
            continue
        if op in ELEMENTWISE:
            data = dict(auto_broadcast="numpy")
            if op == "Div":
                data["m_pythondiv"] = "true"
            emit(node, ELEMENTWISE[op], "opset1", data, [value(n) for n in ins])
        elif op in UNARY:
            emit(node, UNARY[op], "opset1", {}, [value(ins[0])])
        elif op == "Neg":
            xshape, xtype = shapes[ins[0]]
            emit(node, "Multiply", "opset1", dict(auto_broadcast="numpy"),  # -1 of the input's type (fp16 for fp16)
                 [value(ins[0]), const(np.full([1] * len(xshape), -1, TYPES[xtype][2]))])
        elif op == "MatMul":
            flags, srcs = [], []
            for n in ins:
                p = producers.get(n)
                perm = attrs_of(p).get("perm") if p is not None and p.op_type == "Transpose" else None
                swaps = perm is not None and len(perm) >= 2 and list(perm) == list(range(len(perm) - 2)) + [
                    len(perm) - 1, len(perm) - 2]
                flags.append("true" if swaps else "false")
                srcs.append(value(aliases.get(p.input[0], p.input[0]) if swaps else n))
            emit(node, "MatMul", "opset1", dict(transpose_a=flags[0], transpose_b=flags[1]), srcs)
        elif op == "Cast":
            emit(node, "Convert", "opset1", dict(destination_type=TYPES[a["to"]][0]), [value(ins[0])])
        elif op == "ReduceMean":
            axes = a.get("axes") if "axes" in a else (consts[ins[1]].tolist() if len(ins) > 1 and ins[1] else None)
            if axes is None:
                axes = list(range(len(shapes[ins[0]][0])))
            emit(node, "ReduceMean", "opset1", dict(keep_dims="true" if a.get("keepdims", 1) else "false"),
                 [value(ins[0]), i64(axes)])
        elif op == "Softmax":
            emit(node, "SoftMax", "opset8", dict(axis=a.get("axis", -1)), [value(ins[0])])
        elif op == "Transpose":
            perm = a.get("perm", list(reversed(range(len(shapes[ins[0]][0])))))
            emit(node, "Transpose", "opset1", {}, [value(ins[0]), i64(perm)])
        elif op == "Reshape":
            emit(node, "Reshape", "opset1", dict(special_zero="false" if a.get("allowzero", 0) else "true"),
                 [value(ins[0]), i64(consts[ins[1]])])
        elif op in ("Unsqueeze", "Squeeze"):
            axes = a["axes"] if "axes" in a else (consts[ins[1]] if len(ins) > 1 and ins[1] else None)
            data_in = [value(ins[0])] + ([i64(axes)] if axes is not None else [])
            emit(node, op, "opset1", {}, data_in)
        elif op == "Concat":
            emit(node, "Concat", "opset1", dict(axis=a["axis"]), [value(n) for n in ins])
        elif op == "Gather":
            emit(node, "Gather", "opset8", dict(batch_dims=0), [value(ins[0]), value(ins[1]),
                                                               const(np.int64(a.get("axis", 0)))])
        elif op == "Slice":
            starts, ends = consts[ins[1]], consts[ins[2]]
            axes = consts[ins[3]] if len(ins) > 3 and ins[3] else np.arange(len(starts))
            steps = consts[ins[4]] if len(ins) > 4 and ins[4] else np.ones(len(starts), np.int64)
            emit(node, "Slice", "opset8", {}, [value(ins[0]), i64(starts), i64(ends), i64(steps), i64(axes)])
        elif op == "TopK":
            emit(node, "TopK", "opset3", dict(axis=a.get("axis", -1), mode="max" if a.get("largest", 1) else "min",
                                              sort="value", index_element_type=TYPES[shapes[node.output[1]][1]][0]),
                 [value(ins[0]), const(np.int64(consts[ins[1]].reshape(-1)[0]))], 2)
        elif op == "Split":
            axis = a.get("axis", 0)
            split = a.get("split") if "split" in a else (consts[ins[1]].tolist() if len(ins) > 1 and ins[1] else None)
            n = len(node.output)
            if split is None:
                emit(node, "Split", "opset1", dict(num_splits=n), [value(ins[0]), const(np.int64(axis))], n)
            else:
                emit(node, "VariadicSplit", "opset1", {}, [value(ins[0]), const(np.int64(axis)), i64(split)], n)
        elif op == "DequantizeLinear":
            dequantize(node, a, ins)
        elif op == "QuantizeLinear":
            quantize(node, a, ins)
        elif op == "Conv":
            conv(node, a, ins)
        elif op == "Clip":
            lo = float(consts[ins[1]]) if len(ins) > 1 and ins[1] else float(a.get("min", -3.4e38))
            hi = float(consts[ins[2]]) if len(ins) > 2 and ins[2] else float(a.get("max", 3.4e38))
            emit(node, "Clamp", "opset1", dict(min=lo, max=hi), [value(ins[0])])
        else:
            raise NotImplementedError("ONNX %s is not written to OpenVINO IR here" % op)

    io_in = [(i.name, ip or shapes[i.name][1], shapes[i.name][0]) for i in g.input if i.name not in init_names]
    io_out = []
    for o in g.output:
        name = aliases.get(o.name, o.name)
        v = vals[name]
        if op_ and op_ != v.etype:
            v = w.add("Convert", "opset1", dict(destination_type=TYPES[op_][0]), [v], [(v.shape, op_, None)])[0]
        # the producing port carries the output's name, and the layer is named after it (the driver reports outputs
        # by the producing layer's name; an Identity before the output would otherwise leave the inner name)
        layer = w.layers[v.layer]
        layer["outputs"] = [(p, s, t, o.name if p == v.port else nm) for p, s, t, nm in layer["outputs"]]
        if len(layer["outputs"]) == 1:
            layer["name"] = o.name
        w.add("Result", "opset1", {}, [v], [], o.name + "/sink_port_0", extra=' output_names="%s"' % esc(o.name))
        io_out.append((o.name, v.etype, v.shape))
    rt = {"is_new_api": "true", "use_indices_for_io_metadata": "true"}
    return w.xml(rt), b"".join(w.weights), (io_in, io_out)


def build_flags(io, platform="5020", turbo=False, extra=""):
    """The compile flags OpenVINO's NPU plugin passes the driver (arguments by index, legacy precision names)."""
    ins, outs = io

    def part(key, items, what):
        return '%s="%s"' % (key, " ".join("%d:%s" % (k, what(t, s)) for k, (_, t, s) in enumerate(items)))

    prec = lambda t, s: TYPES[t][1]  # noqa: E731
    lay = lambda t, s: LEGACY_LAYOUT.get(len(s), "BLOCKED")  # noqa: E731
    cfg = 'NPU_MAX_TILES="1" NPU_STEPPING="1" NPU_BATCH_MODE="COMPILER" NPU_PLATFORM="%s"' % platform
    if turbo:
        cfg += ' NPU_TURBO="YES"'
    return " ".join([part("--inputs_precisions", ins, prec), part("--inputs_layouts", ins, lay),
                     part("--outputs_precisions", outs, prec), part("--outputs_layouts", outs, lay),
                     "--config " + cfg + (" " + extra if extra else "")])
