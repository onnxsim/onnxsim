"""Run the lowered IR (lower.py) in tinygrad: the bit-exact reference for the device program (metis.py)."""
import numpy as np
from tinygrad import Tensor, dtypes

from lower import MIR
import nn
from nn import out_cast, resize_int, rf18, rf18_np, round_clip_i8


def _input(ir: MIR, img: Tensor) -> Tensor:
    """(N, H, W, C) int8 NHWC -> NCHW int32 as stored on the device (stem: the unpacked tensor)."""
    x = ir.ops[0].a
    t = ir.t[ir.ops[0].name]
    v = img.cast(dtypes.int32).permute(0, 3, 1, 2)
    n, c, h, w = v.shape
    if x["layout"] == "stem":
        o = x["off"]
        v = v.pad(((0, 0), (0, 3 - c), (o, x["rows"] - o - h), (o, x["cols"] - o - w)))
        ind = np.full((1, 1, x["rows"], x["cols"]), x["c0"], np.int32)
        if x["border"]:
            ind[..., :2, :] = 127
            ind[..., :, :2] = 127
        return v.cat(Tensor(ind).expand(n, 1, x["rows"], x["cols"]), dim=1)
    return v.pad(((0, 0), (0, t.c - c), (0, 0), (0, 0))) if t.c > c else v


def _conv(op, acts):
    a = op.a
    x = acts[op.srcs[0]].cast(dtypes.int32)
    if a["pad"]:
        x = x.pad(((0, 0), (0, 0), (a["pad"],) * 2, (a["pad"],) * 2), value=a["pad_val"])
    acc = x.conv2d(Tensor(a["w"].astype(np.int32)), stride=a["stride"], groups=a.get("groups", 1))
    co = a["w"].shape[0]
    if a["stem"]:
        acc = acc[:, :, :a["stem"]["oh"], :a["stem"]["ow"]]
    if op.kind == "convres":
        k = a["kparts"].sum(0).astype(np.int32).reshape(1, co, 1, 1)
        acc = acc + Tensor(k) * acts[op.srcs[1]].cast(dtypes.int32)
    if a["rows"] is not None:
        acc = acc - Tensor((128 * a["rows"]).astype(np.int32).reshape(1, co, 1, 1))
    v = rf18(rf18(acc.cast(dtypes.float32)) * Tensor(rf18_np(a["m"]).reshape(1, co, 1, 1)))
    if a["b"] is not None:
        v = rf18(v + Tensor(rf18_np(a["b"]).reshape(1, co, 1, 1)))
    if a["relu"]:
        v = v.relu()
    if a.get("clip_hi") is not None:
        v = v.minimum(float(rf18_np(np.float32(a["clip_hi"]))))
    if a.get("lut") is not None:
        v = a["lut"].apply(v)
    return out_cast(v, a["out"])


def _convT(op, acts):
    a = op.a
    k = a["stride"]
    acc = acts[op.srcs[0]].cast(dtypes.int32).conv_transpose2d(
        Tensor(a["w"].transpose(1, 0, 2, 3).astype(np.int32)), stride=k)
    co = a["w"].shape[0]
    h, w = acc.shape[2] // k, acc.shape[3] // k
    v = rf18(rf18(acc.cast(dtypes.float32)) * Tensor(rf18_np(a["m"]).reshape(1, co, 1, 1)))
    v = rf18(v + Tensor(np.tile(rf18_np(a["b"]), (1, h, w))[None]))  # bias per output phase
    if a["relu"]:
        v = v.relu()
    if a.get("clip_hi") is not None:
        v = v.minimum(float(rf18_np(np.float32(a["clip_hi"]))))
    if a.get("lut") is not None:
        v = a["lut"].apply(v)
    return out_cast(v, a["out"])


def run(ir: MIR, img: Tensor, keep=False):
    """img: (N, H, W, C) int8 NHWC. Returns the output with its real channels (gap: (N, C) float32; else NHWC),
    or every stored activation (NCHW, stored values) with keep."""
    acts = {}
    for op in ir.ops:
        if op.kind == "input":
            y = _input(ir, img)
        elif op.kind in ("conv", "convres"):
            y = _conv(op, acts)
        elif op.kind == "convT":
            y = _convT(op, acts)
        elif op.kind == "add":
            v = rf18(acts[op.srcs[0]].cast(dtypes.float32) + acts[op.srcs[1]].cast(dtypes.float32))
            y = round_clip_i8(v.relu() if op.a["relu"] else v)
        elif op.kind == "maxpool":
            x = acts[op.srcs[0]].cast(dtypes.int32)
            if op.a["p"]:
                x = x.pad(((0, 0), (0, 0), (op.a["p"],) * 2, (op.a["p"],) * 2), value=-128)
            y = x.max_pool2d(kernel_size=(op.a["k"], op.a["k"]), stride=op.a["s"]).cast(dtypes.int8)
        elif op.kind == "concat":
            y = acts[op.srcs[0]].cat(*[acts[q] for q in op.srcs[1:]], dim=1)
        elif op.kind == "upsample":
            x = acts[op.srcs[0]]
            n, c, h, w = x.shape
            f = op.a["scale"]
            y = x.reshape(n, c, h, 1, w, 1).expand(n, c, h, f, w, f).reshape(n, c, h * f, w * f)
        elif op.kind == "gap":
            s = acts[op.srcs[0]].cast(dtypes.int32).sum(axis=(2, 3))
            y = rf18(rf18(s.cast(dtypes.float32)) * float(rf18_np(1.0 / op.a["area"])))
            if op.a["out"] == "int8":  # device: max(avg, avg) then the chain [add 128] [mul scale]
                if op.a["in_off"]:
                    y = rf18(y + 128.0)
                y = round_clip_i8(rf18(y * float(rf18_np(np.float32(op.a["scale"]))))).reshape(*y.shape, 1, 1)
        elif op.kind == "dilate":
            x = acts[op.srcs[0]]
            n, c, h, w = x.shape
            st, lo, hi, f = op.a["s"], op.a["lo"], op.a["hi"], op.a["fill"]
            z = x.reshape(n, c, h, 1, w, 1).pad(((0, 0), (0, 0), (0, 0), (0, st - 1), (0, 0), (0, st - 1)), value=f)
            z = z.reshape(n, c, h * st, w * st)[:, :, :(h - 1) * st + 1, :(w - 1) * st + 1]
            y = z.pad(((0, 0), (0, 0), (lo, hi), (lo, hi)), value=f)
        elif op.kind == "attn":
            a = op.a
            y = Tensor(nn.attention_np(*[acts[s].numpy() for s in op.srcs], a["heads"], a["scale"], a["out_scale"],
                                       a["exp_l"]))
        elif op.kind == "edgepad":
            y = nn.edge_pad1(acts[op.srcs[0]].cast(dtypes.int32)).cast(dtypes.int8)
        elif op.kind == "rsup":
            y = nn.resize_up_padded(acts[op.srcs[0]], op.a["s"])
        elif op.kind == "resize":
            y = resize_int(acts[op.srcs[0]], op.a["out_hw"], op.a["align"])
        elif op.kind == "slice":
            y = acts[op.srcs[0]]
        elif op.kind == "mul":
            v = rf18(acts[op.srcs[0]].cast(dtypes.float32) * acts[op.srcs[1]].cast(dtypes.float32))
            y = round_clip_i8(rf18(v * float(rf18_np(np.float32(op.a["scale"])))))
        else:
            raise ValueError(op.kind)
        acts[op.name] = y.realize()
    if keep:
        return acts
    res = []
    for name in ir.outputs:
        out = acts[name]
        idx = Tensor(ir.t[name].cmap.astype(np.int32))
        if out.ndim == 4:
            out = out.permute(0, 2, 3, 1)  # graph outputs are never offset-stored
        res.append(out.gather(-1, idx.reshape(*([1] * (out.ndim - 1)), -1).expand(*out.shape[:-1], -1)))
    return res[0] if len(res) == 1 else res
