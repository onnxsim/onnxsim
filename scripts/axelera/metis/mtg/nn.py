"""Metis int8 layers for tinygrad: write a CNN with these, run it in tinygrad, trace it, and compile it for the
Metis (lower.py -> metis.py).

Every layer computes what the Metis computes, in tinygrad. Activations are NCHW int8 tensors, or uint8 (0..255)
after a relu: the Metis stores those as v - 128 in int8, so the clip at -128 is the relu (see lower.py). A conv accumulates in int32; its epilogue is
    v = rf18(acc); v = rf18(v * rf18(m)); v = rf18(v + rf18(b)); [relu]; -> round-half-even, clip int8 (or float16)
where rf18 rounds a float32 to 10 mantissa bits, ties to even (the DPU's float18).

    class Net:
        def __init__(self): self.c1 = QConv2d(w, m, b, stride=2, padding=1, relu=True); ...
        def __call__(self, x): return self.pool(self.fc(self.c1(x)))
    g = trace(Net(), (3, 224, 224))         # -> Graph
    calibrate(g, images)                    # random-weight models: set every m (and b) from data
    logits = g.run(Tensor(img_nchw_int8))   # == Net()(...) in tinygrad

Called with a Sym (inside trace) a layer records a node instead of computing.
"""
from dataclasses import dataclass, field

import numpy as np
from tinygrad import Tensor, dtypes


# ----------------------------------------------------------------------------- arithmetic
def rf18(x: Tensor) -> Tensor:
    u = x.cast(dtypes.float32).bitcast(dtypes.uint32)
    u = (u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000
    return u.bitcast(dtypes.float32)


def rf18_np(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0xFFF + ((u >> 13) & 1)) & ~np.uint64(0x1FFF)
    return u.astype(np.uint32).view(np.float32)


def round_clip_i8(v: Tensor) -> Tensor:
    return v.round().clip(-128, 127).cast(dtypes.int8)


def round_clip_u8(v: Tensor) -> Tensor:
    return v.round().clip(0, 255).cast(dtypes.uint8)


def out_cast(v: Tensor, out: str) -> Tensor:
    if out == "float16":
        return v.cast(dtypes.float16)
    return round_clip_u8(v) if out == "uint8" else round_clip_i8(v)


class LUT:
    """The DPU's 16-bin piecewise-linear activation: bin = number of delimiters <= x, y = rf18(rf18(s[bin] * x) +
    o[bin]), and y = 0 past the last delimiter (matches the SDK emulator's apply_lut bit for bit)."""

    BIG = 1e30

    def __init__(self, delims, slopes, offsets):
        self.d, self.s, self.o = (rf18_np(np.asarray(v, np.float32)) for v in (delims, slopes, offsets))
        assert self.d.shape == self.s.shape == self.o.shape == (16,) and np.all(np.diff(self.d) >= 0)

    @classmethod
    def fit(cls, fn, lo, hi):
        """fit fn (on the conv's output units) with 14 equal segments on [lo, hi] and a linear tail each side"""
        t = np.linspace(lo, hi, 15)
        step = t[1] - t[0]
        xs = np.concatenate([[lo - step], t, [hi + step]])
        ys = np.array([fn(x) for x in xs])
        sl = np.diff(ys) / np.diff(xs)            # 16 segments: tail, 14 inner, tail
        off = ys[:-1] - sl * xs[:-1]
        return cls(np.concatenate([t, [cls.BIG]]), sl, off)

    def table(self):
        """packed PWORD for cdc.lut"""
        p = np.zeros(64, np.float32)
        p[:16], p[16:32], p[32:48] = self.d, self.s, self.o
        return p

    def apply(self, v: Tensor) -> Tensor:
        out = v.zeros_like()
        for k in range(16):
            m = v < float(self.d[k])
            if k:
                m = m & (v >= float(self.d[k - 1]))
            if self.s[k] == 0:  # tinygrad folds v * 0 to an untyped constant, which cannot be bitcast
                y = Tensor.full(v.shape, float(rf18_np(self.o[k])), dtype=dtypes.float32)
            else:
                y = rf18(rf18(v * float(self.s[k])) + float(self.o[k]))
            out = m.where(y, out)
        return out

    def apply_np(self, v):
        b = np.searchsorted(self.d, v, side="right")
        bi = np.minimum(b, 15)
        y = rf18_np(rf18_np(self.s[bi] * v) + self.o[bi])
        return np.where(b < 16, y, 0).astype(np.float32)


def silu(x):
    return x / (1 + np.exp(-x))


def hswish(x):
    return x * np.clip(x + 3, 0, 6) / 6


ACTS = dict(silu=silu, hardswish=hswish, sigmoid=lambda x: 1 / (1 + np.exp(-x)),
            hsigmoid=lambda x: np.clip(x + 3, 0, 6) / 6, leaky=lambda x: np.where(x > 0, x, 0.1 * x))


# ----------------------------------------------------------------------------- tracing
@dataclass
class Sym:
    name: str
    c: int
    h: int
    w: int
    dtype: str = "int8"


@dataclass
class Node:
    kind: str  # input conv add maxpool gap
    name: str
    srcs: list
    layer: object
    shape: tuple  # (C, H, W)
    dtype: str


@dataclass
class Graph:
    nodes: list = field(default_factory=list)
    outputs: list = field(default_factory=list)

    @property
    def output(self):
        assert len(self.outputs) == 1, "graph has several outputs"
        return self.outputs[0]

    def node(self, name):
        return next(n for n in self.nodes if n.name == name)

    def consumers(self, name):
        return [n for n in self.nodes if name in n.srcs]

    def run(self, x: Tensor, keep=False, upto=None):
        """x: NCHW int8 (N, C, H, W). Returns the output (or every activation with keep)."""
        acts = {}
        for n in self.nodes:
            if n.kind == "input":
                acts[n.name] = x
            else:
                acts[n.name] = n.layer.forward(*[acts[s] for s in n.srcs]).realize()
            if n.name == upto:
                break
        if keep:
            return acts
        return acts[self.outputs[0]] if len(self.outputs) == 1 else [acts[o] for o in self.outputs]


_TRACE = []


def trace(model, in_shape) -> Graph:
    """in_shape (C, H, W): record model(x) as a Graph."""
    g = Graph()
    g.nodes.append(Node("input", "x", [], None, tuple(in_shape), "int8"))
    _TRACE.append(g)
    try:
        out = model(Sym("x", *in_shape))
    finally:
        _TRACE.pop()
    g.outputs = [o.name for o in out] if isinstance(out, (tuple, list)) else [out.name]
    names = [n.name for n in g.nodes]
    assert len(set(names)) == len(names), "duplicate layer names"
    return g


class Layer:
    kind = ""
    _count = {}

    def __init__(self, name=None):
        if name is None:
            Layer._count[self.kind] = Layer._count.get(self.kind, 0) + 1
            name = f"{self.kind}{Layer._count[self.kind]}"
        self.name = name

    def __call__(self, *xs):
        if isinstance(xs[0], Sym):
            g = _TRACE[-1]
            c, h, w, dt = self.out_shape(*xs)
            name = self.name
            if any(n.name == name for n in g.nodes):  # a layer object called twice
                name = f"{name}_{sum(n.layer is self for n in g.nodes)}"
            g.nodes.append(Node(self.kind, name, [x.name for x in xs], self, (c, h, w), dt))
            return Sym(name, c, h, w, dt)
        return self.forward(*xs)


# ----------------------------------------------------------------------------- layers
class QConv2d(Layer):
    """int8/uint8 conv (groups=1 or depthwise), int32 accumulation, per-output-channel scale m and bias b (float32),
    then an activation: relu [+ clip at clip_hi] (output uint8), or a LUT (output int8), or none. out="float16"
    keeps more precision for a residual branch."""
    kind = "conv"

    def __init__(self, w, m=None, b=None, stride=1, padding=0, relu=False, clip_hi=None, lut=None, groups=1,
                 out="int8", name=None, act=None):
        super().__init__(name)
        self.w = np.asarray(w, np.int8)  # (Co, Ci/groups, kh, kw)
        co = self.w.shape[0]
        self.m = None if m is None else np.asarray(m, np.float32).reshape(co)
        self.b = None if b is None else np.asarray(b, np.float32).reshape(co)
        self.stride, self.padding, self.groups, self.out = stride, padding, groups, out
        self.relu, self.clip_hi, self.lut = relu, clip_hi, lut
        self.act = act  # for calibrate: "relu6" (sets clip_hi) or "silu" (sets lut)
        if act in ("relu6", "relu"):
            self.relu = True
        assert co % groups == 0, "groups must divide the output channels"
        assert not (lut is not None and relu)

    def out_shape(self, x):
        co, ci, kh, kw = self.w.shape
        assert ci * self.groups == x.c, f"{self.name}: {ci * self.groups} input channels, got {x.c}"
        oh = (x.h + 2 * self.padding - kh) // self.stride + 1
        ow = (x.w + 2 * self.padding - kw) // self.stride + 1
        return co, oh, ow, self._out()

    def _out(self):
        return "uint8" if self.relu and self.out == "int8" else self.out

    def acc(self, x: Tensor) -> Tensor:
        x = x.cast(dtypes.int32)
        if self.padding:
            x = x.pad(((0, 0), (0, 0), (self.padding,) * 2, (self.padding,) * 2))
        return x.conv2d(Tensor(self.w.astype(np.int32)), stride=self.stride, groups=self.groups)

    def forward(self, x):
        c = self.w.shape[0]
        v = rf18(self.acc(x).cast(dtypes.float32))
        v = rf18(v * Tensor(rf18_np(self.m).reshape(1, c, 1, 1)))
        v = rf18(v + Tensor(rf18_np(self.b).reshape(1, c, 1, 1)))
        if self.relu:
            v = v.relu()
        if self.clip_hi is not None:
            v = v.minimum(float(rf18_np(np.float32(self.clip_hi))))
        if self.lut is not None:
            v = self.lut.apply(v)
        return out_cast(v, self._out())


class QConvTranspose2d(QConv2d):
    """transposed conv: w is (Ci, Co, k, k), any stride / padding / output_padding. kernel == stride without padding
    runs as k^2 phase convs on the device; anything else as a zero-inserted input + a regular conv. Same epilogue
    as QConv2d."""
    kind = "convT"

    def __init__(self, w, m=None, b=None, stride=2, padding=0, output_padding=0, **kw):
        w = np.asarray(w, np.int8)
        super().__init__(w.transpose(1, 0, 2, 3), m, b, stride=stride, padding=padding, **kw)  # self.w: (Co, Ci, k, k)
        self.output_padding = output_padding

    def out_shape(self, x):
        co, ci, k, _ = self.w.shape
        assert ci == x.c
        f = lambda n: (n - 1) * self.stride - 2 * self.padding + k + self.output_padding
        return co, f(x.h), f(x.w), self._out()

    def acc(self, x: Tensor) -> Tensor:
        return x.cast(dtypes.int32).conv_transpose2d(Tensor(self.w.transpose(1, 0, 2, 3).astype(np.int32)),
                                                     stride=self.stride, padding=self.padding,
                                                     output_padding=self.output_padding)


def resize_matrix_int8(n, m, align_corners):
    """(n, m) int8 blend matrix of the SDK's bilinear_resize (axten/ops/vision/bilinear_resize.py): in @ W / 127"""
    w = np.zeros((n, m), np.float64)
    for i in range(m):
        if align_corners:
            src = i * (n - 1) / (m - 1) if m > 1 else 0.0
        else:
            src = max((i + 0.5) * n / m - 0.5, 0.0)
        k = int(np.floor(src))
        frac = src - k
        w[k, i] += 1.0 - frac
        w[min(k + 1, n - 1), i] += frac
    return np.clip(np.rint(w * 127.0), -127, 127).astype(np.int8)


def resize_int(x: Tensor, out_hw, align_corners) -> Tensor:
    """NCHW int8 -> resized int8, the SDK op's two passes: W then H, each int8 matmul -> rf18(acc * 1/127) -> int8"""
    n, c, h, w = x.shape
    oh, ow = out_hw
    k = float(rf18_np(np.float32(1 / 127.0)))
    mw = Tensor(resize_matrix_int8(w, ow, align_corners).astype(np.int32))
    mh = Tensor(resize_matrix_int8(h, oh, align_corners).astype(np.int32))
    y = round_clip_i8(rf18(rf18((x.cast(dtypes.int32) @ mw).cast(dtypes.float32)) * k))  # (n, c, h, ow)
    y = y.cast(dtypes.int32).permute(0, 1, 3, 2) @ mh  # (n, c, ow, oh)
    return round_clip_i8(rf18(rf18(y.cast(dtypes.float32)) * k)).permute(0, 1, 3, 2)


class Resize(Layer):
    """bilinear resize to (out_h, out_w), any ratio (the SDK's bilinear_resize: int8 blend matrices, two passes)"""
    kind = "resize"

    def __init__(self, out_hw, align_corners=False, name=None):
        super().__init__(name)
        self.out_hw, self.align = tuple(out_hw), align_corners

    def out_shape(self, x):
        return x.c, self.out_hw[0], self.out_hw[1], "int8"

    def forward(self, x):
        return resize_int(x, self.out_hw, self.align)


class QAdd(Layer):
    """residual add: round_clip(rf18(a + b)) [relu -> uint8]; a, b int8/uint8/float16 on the same scale."""
    kind = "add"

    def __init__(self, relu=False, name=None):
        super().__init__(name)
        self.relu = relu

    def out_shape(self, a, b):
        assert (a.c, a.h, a.w) == (b.c, b.h, b.w), f"{self.name}: shapes differ"
        return a.c, a.h, a.w, "uint8" if self.relu else "int8"

    def forward(self, a, b):
        v = rf18(a.cast(dtypes.float32) + b.cast(dtypes.float32))
        return round_clip_u8(v) if self.relu else round_clip_i8(v)


class MaxPool2d(Layer):
    kind = "maxpool"

    def __init__(self, kernel=3, stride=2, padding=0, name=None):
        super().__init__(name)
        self.k, self.s, self.p = kernel, stride, padding

    def out_shape(self, x):
        return (x.c, (x.h + 2 * self.p - self.k) // self.s + 1, (x.w + 2 * self.p - self.k) // self.s + 1, x.dtype)

    def forward(self, x):
        dt = x.dtype
        x = x.cast(dtypes.int32)
        if self.p:
            x = x.pad(((0, 0), (0, 0), (self.p,) * 2, (self.p,) * 2), value=-128)
        return x.max_pool2d(kernel_size=(self.k, self.k), stride=self.s).cast(dt)


class Concat(Layer):
    """channel concat (same spatial size, same dtype)"""
    kind = "concat"

    def out_shape(self, *xs):
        assert len({(x.h, x.w, x.dtype) for x in xs}) == 1, f"{self.name}: shapes/dtypes differ"
        return sum(x.c for x in xs), xs[0].h, xs[0].w, xs[0].dtype

    def forward(self, *xs):
        return xs[0].cat(*xs[1:], dim=1)


class Upsample(Layer):
    """nearest-neighbour upsampling by an integer factor"""
    kind = "upsample"

    def __init__(self, scale=2, name=None):
        super().__init__(name)
        self.scale = scale

    def out_shape(self, x):
        return x.c, x.h * self.scale, x.w * self.scale, x.dtype

    def forward(self, x):
        n, c, h, w = x.shape
        f = self.scale
        return x.reshape(n, c, h, 1, w, 1).expand(n, c, h, f, w, f).reshape(n, c, h * f, w * f)


class GlobalAvgPool(Layer):
    """(N, C, H, W) -> float32 (N, C) [out="float32"]: the DWPU sums exactly, the DPU scales by rf18(1/area); or
    int8 (N, C, 1, 1) [out="int8"]: round_clip(rf18(rf18(sum) * rf18(scale / area))), a depthwise conv over the
    whole map on the MVM (feeds a Linear / SE block)."""
    kind = "gap"

    def __init__(self, out="float32", scale=None, name=None):
        super().__init__(name)
        self.out, self.scale = out, scale

    def out_shape(self, x):
        return x.c, 1, 1, self.out

    MAX_AREA = 256  # the whole-map depthwise conv holds one 64x64 IMC tile per tap: <= 1 MB per channel block

    @classmethod
    def pre_k(cls, h, w):
        """int8 output on an h x w map larger than MAX_AREA: AvgPool2d(k) to <= 16 x 16 first (k divides h and w)"""
        if h * w <= cls.MAX_AREA:
            return 1
        return next(k for k in range(2, h + 1) if h % k == 0 and w % k == 0 and (h // k) * (w // k) <= cls.MAX_AREA)

    def avg(self, x):
        area = x.shape[2] * x.shape[3]
        s = x.cast(dtypes.int32).sum(axis=(2, 3))
        return rf18(rf18(s.cast(dtypes.float32)) * float(rf18_np(1.0 / area)))

    def forward(self, x):
        if self.out == "float32":
            return self.avg(x)
        k = self.pre_k(x.shape[2], x.shape[3])
        if k > 1:  # large maps: an exact AvgPool2d(k) first (see pre_k)
            x = AvgPool2d(k, name="_").forward(x)
        area = x.shape[2] * x.shape[3]
        s = rf18(x.cast(dtypes.int32).sum(axis=(2, 3)).cast(dtypes.float32))
        return round_clip_i8(rf18(s * float(rf18_np(np.float32(self.scale / area))))).reshape(*s.shape, 1, 1)


class AvgPool2d(Layer):
    """k x k average (count_include_pad): round_clip(rf18(rf18(sum) * rf18(1 / k^2))); runs as a depthwise conv"""
    kind = "avgpool"

    def __init__(self, kernel=2, stride=None, padding=0, name=None):
        super().__init__(name)
        self.k, self.s, self.p = kernel, stride or kernel, padding

    def out_shape(self, x):
        return (x.c, (x.h + 2 * self.p - self.k) // self.s + 1, (x.w + 2 * self.p - self.k) // self.s + 1, x.dtype)

    def forward(self, x):
        dt = x.dtype
        x = x.cast(dtypes.int32)
        if self.p:
            x = x.pad(((0, 0), (0, 0), (self.p,) * 2, (self.p,) * 2))
        acc = x.conv2d(Tensor.ones(x.shape[1], 1, self.k, self.k, dtype=dtypes.int32), stride=self.s, groups=x.shape[1])
        v = rf18(rf18(acc.cast(dtypes.float32)) * float(rf18_np(np.float32(1.0 / (self.k * self.k)))))
        return round_clip_u8(v) if dt == dtypes.uint8 else round_clip_i8(v)


class Slice(Layer):
    """channels [start, end) (a channel split); free on the device: it reads the producer's buffer"""
    kind = "slice"

    def __init__(self, start, end, name=None):
        super().__init__(name)
        self.start, self.end = start, end

    def out_shape(self, x):
        assert 0 <= self.start < self.end <= x.c
        return self.end - self.start, x.h, x.w, x.dtype

    def forward(self, x):
        return x[:, self.start:self.end]


class QMul(Layer):
    """x * g, rescaled: round_clip(rf18(rf18(x * g) * rf18(scale))); g has x's shape or (N, C, 1, 1) (a per-channel
    gate, e.g. squeeze-excite)."""
    kind = "mul"

    def __init__(self, scale=None, name=None):
        super().__init__(name)
        self.scale = scale

    def out_shape(self, x, g):
        assert g.c == x.c and ((g.h, g.w) == (x.h, x.w) or (g.h, g.w) == (1, 1)), f"{self.name}: bad gate shape"
        return x.c, x.h, x.w, "int8"

    def prod(self, x, g):
        return rf18(x.cast(dtypes.float32) * g.cast(dtypes.float32))

    def forward(self, x, g):
        return round_clip_i8(rf18(self.prod(x, g) * float(rf18_np(np.float32(self.scale)))))


# ----------------------------------------------------------------------------- calibration
def residual_convs(g: Graph):
    """1x1 stride-1 convs whose only consumer is an add: the Metis fuses those adds into the conv when the
    conv's scale is 1/K for an integer K (see lower.fuse_residual)."""
    out = set()
    for n in g.nodes:
        if n.kind == "conv" and n.layer.w.shape[2:] == (1, 1) and n.layer.stride == 1:
            cons = g.consumers(n.name)
            if len(cons) == 1 and cons[0].kind == "add":
                out.add(n.name)
    return out


def calibrate(g: Graph, images, seed=0, target=64.0, pct=99.9, bias_std=6.0, res_kmax=127):
    """For every conv whose m is None: m = target / percentile(|acc|) per output channel on `images` (NCHW
    int8), b ~ round(N(0, bias_std)) if b is None. Residual-branch convs get m = 1/K, K <= res_kmax (so the
    add can be fused into the conv). For random-weight test models; real models bring their own m, b."""
    rng = np.random.default_rng(seed)
    res = residual_convs(g)
    acts = {}
    for n in g.nodes:
        if n.kind == "input":
            acts[n.name] = images
            continue
        lay = n.layer
        if n.kind in ("conv", "convT") and lay.m is None:
            acc = lay.acc(acts[n.srcs[0]]).numpy()
            p = np.percentile(np.abs(acc), pct, axis=(0, 2, 3))
            if (p > 0).any():  # dead channels (all-zero input, e.g. after a relu): a typical scale, not target / 1
                p[p == 0] = np.median(p[p > 0])
            m = (target / (p + 1.0)).astype(np.float32)
            if n.name in res and res_kmax:
                m = (1.0 / np.clip(np.round(1.0 / m.astype(np.float64)), 1, res_kmax)).astype(np.float32)
            lay.m = m
            if lay.b is None:
                lay.b = np.round(rng.normal(0, bias_std, len(m))).astype(np.float32)
            if lay.act == "relu6" and lay.clip_hi is None:  # stand-in for 6 / output scale
                lay.clip_hi = 1.5 * target
            if lay.act in ACTS and lay.lut is None:  # pre-activation ~ +-target <-> +-4 real
                k = 4.0 / target
                f = ACTS[lay.act]
                if lay.act in ("sigmoid", "hsigmoid"):  # a gate: 0..1 -> 0..127
                    lay.lut = LUT.fit(lambda v: f(v * k) * 127, -2 * target, 2 * target)
                else:
                    lay.lut = LUT.fit(lambda v: f(v * k) / k, -2 * target, 2 * target)
        if n.kind in ("mul", "gap") and getattr(lay, "scale", 0) is None and (n.kind == "mul" or lay.out == "int8"):
            v = (lay.prod(*[acts[s] for s in n.srcs]) if n.kind == "mul" else lay.avg(acts[n.srcs[0]])).numpy()
            lay.scale = float(target / (np.percentile(np.abs(v), pct) + 1.0))
        acts[n.name] = lay.forward(*[acts[s] for s in n.srcs]).realize()
