"""Example CNNs written with the Metis layers (nn.py): ResNet-18/34 (basic blocks) and ResNet-50/101 (bottlenecks).
Weights are random int8 here; nn.calibrate sets the scales from data."""
import numpy as np

from nn import Attention, AvgPool2d, Concat, QConvTranspose2d, Resize, GlobalAvgPool, MaxPool2d, QAdd, QConv2d, QMul, Slice, Upsample


def _w(rng, co, ci, k):
    return np.clip(np.round(rng.normal(0, 24, (co, ci, k, k))), -127, 127).astype(np.int8)


class Basic:
    def __init__(self, rng, name, ci, co, stride):
        self.c1 = QConv2d(_w(rng, co, ci, 3), stride=stride, padding=1, relu=True, name=name + "a")
        self.c2 = QConv2d(_w(rng, co, co, 3), padding=1, out="float16", name=name + "b")
        self.down = (QConv2d(_w(rng, co, ci, 1), stride=stride, name=name + "d")
                     if stride != 1 or ci != co else None)
        self.add = QAdd(relu=True, name=name + "o")

    def __call__(self, x):
        idn = self.down(x) if self.down else x
        return self.add(self.c2(self.c1(x)), idn)


class Bottleneck:
    def __init__(self, rng, name, ci, mid, co, stride, groups=1):
        self.down = QConv2d(_w(rng, co, ci, 1), stride=stride, name=name + "d") if stride != 1 or ci != co else None
        self.a = QConv2d(_w(rng, mid, ci, 1), relu=True, name=name + "a")
        self.b = QConv2d(_w(rng, mid, mid // groups, 3), stride=stride, padding=1, relu=True, groups=groups,
                         name=name + "b")
        self.c = QConv2d(_w(rng, co, mid, 1), out="float16", name=name + "c")
        self.add = QAdd(relu=True, name=name + "o")

    def __call__(self, x):
        idn = self.down(x) if self.down else x  # downsample first: the block input dies after conv a
        return self.add(self.c(self.b(self.a(x))), idn)


class ResNet:
    """depths (n per stage), bottleneck or basic; num_classes logits (fc = 1x1 conv before the average pool)."""

    def __init__(self, depths, bottleneck, num_classes=1000, seed=0, groups=1, width_per_group=64):
        rng = np.random.default_rng(seed)
        self.stem = QConv2d(_w(rng, 64, 3, 7), stride=2, padding=3, relu=True, name="stem")
        self.pool = MaxPool2d(3, 2, 1, name="mp")
        self.blocks = []
        ci = 64
        for s, (n, width) in enumerate(zip(depths, (64, 128, 256, 512))):
            for i in range(n):
                stride = 2 if s > 0 and i == 0 else 1
                name = f"l{s + 1}_{i}"
                if bottleneck:
                    mid = width * width_per_group * groups // 64
                    self.blocks.append(Bottleneck(rng, name, ci, mid, width * 4, stride, groups))
                    ci = width * 4
                else:
                    self.blocks.append(Basic(rng, name, ci, width, stride))
                    ci = width
        self.fc = QConv2d(_w(rng, num_classes, ci, 1), name="fc")
        self.gap = GlobalAvgPool(name="gpool")

    def __call__(self, x):
        x = self.pool(self.stem(x))
        for b in self.blocks:
            x = b(x)
        return self.gap(self.fc(x))


def resnet18(**kw):
    return ResNet((2, 2, 2, 2), False, **kw)


def resnet34(**kw):
    return ResNet((3, 4, 6, 3), False, **kw)


def resnet50(**kw):
    return ResNet((3, 4, 6, 3), True, **kw)


def resnet101(**kw):
    return ResNet((3, 4, 23, 3), True, **kw)


MODELS = dict(resnet18=resnet18, resnet34=resnet34, resnet50=resnet50, resnet101=resnet101)


class TinyNet:
    """Not a ResNet: 3x3/s2 stem without maxpool, 5x5 conv, 2x2 maxpool, 96/192 channels, 10 classes."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = QConv2d(_w(rng, 32, 3, 3), stride=2, padding=1, relu=True, name="stem")
        self.c2 = QConv2d(_w(rng, 64, 32, 3), padding=1, relu=True, name="c2")
        self.mp = MaxPool2d(2, 2, 0, name="mp")
        self.c3 = QConv2d(_w(rng, 96, 64, 1), relu=True, name="c3")
        self.c4 = QConv2d(_w(rng, 96, 96, 5), padding=2, relu=True, name="c4")
        self.c5 = QConv2d(_w(rng, 96, 96, 1), out="float16", name="c5")
        self.add = QAdd(relu=True, name="add")
        self.c6 = QConv2d(_w(rng, 192, 96, 3), stride=2, padding=1, relu=True, name="c6")
        self.c7 = QConv2d(_w(rng, 192, 192, 3), stride=2, padding=1, relu=True, name="c7")
        self.fc = QConv2d(_w(rng, 10, 192, 1), name="fc")
        self.gap = GlobalAvgPool(name="gpool")

    def __call__(self, x):
        x = self.c3(self.mp(self.c2(self.stem(x))))
        x = self.add(self.c5(self.c4(x)), x)
        return self.gap(self.fc(self.c7(self.c6(x))))


MODELS["tinynet"] = TinyNet


class InvertedResidual:
    def __init__(self, rng, name, ci, co, stride, t):
        mid = ci * t
        self.exp = QConv2d(_w(rng, mid, ci, 1), act="relu6", name=name + "e") if t != 1 else None
        self.dw = QConv2d(_w(rng, mid, 1, 3), stride=stride, padding=1, groups=mid, act="relu6", name=name + "dw")
        self.res = stride == 1 and ci == co
        self.proj = QConv2d(_w(rng, co, mid, 1), out="float16" if self.res else "int8", name=name + "p")
        self.add = QAdd(name=name + "o") if self.res else None

    def __call__(self, x):
        y = self.proj(self.dw(self.exp(x) if self.exp else x))
        return self.add(y, x) if self.res else y


class MobileNetV2:
    """depthwise 3x3 convs, relu6 (clip), linear bottlenecks with residual adds without relu"""

    def __init__(self, num_classes=1000, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = QConv2d(_w(rng, 32, 3, 3), stride=2, padding=1, act="relu6", name="stem")
        self.blocks = []
        ci = 32
        for i, (t, c, n, s) in enumerate(((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1),
                                          (6, 160, 3, 2), (6, 320, 1, 1))):
            for j in range(n):
                self.blocks.append(InvertedResidual(rng, f"b{i}_{j}", ci, c, s if j == 0 else 1, t))
                ci = c
        self.last = QConv2d(_w(rng, 1280, ci, 1), act="relu6", name="last")
        self.fc = QConv2d(_w(rng, num_classes, 1280, 1), name="fc")
        self.gap = GlobalAvgPool(name="gpool")

    def __call__(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        return self.gap(self.fc(self.last(x)))


def _cbs(rng, name, ci, co, k=1, s=1):
    """conv + SiLU (a 16-bin LUT on the DPU)"""
    return QConv2d(_w(rng, co, ci, k), stride=s, padding=k // 2, act="silu", name=name)


class TinyDet:
    """YOLO-like: SiLU everywhere, concat blocks, SPPF (maxpool 5/1/2 x 3), upsample + concat neck; the output is a
    20x20x64 int8 map (160x160 input)"""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = _cbs(rng, "stem", 3, 32, 3, 2)
        self.d1 = _cbs(rng, "d1", 32, 64, 3, 2)
        self.b1a, self.b1b, self.b1o = _cbs(rng, "b1a", 64, 64), _cbs(rng, "b1b", 64, 64, 3), _cbs(rng, "b1o", 128, 64)
        self.d2 = _cbs(rng, "d2", 64, 128, 3, 2)
        self.b2a, self.b2b, self.b2o = _cbs(rng, "b2a", 128, 64), _cbs(rng, "b2b", 64, 64, 3), _cbs(rng, "b2o", 128, 128)
        self.d3 = _cbs(rng, "d3", 128, 256, 3, 2)
        self.sp1 = _cbs(rng, "sp1", 256, 128)
        self.mp = [MaxPool2d(5, 1, 2, name=f"spm{i}") for i in range(3)]
        self.sp2 = _cbs(rng, "sp2", 512, 256)
        self.up = Upsample(2, name="up")
        self.n1 = _cbs(rng, "n1", 384, 128)
        self.n2 = _cbs(rng, "n2", 128, 128, 3)
        self.head = QConv2d(_w(rng, 64, 128, 1), name="head")
        self.cat = [Concat(name=f"cat{i}") for i in range(4)]

    def __call__(self, x):
        x = self.d1(self.stem(x))
        a = self.b1a(x)
        x = self.b1o(self.cat[0](a, self.b1b(a)))
        x = self.d2(x)
        a = self.b2a(x)
        p3 = self.b2o(self.cat[1](a, self.b2b(a)))
        y = self.sp1(self.d3(p3))
        m1 = self.mp[0](y)
        m2 = self.mp[1](m1)
        m3 = self.mp[2](m2)
        p4 = self.sp2(self.cat[2](y, m1, m2, m3))
        x = self.n2(self.n1(self.cat[3](self.up(p4), p3)))
        return self.head(x)


MODELS["mobilenetv2"] = MobileNetV2
MODELS["tinydet"] = TinyDet


class SE:
    """squeeze-excite: int8 global average -> 1x1 relu -> 1x1 hard-sigmoid gate (0..127) -> x * gate"""

    def __init__(self, rng, name, c):
        r = max(8, c // 4)
        self.gap = GlobalAvgPool(out="int8", name=name + "g")
        self.f1 = QConv2d(_w(rng, r, c, 1), act="relu6", name=name + "f1")
        self.f2 = QConv2d(_w(rng, c, r, 1), act="hsigmoid", name=name + "f2")
        self.mul = QMul(name=name + "m")

    def __call__(self, x):
        return self.mul(x, self.f2(self.f1(self.gap(x))))


class MBv3Block:
    def __init__(self, rng, name, ci, k, exp, co, se, act, s):
        self.exp = QConv2d(_w(rng, exp, ci, 1), act=act, name=name + "e") if exp != ci else None
        self.dw = QConv2d(_w(rng, exp, 1, k), stride=s, padding=k // 2, groups=exp, act=act, name=name + "dw")
        self.se = SE(rng, name + "se", exp) if se else None
        self.res = s == 1 and ci == co
        self.proj = QConv2d(_w(rng, co, exp, 1), out="float16" if self.res else "int8", name=name + "p")
        self.add = QAdd(name=name + "o") if self.res else None

    def __call__(self, x):
        y = self.dw(self.exp(x) if self.exp else x)
        if self.se:
            y = self.se(y)
        y = self.proj(y)
        return self.add(y, x) if self.res else y


class MobileNetV3S:
    """MobileNetV3-Small-like: hardswish (LUT), squeeze-excite (int8 GAP + broadcast mul), 5x5 depthwise,
    int8 global pool + two Linear layers (1x1 convs on 1x1)"""

    def __init__(self, num_classes=1000, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = QConv2d(_w(rng, 16, 3, 3), stride=2, padding=1, act="hardswish", name="stem")
        cfg = [(3, 16, 16, 1, "relu6", 2), (3, 72, 24, 0, "relu6", 2), (3, 88, 24, 0, "relu6", 1),
               (5, 96, 40, 1, "hardswish", 2), (5, 240, 40, 1, "hardswish", 1), (5, 240, 40, 1, "hardswish", 1),
               (5, 120, 48, 1, "hardswish", 1), (5, 144, 48, 1, "hardswish", 1), (5, 288, 96, 1, "hardswish", 2),
               (5, 576, 96, 1, "hardswish", 1), (5, 576, 96, 1, "hardswish", 1)]
        self.blocks, ci = [], 16
        for i, (k, exp, co, se, act, st) in enumerate(cfg):
            self.blocks.append(MBv3Block(rng, f"b{i}", ci, k, exp, co, se, act, st))
            ci = co
        self.last = QConv2d(_w(rng, 576, ci, 1), act="hardswish", name="last")
        self.gap = GlobalAvgPool(out="int8", name="gpool")
        self.fc1 = QConv2d(_w(rng, 1024, 576, 1), act="hardswish", name="fc1")
        self.fc2 = QConv2d(_w(rng, num_classes, 1024, 1), name="fc2")

    def __call__(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        return self.fc2(self.fc1(self.gap(self.last(x))))


class C2f:
    """YOLOv8 C2f: cv1 -> split in two halves -> n bottlenecks on the second (residual) -> concat all -> cv2"""

    def __init__(self, rng, name, ci, co, n, shortcut=True):
        c = co // 2
        self.c = c
        self.cv1 = _cbs(rng, name + "cv1", ci, 2 * c)
        self.a, self.b = Slice(0, c, name=name + "sa"), Slice(c, 2 * c, name=name + "sb")
        self.m = [(_cbs(rng, f"{name}m{i}a", c, c, 3), _cbs(rng, f"{name}m{i}b", c, c, 3),
                   QAdd(name=f"{name}m{i}o") if shortcut else None) for i in range(n)]
        self.cat = Concat(name=name + "cat")
        self.cv2 = _cbs(rng, name + "cv2", (2 + n) * c, co)

    def __call__(self, x):
        y = self.cv1(x)
        parts = [self.a(y), self.b(y)]
        for ca, cb, add in self.m:
            z = cb(ca(parts[-1]))
            parts.append(add(parts[-1], z) if add else z)
        return self.cv2(self.cat(*parts))


class YoloV8T:
    """YOLOv8-like (n-size widths): C2f with channel splits, SPPF, PAN neck, three output maps (P3/P4/P5)"""

    def __init__(self, nc=80, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = _cbs(rng, "stem", 3, 16, 3, 2)
        self.d1, self.c1 = _cbs(rng, "d1", 16, 32, 3, 2), C2f(rng, "c1", 32, 32, 1)
        self.d2, self.c2 = _cbs(rng, "d2", 32, 64, 3, 2), C2f(rng, "c2", 64, 64, 2)
        self.d3, self.c3 = _cbs(rng, "d3", 64, 128, 3, 2), C2f(rng, "c3", 128, 128, 2)
        self.d4, self.c4 = _cbs(rng, "d4", 128, 256, 3, 2), C2f(rng, "c4", 256, 256, 1)
        self.sp1, self.sp2 = _cbs(rng, "sp1", 256, 128), _cbs(rng, "sp2", 512, 256)
        self.mp = [MaxPool2d(5, 1, 2, name=f"spm{i}") for i in range(3)]
        self.up1, self.up2 = Upsample(2, name="up1"), Upsample(2, name="up2")
        self.n1, self.n2 = C2f(rng, "n1", 384, 128, 1, False), C2f(rng, "n2", 192, 64, 1, False)
        self.dn1, self.n3 = _cbs(rng, "dn1", 64, 64, 3, 2), C2f(rng, "n3", 192, 128, 1, False)
        self.dn2, self.n4 = _cbs(rng, "dn2", 128, 128, 3, 2), C2f(rng, "n4", 384, 256, 1, False)
        self.cats = [Concat(name=f"ncat{i}") for i in range(5)]
        self.h = [QConv2d(_w(rng, nc + 64, c, 1), name=f"head{i}") for i, c in enumerate((64, 128, 256))]

    def __call__(self, x):
        x = self.c1(self.d1(self.stem(x)))
        p3 = self.c2(self.d2(x))
        p4 = self.c3(self.d3(p3))
        y = self.sp1(self.c4(self.d4(p4)))
        m1 = self.mp[0](y)
        m2 = self.mp[1](m1)
        p5 = self.sp2(self.cats[0](y, m1, m2, self.mp[2](m2)))
        n4 = self.n1(self.cats[1](self.up1(p5), p4))
        o3 = self.n2(self.cats[2](self.up2(n4), p3))
        o4 = self.n3(self.cats[3](self.dn1(o3), n4))
        o5 = self.n4(self.cats[4](self.dn2(o4), p5))
        return self.h[0](o3), self.h[1](o4), self.h[2](o5)


MODELS["mobilenetv3s"] = MobileNetV3S
MODELS["yolov8t"] = YoloV8T


def resnext50(**kw):
    """ResNeXt-50 32x4d: grouped 3x3 convs (32 groups of 4..32 channels: block-diagonal IMC tiles)"""
    return ResNet((3, 4, 6, 3), True, groups=32, width_per_group=4, **kw)


class UNet:
    """small UNet: encoder convs + 2x2 maxpools, decoder with 2x2/stride-2 transposed convs and skip concats; a
    64x64x16 int8 class map for a 128x128 input"""

    def __init__(self, nc=16, seed=0):
        rng = np.random.default_rng(seed)
        r = dict(relu=True)
        self.stem = QConv2d(_w(rng, 64, 3, 7), stride=2, padding=3, name="stem", **r)
        self.e1 = QConv2d(_w(rng, 64, 64, 3), padding=1, name="e1", **r)
        self.p1 = MaxPool2d(2, 2, name="p1")
        self.e2 = QConv2d(_w(rng, 128, 64, 3), padding=1, name="e2", **r)
        self.p2 = MaxPool2d(2, 2, name="p2")
        self.e3 = QConv2d(_w(rng, 256, 128, 3), padding=1, name="e3", **r)
        self.u2 = QConvTranspose2d(_w(rng, 256, 128, 2), stride=2, name="u2", **r)  # (Ci, Co, k, k)
        self.c2 = Concat(name="c2")
        self.d2 = QConv2d(_w(rng, 128, 256, 3), padding=1, name="d2", **r)
        self.u1 = QConvTranspose2d(_w(rng, 128, 64, 2), stride=2, name="u1", **r)
        self.c1 = Concat(name="c1")
        self.d1 = QConv2d(_w(rng, 64, 128, 3), padding=1, name="d1", **r)
        self.head = QConv2d(_w(rng, nc, 64, 1), name="head")

    def __call__(self, x):
        x1 = self.e1(self.stem(x))
        x2 = self.e2(self.p1(x1))
        x3 = self.e3(self.p2(x2))
        y = self.d2(self.c2(self.u2(x3), x2))
        y = self.d1(self.c1(self.u1(y), x1))
        return self.head(y)


MODELS["resnext50"] = resnext50
MODELS["unet"] = UNet


class SegNet:
    """odd shapes: grouped convs with group widths 24 and 48 (not dividing 64), transposed convs k4/s2/p1 and
    k3/s2/p1/output_padding 1, a bilinear resize 64 -> 100 (ratio 1.5625); 100x100x21 int8 map for 128x128"""

    def __init__(self, nc=21, seed=0):
        rng = np.random.default_rng(seed)
        r = dict(relu=True)
        self.stem = QConv2d(_w(rng, 64, 3, 7), stride=2, padding=3, name="stem", **r)
        self.c1 = QConv2d(_w(rng, 96, 64, 3), stride=2, padding=1, name="c1", **r)
        self.g1 = QConv2d(_w(rng, 96, 24, 3), padding=1, groups=4, name="g1", **r)
        self.c2 = QConv2d(_w(rng, 192, 96, 3), stride=2, padding=1, name="c2", **r)
        self.g2 = QConv2d(_w(rng, 192, 48, 3), padding=1, groups=4, name="g2", **r)
        self.up1 = QConvTranspose2d(_w(rng, 192, 96, 4), stride=2, padding=1, name="up1", **r)
        self.cat = Concat(name="cat")
        self.f1 = QConv2d(_w(rng, 64, 192, 1), name="f1", **r)
        self.up2 = QConvTranspose2d(_w(rng, 64, 64, 3), stride=2, padding=1, output_padding=1, act="relu6", name="up2")
        self.rs = Resize((100, 100), name="rs")
        self.head = QConv2d(_w(rng, nc, 64, 1), name="head")

    def __call__(self, x):
        y1 = self.g1(self.c1(self.stem(x)))
        y = self.g2(self.c2(y1))
        y = self.f1(self.cat(self.up1(y), y1))
        return self.head(self.rs(self.up2(y)))


MODELS["segnet"] = SegNet


class AttnNet:
    """a CNN with a transformer-style block: convs down to 14x14 (112x112 input; 196 tokens, not a multiple of 64),
    q / k / v 1x1 convs, 2-head self-attention (head dim 64), a 1x1 projection + residual, then a conv head"""

    def __init__(self, num_classes=10, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = QConv2d(_w(rng, 64, 3, 3), stride=2, padding=1, relu=True, name="stem")
        self.c1 = QConv2d(_w(rng, 64, 64, 3), stride=2, padding=1, relu=True, name="c1")
        self.c2 = QConv2d(_w(rng, 128, 64, 3), stride=2, padding=1, relu=True, name="c2")
        self.q, self.k, self.v = (QConv2d(_w(rng, 128, 128, 1), name=n) for n in ("q", "k", "v"))
        self.attn = Attention(heads=2, name="attn")
        self.proj = QConv2d(_w(rng, 128, 128, 1), out="float16", name="proj")
        self.add = QAdd(relu=True, name="res")
        self.c3 = QConv2d(_w(rng, 192, 128, 3), stride=2, padding=1, relu=True, name="c3")
        self.fc = QConv2d(_w(rng, num_classes, 192, 1), name="fc")
        self.gap = GlobalAvgPool(name="gpool")

    def __call__(self, x):
        x = self.c2(self.c1(self.stem(x)))
        x = self.add(self.proj(self.attn(self.q(x), self.k(x), self.v(x))), x)
        return self.gap(self.fc(self.c3(x)))


MODELS["attnnet"] = AttnNet


class RsNet:
    """bilinear resizes on the fast path: x2 / x3 / x4 upsampling and /2 / /4 downsampling (128x128 input ->
    48x48x16 int8 map)"""

    def __init__(self, nc=16, seed=0):
        rng = np.random.default_rng(seed)
        self.stem = QConv2d(_w(rng, 64, 3, 3), stride=2, padding=1, relu=True, name="stem")   # 64
        self.c1 = QConv2d(_w(rng, 128, 64, 3), stride=2, padding=1, relu=True, name="c1")    # 32
        self.up2 = Resize((64, 64), name="up2")
        self.c2 = QConv2d(_w(rng, 64, 128, 3), padding=1, relu=True, name="c2")
        self.dn4 = Resize((16, 16), name="dn4")
        self.up3 = Resize((48, 48), name="up3")
        self.dn2 = Resize((24, 24), name="dn2")
        self.up4 = Resize((96, 96), name="up4")
        self.c3 = QConv2d(_w(rng, 64, 64, 3), stride=2, padding=1, name="c3")  # 48, int8 like the resized a
        self.cat = Concat(name="cat")
        self.head = QConv2d(_w(rng, nc, 128, 1), name="head")

    def __call__(self, x):
        y = self.c2(self.up2(self.c1(self.stem(x))))
        a = self.up3(self.dn4(y))
        b = self.c3(self.up4(self.dn2(a)))
        return self.head(self.cat(a, b))


MODELS["rsnet"] = RsNet
