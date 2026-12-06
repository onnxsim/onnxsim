"""The quantized ResNet-50 of r50q.py in tinygrad, bit-exact with the Metis arithmetic.

    from r50_tg import QResNet50
    net = QResNet50(r50q.load_params("r50q_params.npz"))
    logits = net(Tensor(img_int8_nhwc)).numpy()      # (N, 1000) float32

Everything is integer convs (int32 accumulation) plus the DPU epilogue emulated with integer bit ops:
rf18 (float32 -> 10 mantissa bits, ties to even) is a uint32 bitcast, add, mask. Layout is NCHW
internally; the input image is NHWC int8 like the device's.

Run as a script: python r50_tg.py PARAMS.npz -> compares against the numpy reference (r50q.forward).
"""
import numpy as np
from tinygrad import Tensor, dtypes

import r50q


def rf18(x: Tensor) -> Tensor:
    u = x.cast(dtypes.float32).bitcast(dtypes.uint32)
    u = (u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000
    return u.bitcast(dtypes.float32)


def round_clip_i8(v: Tensor) -> Tensor:
    return v.round().clip(-128, 127).cast(dtypes.int8)


class QResNet50:
    def __init__(self, params, ops=None):
        self.fuse = params.get("_fuse", ())
        self.ops = r50q.spec(self.fuse) if ops is None else ops
        self.p, self.k, self.rows = {}, {}, {}
        for name, t in params.items():
            if name == "_fuse":
                continue
            w, m, b = t
            if name.endswith("c") and name[:2] in self.fuse:  # fused residual: K = 1/m per channel
                self.k[name] = Tensor(r50q.res_k(m)[1].sum(0).astype(np.int32).reshape(1, -1, 1, 1))
            c = len(m)
            if r50q.mvm_bias(name, self.fuse):
                self.rows[name] = r50q.bias_rows(m, b)
            self.p[name] = (Tensor(w.astype(np.int32)),  # (Co, Ci, kh, kw)
                            Tensor(r50q.rf18(m).reshape(1, c, 1, 1)),
                            Tensor(r50q.rf18(b).reshape(1, c, 1, 1)))
        ind = np.full((1, 1, r50q.SW_ROWS, r50q.SW_COLS * 16), r50q.stem_c0(self.fuse), np.int32)
        ind[..., :2, :] = 127
        ind[..., :, :2] = 127
        self.indicator = Tensor(ind)

    def stem_input(self, img: Tensor) -> Tensor:
        """(N,224,224,3) int8 NHWC -> the unpacked (N,4,231,256) int32 tensor of r50q.stem_unpacked."""
        x = img.cast(dtypes.int32).permute(0, 3, 1, 2)
        x = x.pad(((0, 0), (0, 0), (5, r50q.SW_ROWS - 229), (5, r50q.SW_COLS * 16 - 229)))
        return x.cat(self.indicator.expand(x.shape[0], 1, *x.shape[2:]), dim=1)

    def conv(self, name, x: Tensor, stride, pad, identity=None) -> Tensor:
        w, m, b = self.p[name]
        relu, f16, _, _ = r50q.epi(name, self.fuse)
        x = x.cast(dtypes.int32)
        if pad:  # NCHW; PADNEG pads with -128 (r50q.pad_value)
            x = x.pad(((0, 0), (0, 0), (pad, pad), (pad, pad)), value=r50q.pad_value(self.fuse))
        acc = x.conv2d(w, stride=stride)
        if identity is not None:  # fused residual: the identity enters the accumulator as K * identity
            acc = acc + self.k[name] * identity.cast(dtypes.int32)
        if name == "stem":
            acc = acc[:, :, :113, :113]
        if name == "stem" and "stembias" in self.fuse:  # bias already in acc (r50q.stem_bias_taps)
            return round_clip_i8(rf18(rf18(acc.cast(dtypes.float32)) * m))
        if r50q.mvm_bias(name, self.fuse):  # bias as an MVM row (see r50q.mvm_bias)
            acc = acc - Tensor(self.rows[name].astype(np.int32)).reshape(1, -1, 1, 1) * 128
            v = rf18(rf18(acc.cast(dtypes.float32)) * m)
            return v.cast(dtypes.float16) if f16 else round_clip_i8(v)
        v = rf18(acc.cast(dtypes.float32))
        v = rf18(v * m)
        v = rf18(v + b)
        if relu:
            v = v.relu()
        return v.cast(dtypes.float16) if f16 else round_clip_i8(v)

    def __call__(self, x: Tensor, keep=False):
        """x: NHWC int8 image (full net) or the stage input; returns the last activation (NHWC) or the
        logits (N, 1000) when the ops end in the average pool."""
        first = self.ops[0][2]
        acts = {first: self.stem_input(x) if first == "x" else x.permute(0, 3, 1, 2)}
        for op in self.ops:
            kind, name = op[0], op[1]
            if kind == "conv":
                _, _, src, ci, co, k, s = op
                y = self.conv(name, acts[src], s, r50q.conv_pad(name, k))
            elif kind == "convres":
                _, _, src, identity, ci, co, wname = op
                y = self.conv(wname, acts[src], 1, 0, identity=acts[identity])
            elif kind == "maxpool":
                y = acts[op[2]].cast(dtypes.int32).max_pool2d(kernel_size=(3, 3), stride=2).cast(dtypes.int8)
            elif kind == "pool":
                s = acts[op[2]].cast(dtypes.int32).sum(axis=(2, 3))
                y = rf18(rf18(s.cast(dtypes.float32)) * float(r50q.rf18(1.0 / 49)))
            else:
                _, _, branch, identity = op
                y = round_clip_i8(rf18(acts[identity].cast(dtypes.float32) + acts[branch].cast(dtypes.float32)))
            acts[name] = y.realize()  # one schedule per layer keeps the graphs small
        out = acts[self.ops[-1][1]]
        if self.ops[-1][0] == "pool":
            return out[:, :1000]
        return out.permute(0, 2, 3, 1)


if __name__ == "__main__":
    import sys, time
    params = r50q.load_params(sys.argv[1] if len(sys.argv) > 1 else "r50q_params.npz")
    img = np.random.default_rng(1).integers(-64, 64, (2, 224, 224, 3)).astype(np.int8)
    t = time.time()
    got = QResNet50(params)(Tensor(img)).numpy()
    t_tg = time.time() - t
    ref = r50q.forward(params, img)
    print(f"tinygrad {t_tg:.1f} s: logits {got.shape}, bit-exact vs numpy reference: "
          f"{np.array_equal(got, ref)} (max |diff| {np.abs(got - ref).max()})")
