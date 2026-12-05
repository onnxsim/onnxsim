"""Run a conv that does not fit one retargeted NPU 5 blob as several launches of smaller ones. The splitting is ours, on the
host: this does not rebuild the compiler's own multi-task split blobs.

Scope: one Conv, optionally followed by Relu, odd square kernel, padding k // 2, stride 1 or 2, any cin, cout, height and
width, fp16 I/O.

- Height and width are cut into tiles of one shape. A tile that does not start at the image edge repeats enough input rows or
  columns for its first kept output to see real data, and the same number of outputs is dropped. Everything outside the image
  is fed as zeros, which equals the conv's padding, so one blob serves every tile.
- Output channels are cut into groups, one blob each (same tile shape, its own weights and bias).
- Input channels are cut only when nothing else fits. The partial results are then added on the host, which also applies bias
  and Relu.
- Sizes that are not multiples of 16 are filled up with zeros (channels with zero weights) and the extra output is dropped.

Each (input group, output group) pair is one blob made by retarget_conv.py from a 16x16 template the compiler produced for
the same group channel counts and kernel, so the compiler still runs once per distinct (cin group, cout group, kernel).
"""
import math
import os
import time

import numpy as np
import retarget_conv as T
from check_field_names import compile_conv

TEMPLATE_HW = 16
# rough costs used only to rank the candidate splits, in microseconds
LAUNCH_US, MACS_PER_US, BYTES_PER_US = 150.0, 3.0e6, 5.0e3


def up16(n):
    return -(-n // 16) * 16


def axis_tiles(size, k, stride, tile):
    """[(input start, first kept output in the tile, its output position, count)] along one axis, or None if `tile` is too
    small to keep anything."""
    out = (size - 1) // stride + 1
    if tile >= size:
        return [(0, 0, 0, out)]
    pad = k // 2
    margin = -(-pad // stride)
    tiles, o = [], 0
    while o < out:
        skip = margin if o else 0
        start = (o - skip) * stride
        end = tile // stride if start + tile >= size else tile // stride - margin
        n = min(end - skip, out - o)
        if n <= 0:
            return None
        tiles.append((start, skip, o, n))
        o += n
    return tiles


def groups(total16):
    """Group sizes that cut a channel count into equal multiples of 16."""
    return [total16 // n for n in range(1, total16 // 16 + 1) if total16 % (16 * n) == 0]


def candidates(cin, cout, k, h, w, stride, max_end=None):
    """Splits that fit on chip, best first: (input groups, estimated us, ci, co, tile height, tile width, y tiles, x tiles)."""
    max_end = max_end or T.MAX_END
    out = []
    for ci in groups(up16(cin)):
        for co in groups(up16(cout)):
            ni, no = up16(cin) // ci, up16(cout) // co
            for th in range(16, up16(h) + 1, 16):
                ys = axis_tiles(h, k, stride, th)
                if ys is None:
                    continue
                for tw in range(16, up16(w) + 1, 16):
                    xs = axis_tiles(w, k, stride, tw)
                    if xs is None or T.placement(ci, co, k, th, tw, stride)["end"] > max_end:
                        continue
                    n = ni * no * len(ys) * len(xs)
                    to = (th // stride) * (tw // stride)
                    us = n * (LAUNCH_US + ci * co * k * k * to / MACS_PER_US + 2 * (ci * th * tw + co * to) / BYTES_PER_US)
                    out.append((ni, us, ci, co, th, tw, ys, xs))
    out.sort(key=lambda c: c[:6])
    return out


class Templates:
    """16x16 compiler blobs by (cin, cout, kernel), compiled on first use. None if the retargeter cannot use one."""

    def __init__(self, work, layouts):
        self.work, self.layouts, self.cache, self.compile_s = work, layouts, {}, 0.0

    def get(self, ci, co, k):
        key = (ci, co, k)
        if key not in self.cache:
            t = time.perf_counter()
            path = compile_conv(self.work, "tpl_%d_%d_%d" % key, ci, co, TEMPLATE_HW, TEMPLATE_HW, k, k, (k // 2,) * 4, (1, 1))[0]
            self.compile_s += time.perf_counter() - t
            try:  # a template the compiler split does not follow the retargeter's rules, even at its own size
                T.retarget(path, TEMPLATE_HW, TEMPLATE_HW, self.layouts)
                self.cache[key] = path
            except (ValueError, AssertionError) as e:
                print("  template cin %d cout %d k %d unusable: %s" % (ci, co, k, e), flush=True)
                self.cache[key] = None
        return self.cache[key]


class SplitConv:
    def __init__(self, templates, weights, bias, relu, stride, h, w):
        self.cout, self.cin, k, _ = weights.shape
        self.stride, self.h, self.w, self.relu = stride, h, w, relu
        self.ho, self.wo = (h - 1) // stride + 1, (w - 1) // stride + 1
        for ni, _, ci, co, th, tw, ys, xs in candidates(self.cin, self.cout, k, h, w, stride):
            template = templates.get(ci, co, k)
            if template is None:
                continue
            break
        else:
            raise ValueError("no split fits")
        self.ni, self.ci, self.co, self.th, self.tw, self.ys, self.xs = ni, ci, co, th, tw, ys, xs
        self.no = up16(self.cout) // co
        wp = np.zeros((up16(self.cout), up16(self.cin), k, k), np.float16)
        wp[:self.cout, :self.cin] = weights
        bp = None
        if bias is not None:
            bp = np.zeros(up16(self.cout), np.float32)
            bp[:self.cout] = bias
        self.bias = bp
        on_chip = ni == 1  # with split input channels, bias and Relu have to come after the host's sum
        t = time.perf_counter()
        self.blobs = {(i, o): T.retarget(template, th, tw, templates.layouts, stride, wp[o * co:(o + 1) * co, i * ci:(i + 1) * ci],
                                         bp[o * co:(o + 1) * co] if on_chip and bp is not None else None, on_chip and relu)
                      for i in range(ni) for o in range(self.no)}
        self.retarget_s = time.perf_counter() - t
        self.reqs = None
        self.device_s = 0.0

    def describe(self):
        return "groups in %d x%d, out %d x%d | tile %dx%d x %dx%d | launches %d" % (
            self.ci, self.ni, self.co, self.no, self.th, self.tw, len(self.ys), len(self.xs),
            self.ni * self.no * len(self.ys) * len(self.xs))

    def load(self, core):
        self.reqs = {key: core.import_model(blob, "NPU").create_infer_request() for key, blob in self.blobs.items()}

    def run(self, x):
        """x is (cin, h, w) fp16; returns (cout, ho, wo) fp16, or fp32 if the host had to add partial results."""
        summed = self.ni > 1
        y = np.zeros((self.cout, self.ho, self.wo), np.float32 if summed else np.float16)
        self.device_s = 0.0
        for (i, o), req in self.reqs.items():
            src = req.get_input_tensor(0).data
            c0, c1 = i * self.ci, min((i + 1) * self.ci, self.cin)
            d0, d1 = o * self.co, min((o + 1) * self.co, self.cout)
            if c1 <= c0 or d1 <= d0:
                continue
            for sy, ay, oy, ny in self.ys:
                for sx, ax, ox, nx in self.xs:
                    hh, ww = min(self.th, self.h - sy), min(self.tw, self.w - sx)
                    if (c1 - c0, hh, ww) != (self.ci, self.th, self.tw):
                        src[...] = 0
                    src[0, :c1 - c0, :hh, :ww] = x[c0:c1, sy:sy + hh, sx:sx + ww]
                    t = time.perf_counter()
                    req.infer()
                    self.device_s += time.perf_counter() - t
                    part = req.get_output_tensor(0).data[0, :d1 - d0, ay:ay + ny, ax:ax + nx]
                    if summed:
                        y[d0:d1, oy:oy + ny, ox:ox + nx] += part
                    else:
                        y[d0:d1, oy:oy + ny, ox:ox + nx] = part
        if summed:
            if self.bias is not None:
                y += self.bias[:self.cout, None, None]
            if self.relu:
                np.maximum(y, 0, out=y)
        return y


def reference(x, weights, bias, relu, stride):
    """float64 conv with padding k // 2, one matrix product per kernel tap."""
    cout, cin, k, _ = weights.shape
    h, w = x.shape[1:]
    ho, wo = (h - 1) // stride + 1, (w - 1) // stride + 1
    p = k // 2
    xp = np.pad(x.astype(np.float64), ((0, 0), (p, p + stride), (p, p + stride)))
    out = np.zeros((cout, ho * wo))
    for i in range(k):
        for j in range(k):
            tap = xp[:, i:i + stride * ho:stride, j:j + stride * wo:stride].reshape(cin, -1)
            out += weights[:, :, i, j].astype(np.float64) @ tap
    out = out.reshape(cout, ho, wo)
    if bias is not None:
        out += bias.astype(np.float64)[:, None, None]
    return np.maximum(out, 0) if relu else out


def relative_error(got, expect):
    if not math.prod(got.shape) == math.prod(expect.shape):
        return float("inf")
    return float(np.abs(np.asarray(got, np.float64).reshape(expect.shape) - expect).max() / max(np.abs(expect).max(), 1e-30))


def npu_lock():
    """The lock shared by everything on the test machine that uses the NPU."""
    import contextlib
    import fcntl

    @contextlib.contextmanager
    def held():
        with open(os.path.expanduser("~/cache/npu.lock"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    return held()
