"""Retarget a compiled single int8 (QDQ) conv NPU 5 blob to a new input height and width, stride, weights, quantization
parameters, bias and Relu without running the compiler.

Scope: DequantizeLinear (uint8) -> Conv (int8 per-channel weights with zero point 0, optional int32 bias at scale
x_scale * w_scale) -> optional Relu -> QuantizeLinear (uint8), uint8 graph I/O, odd square kernel, padding k // 2, stride 1
or 2 dividing height and width, cin and cout multiples of 16, height times width a multiple of 16. The template is a blob
the compiler made for the same cin, cout and kernel with weights it stored uncompressed, at a size whose first task has as
many parts as the target's (see first_task()): one for widths 16, 32, 64 and widths that are not multiples of 16 (56, 28),
two for 48 or 128, three for 112, four for 176. The whole conv stays one task.

`perf.metrics` (compiler estimates) is left as it was in the template.

Usage:
  NPU_COMPILER_SRC=... python int8_retarget.py TEMPLATE.blob HEIGHT WIDTH OUT.blob [--stride 2] [--relu] [--quant Q.npz]
Q.npz holds x_scale, x_zp, y_scale, y_zp, w_scale (cout,), and optionally weights (cout, cin, k, k) int8 and bias (cout,)
int32. Without --quant the template's weights, quantization and bias are kept.
Needs a checkout of Intel's npu_compiler for the register names (see decode_dpu.py).
"""
import argparse
import os
import struct

import decode_dpu as D
import numpy as np
import retarget_conv as T

INV, VAR = "task.dpu.invariant", "task.dpu.variant"
DTYPE_U8 = 3  # odu_cfg.dtype of a uint8 output
WIDTHS = (16, 32, 64)  # multiples of 16 whose first task has one part
RELU_PRELU, PLAIN_PRELU = 0x80000000, 0x3F800000  # fp32 -0.0 and 1.0


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def placement(cin, cout, k, h, w, stride):
    """As retarget_conv.placement, with one byte per activation and per weight."""
    weights = cout * (-(-cin * k * k // 16) * 16) + 256 * (cout // 16)
    inp, out = cin * h * w, cout * (h // stride) * (w // stride)
    if weights > inp:
        a_w, a_in, a_mid = T.HEAP, T.HEAP + weights, T.HEAP + weights + inp
        top = a_mid + inp
    else:
        a_in, a_mid, a_w = T.HEAP, T.HEAP + inp, T.HEAP + 2 * inp
        top = a_w + weights
    a_out = a_in if out <= inp else top
    return dict(weight_bytes=weights, w=a_w, inp=a_in, mid=a_mid, out=a_out, in_bytes=inp, out_bytes=out,
                end=max(top, a_out + out))


def first_task(h, w):
    """(x extent, z parts) of the element-wise first task. With a width that is a multiple of 16 it sees (x = height,
    z = width) and splits z into powers of two of at most 64, one variant each; otherwise it sees (x = height * width / 16,
    z = 16) in one part. Handing it other parts computed garbage (width 48 in one part) or hung the NPU, so only these forms
    are emitted."""
    if w % 16:
        if h * w % 16:
            raise ValueError("height times width must be a multiple of 16")
        return h * w // 16, [16]
    parts, rest = [], w // 16
    while rest:
        part = min(4, 1 << (rest.bit_length() - 1))
        parts.append(16 * part)
        rest -= part
    return h, parts


def dpu_values(cin, cout, k, h, w, stride, p):
    """The size- and placement-dependent descriptor fields. The conv task follows the fp16 rules and its variant comes
    after those of the first task, which differs."""
    v = T.dpu_values(cin, cout, k, h, w, stride, p)
    x, parts = first_task(h, w)
    v[(INV, 0)].update({
        "tensor_size0.tensor_size_x": x, "tensor_size1.tensor_size_z": 16 if w % 16 else w, "te_dim1.te_dim_x": x - 1,
        "te_dim0.te_dim_z": (16 if w % 16 else w) - 1, "act_offset0.act_offset0": p["inp"], "tensor_start.tensor_start": 0})
    conv = v.pop((VAR, 1))
    first = v.pop((VAR, 0))
    at = 0
    for i, part in enumerate(parts):
        v[(VAR, i)] = dict(first, **{
            "workload_size0.workload_size_x": x, "te_end1.te_end_x": x - 1, "workload_size1.workload_size_z": part,
            "workload_start1.workload_start_z": at, "te_beg0.te_beg_z": at, "te_end0.te_end_z": at + part - 1, "weight_size.weight_size": part,
            "weight_num.weight_num": part, "weight_start.weight_start": 0})
        at += part
    v[(VAR, len(parts))] = conv
    return v


def post_values(x_zp, y_zp, relu):
    """Zero points, the saturation range around the output zero point, and Relu. None of it depends on the shape."""
    lo, hi = bits(0.0 - y_zp), bits(255.0 - y_zp)
    return {(INV, 0): {"mpe_cfg.mpe_actbias": x_zp},
            (INV, 1): {"mpe_cfg.mpe_actbias": x_zp, "ppe_cfg.ppe_g8_bias_c": y_zp,
                       "ppe_scale_lclamp.ppe_fp_scale_lclamp": lo,
                       "ppe_scale_hclamp.ppe_fp_scale_hclamp": hi,
                       "ppe_fp_prelu.ppe_fp_prelu": RELU_PRELU if relu else PLAIN_PRELU}}


def span(scale, zp):
    """The scale as the compiler holds it: recomputed in double from the fp32 ends of the uint8 range."""
    s = np.float32(scale)
    return (float(np.float32(255 - zp) * s) - float(np.float32(-zp) * s)) / 255.0


def channel_records(q, cout):
    """(requantization multiplier, bias in accumulator units) per output channel, both fp32. The expressions, including
    the order of rounding, were fitted to compiled blobs."""
    ws = np.asarray(q["w_scale"], np.float32)
    xs = span(q["x_scale"], int(q["x_zp"]))
    mult = np.float32(xs * ws.astype(np.float64) / span(q["y_scale"], int(q["y_zp"])))
    bias = np.zeros(cout, np.float32)
    if q.get("bias") is not None:
        bias_scale = (float(np.float32(q["x_scale"])) * ws.astype(np.float64)).astype(np.float32)
        real = np.asarray(q["bias"]).astype(np.float32) * bias_scale
        bias = np.float32(real.astype(np.float64) / (xs * ws.astype(np.float64)))
    return mult, bias


def retarget(path, h, w, layouts, stride=1, q=None, relu=False):
    """Return the bytes of the blob at `path` for input height `h` and width `w`. `q` replaces the quantization (a dict
    with x_scale, x_zp, y_scale, y_zp, w_scale, optional weights and bias; no bias means zero) or is None to keep the
    template's weights, quantization and bias."""
    template = open(path, "rb").read()
    dec = D.decode(path, layouts)
    cin, cout, k, h0, w0, stride0 = T.shape_of(dec)
    if cin % 16 or cout % 16:
        raise ValueError("cin and cout must be multiples of 16")
    sections = D.elf_sections(template)
    have = sum(size for name, (_, size) in sections.items() if name.startswith(VAR)) // layouts["DpuVariantRegister"][0] - 1
    need = len(first_task(h, w)[1])
    if need != have or len(first_task(h0, w0)[1]) != have:
        raise ValueError("size needs a first task of %d parts, the template has %d" % (need, have))
    if stride not in (1, 2) or stride0 not in (1, 2):
        raise ValueError("stride must be 1 or 2")
    if h % stride or w % stride:
        raise ValueError("stride must divide height and width")
    conv = dec[next(key for key in dec if key[0].startswith(INV) and key[1] == 1)]
    if conv["odu_cfg.dtype"] != DTYPE_U8:
        raise ValueError("template does not have a uint8 output")
    if not conv["kernel_pad_cfg.wt_dense"]:
        raise ValueError("template weights are stored compressed")
    x_zp0, y_zp0 = conv["mpe_cfg.mpe_actbias"], conv["ppe_cfg.ppe_g8_bias_c"]
    relu0 = conv["ppe_fp_prelu.ppe_fp_prelu"] == RELU_PRELU
    x_zp, y_zp = (x_zp0, y_zp0) if q is None else (int(q["x_zp"]), int(q["y_zp"]))
    old, new = placement(cin, cout, k, h0, w0, stride0), placement(cin, cout, k, h, w, stride)
    if new["end"] > T.MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    data = bytearray(template)

    def put(at, size, before, after, what):
        found = int.from_bytes(data[at:at + size], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + size] = after.to_bytes(size, "little")

    before, after = dpu_values(cin, cout, k, h0, w0, stride0, old), dpu_values(cin, cout, k, h, w, stride, new)
    for values, post in ((before, post_values(x_zp0, y_zp0, relu0)), (after, post_values(x_zp, y_zp, relu))):
        for key, fields in post.items():
            values[key].update(fields)
    for (prefix, entry), fields in after.items():
        start = next(v for s, v in sections.items() if s.startswith(prefix))[0]
        entry_size, regs = layouts[dict(D.SECTIONS)[prefix]]
        for key, value in fields.items():
            reg, field = key.split(".")
            _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
            width, pos = next((n, b) for f, n, b in members if f == field)
            at = start + entry * entry_size + reg_off
            word = int.from_bytes(data[at:at + reg_size], "little")
            have = (word >> pos) & ((1 << width) - 1)
            if have != before[(prefix, entry)][key]:
                raise ValueError("template does not follow the rule for %s entry %d %s: holds 0x%x, rule gives 0x%x" % (
                    prefix, entry, key, have, before[(prefix, entry)][key]))
            assert 0 <= value < 1 << width, key
            word = (word & ~(((1 << width) - 1) << pos)) | value << pos
            data[at:at + reg_size] = word.to_bytes(reg_size, "little")
    # DMA descriptors and metadata: the fp16 list, with 8 instead of 16 bits per element in the strides
    metadata_bits = {b + off for b in T.META_IN + T.META_OUT for off in (0, 8, 16)}

    def others(shape_h, shape_w, s, p):
        for section, off, size, value in T.other_values(cin, cout, shape_h, shape_w, s, p):
            yield section, off, size, value // 2 if section == "MetadataSection" and off in metadata_bits else value

    for (section, off, size, was), (_, _, _, value) in zip(others(h0, w0, stride0, old), others(h, w, stride, new)):
        put(sections[section][0] + off, size, was, value, "%s+%d" % (section, off))
    # per output channel a 16-byte record: weight address, 0xffffff, fp32 multiplier, fp32 bias
    constant = sections["buffer.Constant.0.constant"][0]
    if q is not None:
        mult, bias = channel_records(q, cout)
    for o in range(cout):
        at = constant + 320 + 16 * o
        word, mark = struct.unpack_from("<II", data, at)
        if not old["w"] <= word < old["w"] + old["weight_bytes"] or mark != 0xFFFFFF:
            raise ValueError("weight record %d is not as expected: 0x%x 0x%x" % (o, word, mark))
        struct.pack_into("<I", data, at, word + new["w"] - old["w"])
        if q is not None:
            data[at + 8:at + 16] = mult[o].tobytes() + bias[o].tobytes()
    if q is not None and q.get("weights") is not None:
        weights = np.asarray(q["weights"])
        if weights.shape != (cout, cin, k, k) or weights.dtype != np.int8:
            raise ValueError("weights must be int8 %s, got %s %s" % ((cout, cin, k, k), weights.dtype, weights.shape))
        # after the records: output channel, then kernel tap, then input channel, stored with an offset of 128
        block = (np.ascontiguousarray(weights.transpose(0, 2, 3, 1)).view(np.uint8) ^ 0x80).tobytes()
        start = constant + 320 + 256 * (cout // 16)
        if sections["buffer.Constant.0.constant"][1] != 320 + 256 * (cout // 16) + len(block):
            raise ValueError("constant buffer is not the size of dense weights")
        data[start:start + len(block)] = block
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    strings = struct.unpack_from("<Q", data, shoff + 64 * shstr + 24)[0]
    sizes = {"io.NetworkInput.0": "in_bytes", "io.NetworkOutput.0": "out_bytes", "buffer.CMX_NN.0": "end"}
    for i in range(shnum):
        name_off = struct.unpack_from("<I", data, shoff + 64 * i)[0]
        name = bytes(data[strings + name_off:data.index(b"\0", strings + name_off)]).decode(errors="replace")
        if name in sizes:
            put(shoff + 64 * i + 32, 8, old[sizes[name]], new[sizes[name]], "size of " + name)
    for symtab, key in (("symtab.io.NetworkInput", "in_bytes"), ("symtab.io.NetworkOutput", "out_bytes")):
        put(sections[symtab][0] + 24 + 16, 8, old[key], new[key], "symbol size in " + symtab)
    return bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template")
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=1, choices=[1, 2])
    ap.add_argument("--relu", action="store_true")
    ap.add_argument("--quant", help=".npz with the new quantization (see above)")
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    args = ap.parse_args()
    q = dict(np.load(args.quant)) if args.quant else None
    blob = retarget(args.template, args.height, args.width, D.load_layouts(args.compiler_src), args.stride, q, args.relu)
    open(args.out, "wb").write(blob)


if __name__ == "__main__":
    main()
