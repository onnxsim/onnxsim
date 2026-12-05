"""Retarget a compiled single-conv NPU 5 blob to a new input height and width, stride, weights, bias and Relu without
running the compiler.

Scope: one Conv, optionally followed by Relu, odd square kernel, padding k // 2, stride 1 or 2, cin and cout multiples of
16, fp16 I/O, height and width multiples of 16. The whole conv stays one task, including at sizes where the compiler would
split it. The template is a blob the compiler made for the same cin, cout and kernel, at any such size, with or without
bias, Relu or stride 2. Everything else is rewritten here: the DPU descriptors, the DMA descriptors, the on-chip placement,
the weights, biases and per-channel weight addresses, the graph metadata and the buffer sizes. Every size-dependent value
is first computed for the template's own shape and must equal what the template holds.

`perf.metrics` (compiler estimates) is left as it was in the template.

Usage:
  NPU_COMPILER_SRC=... python retarget_conv.py TEMPLATE.blob HEIGHT WIDTH OUT.blob [--stride 2] [--relu]
      [--weights W.npy] [--bias B.npy]
The output has the given stride (default 1), Relu only with --relu, a bias only with --bias, and the template's weights
unless --weights is given.
Needs a checkout of Intel's npu_compiler for the register names (see decode_dpu.py).
"""
import argparse
import os
import struct

import decode_dpu as D
import numpy as np

CMX = 0x40200000  # device address of on-chip memory, as DMA descriptors and weight records see it
HEAP = 0x18000  # first on-chip offset the compiler allocates from
# bound on on-chip use. NPU 5020 has 2 MB, of which the compiler's workspace ends 1 KB short; this is the highest end the
# device runs here have reached (cap_verify.py, add_verify.py)
MAX_END = 0x1FC000
DMA_BYTES = 224
# byte offsets in MetadataSection, found by comparing compiled blobs of different sizes
META_IN, META_OUT = (632, 1464), (1048, 1880)
META_HW = (10560, 19376)


def shape_of(dec):
    """(cin, cout, kernel, height, width, stride) as the conv task (invariant entry 1) of a template states them."""
    v = next(v for (s, i), v in dec.items() if s.startswith("task.dpu.invariant") and i == 1)
    return (v["tensor_size1.tensor_size_z"], v["te_dim0.te_dim_z"] + 1, v["kernel_pad_cfg.kernel_x"],
            v["tensor_size0.tensor_size_y"], v["tensor_size0.tensor_size_x"], v["tensor_mode.stride"] + 1)


def placement(cin, cout, k, h, w, stride):
    """On-chip offsets of the weights, the input, the reordered input and the output, and the buffer sizes."""
    rows = -(-cin * k * k // 16) * 16
    weights = 2 * cout * rows + 256 * (cout // 16)
    inp, out = 2 * cin * h * w, 2 * cout * (h // stride) * (w // stride)
    if weights > inp:
        a_w, a_in, a_mid = HEAP, HEAP + weights, HEAP + weights + inp
        top = a_mid + inp
    else:
        a_in, a_mid, a_w = HEAP, HEAP + inp, HEAP + 2 * inp
        top = a_w + weights
    # the input is dead once entry 0 has copied it, so an output that fits takes its place
    a_out = a_in if out <= inp else top
    return dict(weight_bytes=weights, w=a_w, inp=a_in, mid=a_mid, out=a_out, in_bytes=inp, out_bytes=out,
                end=max(top, a_out + out))


def dpu_values(cin, cout, k, h, w, stride, p):
    """{(section, entry): {"register.field": value}} for everything that depends on the size or the placement."""
    act = lambda addr, first: {"act_offset%d.act_offset%d" % (i, i): addr for i in range(first, 4)}  # noqa: E731
    ho, wo, pad = h // stride, w // stride, k // 2
    far = lambda size, out: max(0, (out - 1) * stride + k - size - pad)  # noqa: E731  (far-side padding a window reaches)
    reach = lambda size, out: min(size, (out - 1) * stride + k - pad)  # noqa: E731  (input extent any window reads)
    return {
        # entry 0 feeds the conv: it sees the input as (x = height, y = channels, z = width)
        ("task.dpu.invariant", 0): {
            "tensor_size0.tensor_size_x": h, "tensor_size1.tensor_size_z": w, "tensor_start.tensor_start": p["inp"] >> 4,
            **act(p["inp"], 1), "te_dim0.te_dim_z": w - 1, "te_dim1.te_dim_x": h - 1,
            "odu_ac_base.ac_base": p["mid"] >> 4},
        ("task.dpu.variant", 0): {
            "workload_size0.workload_size_x": h, "workload_size1.workload_size_z": w, "te_end0.te_end_z": w - 1,
            "te_end1.te_end_x": h - 1, "weight_size.weight_size": h * w * cin, "weight_num.weight_num": w,
            "weight_start.weight_start": p["inp"] >> 4},
        # entry 1 is the conv
        ("task.dpu.invariant", 1): {
            "tensor_size0.tensor_size_x": w, "tensor_size0.tensor_size_y": h, "tensor_mode.stride": stride - 1,
            "te_dim0.te_dim_y": ho - 1, "te_dim1.te_dim_x": wo - 1, **act(p["mid"], 0), "odu_ac_base.ac_base": p["out"] >> 4,
            # "superdense" output, needed when the innermost output dimension (the width) is not a multiple of 16
            "odu_cfg.mode": int(wo % 16 != 0)},
        ("task.dpu.variant", 1): {
            "workload_size0.workload_size_x": reach(w, wo), "workload_size0.workload_size_y": reach(h, ho),
            "te_end0.te_end_y": ho - 1,
            "te_end1.te_end_x": wo - 1, "weight_start.weight_start": p["w"], "workload_size1.pad_count_up": pad,
            "workload_size1.pad_count_left": pad, "workload_size1.pad_count_down": far(h, ho),
            "workload_size1.pad_count_right": far(w, wo)},
    }


def post_values(bias, relu):
    """The post-processing fields of the conv task. They do not depend on the shape."""
    return {("task.dpu.invariant", 1): {
        "ppe_scale_ctrl.ppe_fp_scale_override": int(not bias), "ppe_fp_scale.ppe_fp_scale": 0 if bias else 0x3F800000,
        "ppe_scale_lclamp.ppe_fp_scale_lclamp": 0 if relu else 0xFF7FFFFF,
        "ppe_fp_prelu.ppe_fp_prelu": 0x80000000 if relu else 0x3F800000}}


def other_values(cin, cout, h, w, stride, p):
    """[(section, byte offset, size, value)] for DMA descriptors and graph metadata."""
    def dma(section, desc, byte, value, size=8):
        return (section, desc * DMA_BYTES + byte, size, value)

    both = lambda n: n | n << 32  # noqa: E731  (source and destination width)
    out = [
        dma("task.dma.0.0", 5, 24, both(p["in_bytes"])), dma("task.dma.0.0", 5, 48, CMX + p["inp"]),
        dma("task.dma.0.1", 0, 24, both(p["out_bytes"])), dma("task.dma.0.1", 0, 40, CMX + p["out"]),
        dma("task.dma.1.0", 0, 48, CMX + p["w"]),
    ]
    ho, wo = h // stride, w // stride
    for bases, shape_at, channels, rows, cols in ((META_IN, META_HW[0], cin, h, w), (META_OUT, META_HW[1], cout, ho, wo)):
        for b in bases:  # total, per-channel-plane and per-row strides in bits, then (height, width)
            out += [("MetadataSection", b, 8, rows * cols * channels * 16), ("MetadataSection", b + 8, 8, rows * cols * 16),
                    ("MetadataSection", b + 16, 8, cols * 16), ("MetadataSection", b + 72, 8, rows | cols << 32)]
        out += [("MetadataSection", shape_at, 8, rows), ("MetadataSection", shape_at + 8, 8, cols)]
    return out


def retarget(path, h, w, layouts, stride=1, weights=None, bias=None, relu=False):
    """Return the bytes of the blob at `path` for input height `h` and width `w`. `weights` is (cout, cin, k, k) or None to
    keep the template's; `bias` is (cout,) or None for no bias."""
    template = open(path, "rb").read()
    dec = D.decode(path, layouts)
    cin, cout, k, h0, w0, stride0 = shape_of(dec)
    if cin % 16 or cout % 16 or h % 16 or w % 16 or h0 % 16 or w0 % 16:
        raise ValueError("cin, cout, height and width must be multiples of 16")
    if stride not in (1, 2) or stride0 not in (1, 2):
        raise ValueError("stride must be 1 or 2")
    conv_task = dec[next(key for key in dec if key[0].startswith("task.dpu.invariant") and key[1] == 1)]
    bias0 = not conv_task["ppe_scale_ctrl.ppe_fp_scale_override"]
    relu0 = conv_task["ppe_scale_lclamp.ppe_fp_scale_lclamp"] == 0
    old, new = placement(cin, cout, k, h0, w0, stride0), placement(cin, cout, k, h, w, stride)
    if new["end"] > MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    sections = D.elf_sections(template)
    data = bytearray(template)

    def put(at, size, before, after, what):
        found = int.from_bytes(data[at:at + size], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + size] = after.to_bytes(size, "little")

    before, after = dpu_values(cin, cout, k, h0, w0, stride0, old), dpu_values(cin, cout, k, h, w, stride, new)
    for values, post in ((before, post_values(bias0, relu0)), (after, post_values(bias is not None, relu))):
        for key, fields in post.items():
            values[key].update(fields)
    for (prefix, entry), fields in after.items():
        start = next(v for s, v in sections.items() if s.startswith(prefix))[0]
        entry_size, regs = layouts[dict(D.SECTIONS)[prefix]]
        for key, value in fields.items():
            reg, field = key.split(".")
            _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
            width, pos = next((n, q) for f, n, q in members if f == field)
            at = start + entry * entry_size + reg_off
            word = int.from_bytes(data[at:at + reg_size], "little")
            have = (word >> pos) & ((1 << width) - 1)
            if have != before[(prefix, entry)][key]:
                raise ValueError("template does not follow the rule for %s entry %d %s: holds 0x%x, rule gives 0x%x" % (
                    prefix, entry, key, have, before[(prefix, entry)][key]))
            assert 0 <= value < 1 << width, key
            word = (word & ~(((1 << width) - 1) << pos)) | value << pos
            data[at:at + reg_size] = word.to_bytes(reg_size, "little")
    for (section, off, size, was), (_, _, _, value) in zip(other_values(cin, cout, h0, w0, stride0, old),
                                                          other_values(cin, cout, h, w, stride, new)):
        put(sections[section][0] + off, size, was, value, "%s+%d" % (section, off))
    # each output channel has a record whose first word is the on-chip address of its weights
    constant = sections["buffer.Constant.0.constant"][0]
    for o in range(cout):
        at = constant + 320 + 256 * (o // 16) + 16 * (o % 16)
        word = int.from_bytes(data[at:at + 4], "little")
        if not old["w"] <= word < old["w"] + old["weight_bytes"]:
            raise ValueError("weight record %d points outside the weight block: 0x%x" % (o, word))
        data[at:at + 4] = (word + new["w"] - old["w"]).to_bytes(4, "little")
        data[at + 12:at + 16] = struct.pack("<f", 0.0 if bias is None else float(bias[o]))
    if weights is not None:
        if weights.shape != (cout, cin, k, k):
            raise ValueError("weights must be %s, got %s" % ((cout, cin, k, k), weights.shape))
        # after the 320-byte head and 256 bytes of records per 16 channels: output channel, then kernel tap, then input channel
        block = np.ascontiguousarray(weights.transpose(0, 2, 3, 1), np.float16).tobytes()
        start = constant + 320 + 256 * (cout // 16)
        data[start:start + len(block)] = block
    # section header sizes of the buffers
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    strings = struct.unpack_from("<Q", data, shoff + 64 * shstr + 24)[0]
    sizes = {"io.NetworkInput.0": "in_bytes", "io.NetworkOutput.0": "out_bytes", "buffer.CMX_NN.0": "end"}
    for i in range(shnum):
        name_off = struct.unpack_from("<I", data, shoff + 64 * i)[0]
        name = bytes(data[strings + name_off:data.index(b"\0", strings + name_off)]).decode(errors="replace")
        if name in sizes:
            put(shoff + 64 * i + 32, 8, old[sizes[name]], new[sizes[name]], "size of " + name)
    # the size of the one symbol in each I/O symbol table (24-byte entries, the first one empty; size at byte 16)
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
    ap.add_argument("--weights", help=".npy, (cout, cin, k, k)")
    ap.add_argument("--bias", help=".npy, (cout,)")
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    args = ap.parse_args()
    layouts = D.load_layouts(args.compiler_src)
    blob = retarget(args.template, args.height, args.width, layouts, args.stride,
                    np.load(args.weights) if args.weights else None, np.load(args.bias) if args.bias else None, args.relu)
    open(args.out, "wb").write(blob)


if __name__ == "__main__":
    main()
