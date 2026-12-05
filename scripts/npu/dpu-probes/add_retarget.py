"""Retarget a compiled elementwise Add (optionally Add + Relu) NPU 5 blob to a new shape without running the compiler.

The compiler runs this Add as a single DPU task with no weights: one operand is the task's activation input and the other
is read through the weight pointer. Scope: two fp16 inputs and an fp16 output of the same shape (1, C, H, W), no
broadcasting, with W or C a multiple of 16. The template is a blob the compiler made for any such shape that it did not
split (one DPU task, one output transfer, output in its own on-chip buffer), with or without Relu. Every size-dependent
value is first computed for the template's own shape and must equal what the template holds.

`perf.metrics` (compiler estimates) is left as it was in the template.

Usage:
  NPU_COMPILER_SRC=... python add_retarget.py TEMPLATE.blob CHANNELS HEIGHT WIDTH OUT.blob [--relu]
The output has Relu only with --relu.
"""
import argparse
import os
import struct

import decode_dpu as D

CMX = 0x40200000  # device address of on-chip memory, as DMA descriptors see it
HEAP = 0x18000  # first on-chip offset the compiler allocates from
CMX_END = 0x1FC000  # highest on-chip end seen in a compiled Add; at 0x200000 the compiler splits the task
DMA_BYTES = 224
# byte offsets in MetadataSection: the two copies of (input a, input b, output), and the three (C, H, W) records
META_TENSORS = (632, 1016, 1432, 1848, 2232, 2648)
META_CHW = (11320, 20104, 28920)


def shape_of(blob):
    """(channels, height, width) as the metadata of a template states them."""
    start = D.elf_sections(blob)["MetadataSection"][0]
    return struct.unpack_from("<QQQ", blob, start + META_CHW[0])


def view(c, h, w):
    """The (y, x, z) shape the DPU task is given: a reinterpretation of the flat (C, H, W) buffer whose innermost extent z
    is a multiple of 16."""
    if w % 16 == 0:
        return c, h, w
    if c % 16 == 0:
        return h, w, c
    raise ValueError("width or channels must be a multiple of 16")


def placement(c, h, w):
    """On-chip offsets of the two inputs and the output, and the buffer sizes. The output gets its own buffer if three fit,
    and otherwise overwrites the first input."""
    size = 2 * c * h * w
    step = -(-size // 64) * 64  # on-chip buffers start on 64-byte boundaries
    a, b = HEAP, HEAP + step
    if b + size > CMX_END:
        raise ValueError("the two inputs need on-chip memory up to 0x%x, past 0x%x" % (b + size, CMX_END))
    out = b + step if b + step + size <= CMX_END else a
    return dict(size=size, a=a, b=b, out=out, end=max(b + size, out + size))


def dpu_values(c, h, w, p, relu):
    y, x, z = view(c, h, w)
    return {
        "task.dpu.invariant": {
            "tensor_size0.tensor_size_x": x, "tensor_size0.tensor_size_y": y, "tensor_size1.tensor_size_z": z,
            "tensor_start.tensor_start": p["a"] >> 4, "act_offset1.act_offset1": p["a"], "act_offset2.act_offset2": p["a"],
            "act_offset3.act_offset3": p["a"], "te_dim0.te_dim_y": y - 1, "te_dim0.te_dim_z": z - 1,
            "te_dim1.te_dim_x": x - 1, "odu_ac_base.ac_base": p["out"] >> 4,
            "ppe_scale_lclamp.ppe_fp_scale_lclamp": 0 if relu else 0xFF7FFFFF,
            "ppe_fp_prelu.ppe_fp_prelu": 0x80000000 if relu else 0x3F800000},
        "task.dpu.variant": {
            "workload_size0.workload_size_x": x, "workload_size0.workload_size_y": y, "workload_size1.workload_size_z": z,
            "te_end0.te_end_y": y - 1, "te_end0.te_end_z": z - 1, "te_end1.te_end_x": x - 1,
            # the second operand is addressed as if it were weights
            "weight_size.weight_size": c * h * w, "weight_num.weight_num": z, "weight_start.weight_start": p["b"] >> 4},
    }


def other_values(c, h, w, p):
    """[(section, byte offset, size, value)] for DMA descriptors and graph metadata."""
    def dma(section, desc, byte, value):
        return (section, desc * DMA_BYTES + byte, 8, value)

    both = p["size"] | p["size"] << 32  # source and destination width
    out = [
        dma("task.dma.0.0", 5, 24, both), dma("task.dma.0.0", 5, 48, CMX + p["a"]),
        dma("task.dma.1.0", 0, 24, both), dma("task.dma.1.0", 0, 48, CMX + p["b"]),
        dma("task.dma.0.1", 0, 24, both), dma("task.dma.0.1", 0, 40, CMX + p["out"]),
    ]
    for b in META_TENSORS:  # total, per-channel-plane and per-row strides in bits, then (1, C) and (H, W)
        out += [("MetadataSection", b, 8, c * h * w * 16), ("MetadataSection", b + 8, 8, h * w * 16),
                ("MetadataSection", b + 16, 8, w * 16), ("MetadataSection", b + 64, 8, 1 | c << 32),
                ("MetadataSection", b + 72, 8, h | w << 32)]
    for b in META_CHW:
        out += [("MetadataSection", b, 8, c), ("MetadataSection", b + 8, 8, h), ("MetadataSection", b + 16, 8, w)]
    return out


def retarget(path, c, h, w, layouts, relu=False):
    """Return the bytes of the Add blob at `path` for inputs of shape (1, c, h, w)."""
    template = open(path, "rb").read()
    sections = D.elf_sections(template)
    dpu = {prefix: next(v for s, v in sections.items() if s.startswith(prefix)) for prefix, _ in D.SECTIONS}
    for prefix, mapped in D.SECTIONS:
        if dpu[prefix][1] != layouts[mapped][0]:
            raise ValueError("template has more than one DPU task")
    if "task.dma.1.0" not in sections or "task.dma.1.1" in sections:
        raise ValueError("template does not have one load per operand and one output transfer")
    c0, h0, w0 = shape_of(template)
    old, new = placement(c0, h0, w0), placement(c, h, w)
    if old["out"] == old["a"]:
        raise ValueError("template overwrites its first input")
    dec = D.decode(path, layouts)
    inv = next(v for (s, _), v in dec.items() if s.startswith("task.dpu.invariant"))
    relu0 = inv["ppe_scale_lclamp.ppe_fp_scale_lclamp"] == 0
    data = bytearray(template)
    before, after = dpu_values(c0, h0, w0, old, relu0), dpu_values(c, h, w, new, relu)
    for prefix, mapped in D.SECTIONS:
        start = dpu[prefix][0]
        regs = layouts[mapped][1]
        for key, value in after[prefix].items():
            reg, field = key.split(".")
            _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
            width, pos = next((n, q) for f, n, q in members if f == field)
            at = start + reg_off
            word = int.from_bytes(data[at:at + reg_size], "little")
            have = (word >> pos) & ((1 << width) - 1)
            if have != before[prefix][key]:
                raise ValueError("template does not follow the rule for %s %s: holds 0x%x, rule gives 0x%x" % (
                    prefix, key, have, before[prefix][key]))
            if not 0 <= value < 1 << width:
                raise ValueError("%s = %d does not fit its %d-bit field" % (key, value, width))
            word = (word & ~(((1 << width) - 1) << pos)) | value << pos
            data[at:at + reg_size] = word.to_bytes(reg_size, "little")

    def put(at, size, was, value, what):
        found = int.from_bytes(data[at:at + size], "little")
        if found != was:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, was))
        data[at:at + size] = value.to_bytes(size, "little")

    for (section, off, size, was), (_, _, _, value) in zip(other_values(c0, h0, w0, old), other_values(c, h, w, new)):
        put(sections[section][0] + off, size, was, value, "%s+%d" % (section, off))
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    strings = struct.unpack_from("<Q", data, shoff + 64 * shstr + 24)[0]
    sizes = {"io.NetworkInput.0": "size", "io.NetworkInput.1": "size", "io.NetworkOutput.0": "size", "buffer.CMX_NN.0": "end"}
    for i in range(shnum):
        name_off = struct.unpack_from("<I", data, shoff + 64 * i)[0]
        name = bytes(data[strings + name_off:data.index(b"\0", strings + name_off)]).decode(errors="replace")
        if name in sizes:
            put(shoff + 64 * i + 32, 8, old[sizes[name]], new[sizes[name]], "size of " + name)
    # symbol sizes in the I/O symbol tables (24-byte entries, the first one empty; size at byte 16)
    for symtab, count in (("symtab.io.NetworkInput", 2), ("symtab.io.NetworkOutput", 1)):
        for n in range(1, count + 1):
            put(sections[symtab][0] + 24 * n + 16, 8, old["size"], new["size"], "symbol size in " + symtab)
    return bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template")
    ap.add_argument("channels", type=int)
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("out")
    ap.add_argument("--relu", action="store_true")
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    args = ap.parse_args()
    layouts = D.load_layouts(args.compiler_src)
    blob = retarget(args.template, args.channels, args.height, args.width, layouts, args.relu)
    open(args.out, "wb").write(blob)


if __name__ == "__main__":
    main()
