"""Retarget a compiled single-conv NPU 5 blob to a new input height and width without running the compiler.

Scope: one Conv (no bias, no activation), odd square kernel, "same" padding, stride 1, cin and cout multiples of 16, fp16
I/O, height and width multiples of 16. The whole conv stays one task, including at sizes where the compiler would split
it. The template is a blob the
compiler made for the same cin, cout, kernel and weights at any such size. Everything else is rewritten here: the DPU
descriptors, the DMA descriptors, the on-chip placement, the per-channel weight addresses, the graph metadata and the
buffer sizes. Every value is first computed for the template's own size and must equal what the template holds.

`perf.metrics` (compiler estimates) is left as it was in the template.

Usage:
  NPU_COMPILER_SRC=... python retarget_conv.py TEMPLATE.blob HEIGHT WIDTH OUT.blob
Needs a checkout of Intel's npu_compiler for the register names (see decode_dpu.py).
"""
import argparse
import os
import struct

import decode_dpu as D

CMX = 0x40200000  # device address of on-chip memory, as DMA descriptors and weight records see it
HEAP = 0x18000  # first on-chip offset the compiler allocates from
MAX_END = 0x100000  # conservative bound on on-chip use; the compiler itself splits the work long before this
DMA_BYTES = 224
# byte offsets in MetadataSection, found by comparing compiled blobs of different sizes
META_IN, META_OUT = (632, 1464), (1048, 1880)
META_HW = (10560, 19376)


def shape_of(dec):
    """(cin, cout, kernel, height, width) as the conv task (invariant entry 1) of a template states them."""
    v = next(v for (s, i), v in dec.items() if s.startswith("task.dpu.invariant") and i == 1)
    return (v["tensor_size1.tensor_size_z"], v["te_dim0.te_dim_z"] + 1, v["kernel_pad_cfg.kernel_x"],
            v["tensor_size0.tensor_size_y"], v["tensor_size0.tensor_size_x"])


def placement(cin, cout, k, h, w):
    """On-chip offsets of the weights, the input, the reordered input and the output, and the buffer sizes."""
    rows = -(-cin * k * k // 16) * 16
    weights = 2 * cout * rows + 256 * (cout // 16)
    inp, out = 2 * cin * h * w, 2 * cout * h * w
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


def dpu_values(cin, cout, h, w, p):
    """{(section, entry): {"register.field": value}} for everything that depends on the size or the placement."""
    act = lambda addr, first: {"act_offset%d.act_offset%d" % (i, i): addr for i in range(first, 4)}  # noqa: E731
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
            "tensor_size0.tensor_size_x": w, "tensor_size0.tensor_size_y": h, "te_dim0.te_dim_y": h - 1,
            "te_dim1.te_dim_x": w - 1, **act(p["mid"], 0), "odu_ac_base.ac_base": p["out"] >> 4},
        ("task.dpu.variant", 1): {
            "workload_size0.workload_size_x": w, "workload_size0.workload_size_y": h, "te_end0.te_end_y": h - 1,
            "te_end1.te_end_x": w - 1, "weight_start.weight_start": p["w"]},
    }


def other_values(cin, cout, h, w, p):
    """[(section, byte offset, size, value)] for DMA descriptors and graph metadata."""
    def dma(section, desc, byte, value, size=8):
        return (section, desc * DMA_BYTES + byte, size, value)

    both = lambda n: n | n << 32  # noqa: E731  (source and destination width)
    out = [
        dma("task.dma.0.0", 5, 24, both(p["in_bytes"])), dma("task.dma.0.0", 5, 48, CMX + p["inp"]),
        dma("task.dma.0.1", 0, 24, both(p["out_bytes"])), dma("task.dma.0.1", 0, 40, CMX + p["out"]),
        dma("task.dma.1.0", 0, 48, CMX + p["w"]),
    ]
    for bases, channels in ((META_IN, cin), (META_OUT, cout)):
        for b in bases:  # total, per-channel-plane and per-row strides in bits, then (height, width)
            out += [("MetadataSection", b, 8, h * w * channels * 16), ("MetadataSection", b + 8, 8, h * w * 16),
                    ("MetadataSection", b + 16, 8, w * 16), ("MetadataSection", b + 72, 8, h | w << 32)]
    for b in META_HW:
        out += [("MetadataSection", b, 8, h), ("MetadataSection", b + 8, 8, w)]
    return out


def retarget(path, h, w, layouts):
    """Return the bytes of the blob at `path` retargeted to height `h` and width `w`."""
    template = open(path, "rb").read()
    dec = D.decode(path, layouts)
    cin, cout, k, h0, w0 = shape_of(dec)
    if cin % 16 or cout % 16 or h % 16 or w % 16 or h0 % 16 or w0 % 16:
        raise ValueError("cin, cout, height and width must be multiples of 16")
    old, new = placement(cin, cout, k, h0, w0), placement(cin, cout, k, h, w)
    if new["end"] > MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    sections = D.elf_sections(template)
    data = bytearray(template)

    def put(at, size, before, after, what):
        found = int.from_bytes(data[at:at + size], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + size] = after.to_bytes(size, "little")

    before, after = dpu_values(cin, cout, h0, w0, old), dpu_values(cin, cout, h, w, new)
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
    for (section, off, size, was), (_, _, _, value) in zip(other_values(cin, cout, h0, w0, old),
                                                          other_values(cin, cout, h, w, new)):
        put(sections[section][0] + off, size, was, value, "%s+%d" % (section, off))
    # each output channel has a record whose first word is the on-chip address of its weights
    constant = sections["buffer.Constant.0.constant"][0]
    for o in range(cout):
        at = constant + 320 + 256 * (o // 16) + 16 * (o % 16)
        word = int.from_bytes(data[at:at + 4], "little")
        if not old["w"] <= word < old["w"] + old["weight_bytes"]:
            raise ValueError("weight record %d points outside the weight block: 0x%x" % (o, word))
        data[at:at + 4] = (word + new["w"] - old["w"]).to_bytes(4, "little")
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
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    args = ap.parse_args()
    layouts = D.load_layouts(args.compiler_src)
    blob = retarget(args.template, args.height, args.width, layouts)
    open(args.out, "wb").write(blob)


if __name__ == "__main__":
    main()
