"""Retarget a compiled NPU 5 blob holding two convs to a new input height and width, strides, weights, biases and Relus
without running the compiler, with our own on-chip placement and our own barrier dependency for the second weight load.

The template is a blob the compiler made for Conv -> [Relu] -> Conv -> [Relu] with the same channel counts and kernels:
three DPU tasks (input reorder, conv, conv), the first conv reading the reordered input and the second reading the first
conv's output in place on chip. Task order is held in six barriers:

  B0 start       -> first weight DMA
  B1 input DMA   -> reorder task
  B2 reorder task, first weight DMA   -> conv 1 [, second weight DMA if its target overlaps the input]
  B3 conv 1, second weight DMA        -> conv 2
  B4 conv 2      -> output DMA
  B5 output DMA  -> end

The only edge that depends on placement is "second weight DMA waits for B2". We choose the placement, then set that DMA's
wait mask and B2's consumer count (in program.managedBarrier and in the copy in the constant buffer) to match.

Scope: as retarget_conv.py (odd square kernel, padding k // 2, stride 1 or 2, channels multiple of 16, fp16 I/O); height and
width, also after each stride, multiples of 16; template and result each one DMA for input, output and each weight block.

Usage:
  NPU_COMPILER_SRC=... python chain_retarget.py TEMPLATE.blob HEIGHT WIDTH OUT.blob [--strides 1 1] [--relu1] [--relu2]
      [--weights1 W1.npy] [--weights2 W2.npy] [--bias1 B1.npy] [--bias2 B2.npy] [--serialize]
--serialize makes the second weight DMA wait for B2 even when its target does not overlap the input.
"""
import argparse
import os
import struct

import chain_decode as C
import decode_dpu as D
import numpy as np
import retarget_conv as T

CMX, HEAP, DMA = T.CMX, T.HEAP, T.DMA_BYTES
MAX_END = 0x100000  # chains were not run with placements past this; single convs go higher (retarget_conv.MAX_END)
B2 = 2
# the two forms the compiler produced: the second weight DMA on the first DMA engine after the input, or on the second
# engine after the first weights. {descriptors per DMA section: (section, index) of the second weight DMA}
FORMS = {(7, 1, 1): ("task.dma.0.0", 6), (6, 1, 2): ("task.dma.1.0", 1)}
INV, VAR = "task.dpu.invariant", "task.dpu.variant"


class Shape:
    def __init__(self, c, k, h, w, s):
        self.c, self.k, self.h, self.w, self.s = c, k, h, w, s
        self.h1, self.w1 = h // s[0], w // s[0]
        self.h2, self.w2 = self.h1 // s[1], self.w1 // s[1]
        if any(x % 16 for x in (*c, h, w, self.h1, self.w1, self.h2, self.w2)):
            raise ValueError("channels, heights and widths (also after each stride) must be multiples of 16")
        wb = lambda ci, co, kk: 2 * co * (-(-ci * kk * kk // 16) * 16) + 256 * (co // 16)  # noqa: E731
        self.size = dict(inp=2 * c[0] * h * w, mid=2 * c[0] * h * w, o1=2 * c[1] * self.h1 * self.w1,
                         o2=2 * c[2] * self.h2 * self.w2, wt1=wb(c[0], c[1], k[0]), wt2=wb(c[1], c[2], k[1]))


def overlaps(a, an, b, bn):
    return a < b + bn and b < a + an


def best_fit(size, busy, top):
    """Smallest hole between the `busy` (address, size) spans that holds `size` bytes; above all of them if none does."""
    holes, at = [], HEAP
    for a, n in sorted(busy):
        if a - at >= size:
            holes.append((a - at, at))
        at = max(at, a + n)
    return min(holes)[1] if holes else at


def place(sh, serialize=False):
    """Our on-chip placement. Returns addresses, the end of use, and whether the second weight DMA must wait for B2."""
    n = sh.size
    p, at = {}, HEAP
    if n["wt1"] > n["inp"]:
        order = (["wt2"] if n["wt2"] > n["wt1"] else []) + ["wt1", "inp", "mid"]
    else:
        order = ["inp", "mid", "wt1"]
    for name in order:
        p[name] = at
        at += n[name]
    span = lambda *names: [(p[x], n[x]) for x in names]  # noqa: E731
    # the input is dead once the reorder task has run (B2), which conv 1 waits for
    p["o1"] = p["inp"] if n["o1"] <= n["inp"] else at
    if "wt2" not in p:  # loaded while conv 1 runs: must miss the reordered input, weights 1 and output 1
        p["wt2"] = best_fit(n["wt2"], span("mid", "wt1", "o1"), at)
    # conv 2 reads output 1 and weights 2; everything else is dead
    p["o2"] = best_fit(n["o2"], span("o1", "wt2"), at)
    p["end"] = max(p[x] + n[x] for x in n)
    p["wait"] = int(serialize or overlaps(p["wt2"], n["wt2"], p["inp"], n["inp"]))
    return p


def check_placement(sh, p):
    """Raise unless no two buffers that are alive at the same time overlap, given the barriers."""
    n = sh.size
    bad = [("inp", "mid"), ("inp", "wt1"), ("mid", "wt1"), ("mid", "o1"), ("wt1", "o1"), ("wt2", "mid"), ("wt2", "wt1"),
           ("wt2", "o1"), ("o2", "o1"), ("o2", "wt2")]
    if not p["wait"]:
        bad.append(("wt2", "inp"))
    for a, b in bad:
        if overlaps(p[a], n[a], p[b], n[b]):
            raise ValueError("placement: %s overlaps %s" % (a, b))


def dpu_values(sh, p, bias, relu):
    one = T.dpu_values(sh.c[0], sh.c[1], sh.k[0], sh.h, sh.w, sh.s[0],
                       dict(inp=p["inp"], mid=p["mid"], out=p["o1"], w=p["wt1"]))
    two = T.dpu_values(sh.c[1], sh.c[2], sh.k[1], sh.h1, sh.w1, sh.s[1],
                       dict(inp=0, mid=p["o1"], out=p["o2"], w=p["wt2"]))
    one[(INV, 2)], one[(VAR, 2)] = two[(INV, 1)], two[(VAR, 1)]
    for i in (0, 1):
        one[(INV, i + 1)].update(T.post_values(bias[i], relu[i])[(INV, 1)])
    return one


def other_values(sh, p, w2dma):
    """[(section, byte offset, size, value)]: DMA descriptors, barrier counts and graph metadata."""
    both = lambda v: v | v << 32  # noqa: E731
    dma = lambda sec, desc, byte, value: (sec, desc * DMA + byte, 8, value)  # noqa: E731
    out = [
        dma("task.dma.0.0", 5, 24, both(sh.size["inp"])), dma("task.dma.0.0", 5, 48, CMX + p["inp"]),
        dma(*w2dma, 48, CMX + p["wt2"]),
        dma(*w2dma, 72, p["wait"] << B2),
        dma("task.dma.0.1", 0, 24, both(sh.size["o2"])), dma("task.dma.0.1", 0, 40, CMX + p["o2"]),
        dma("task.dma.1.0", 0, 48, CMX + p["wt1"]),
    ]
    counts = 2 | (1 + p["wait"]) << 16  # B2: two producers; conv 1 and possibly the second weight DMA consume it
    out += [("program.managedBarrier", 24 * B2 + 4, 4, counts), ("buffer.Constant.0.constant", 64 + 16 * B2, 4, counts)]
    meta = T.other_values(sh.c[0], sh.c[2], sh.h, sh.w, sh.s[0] * sh.s[1], dict.fromkeys(("in_bytes", "out_bytes", "inp", "out", "w"), 0))
    return out + [v for v in meta if v[0] == "MetadataSection"]


def addend(data, sections, name, offset):
    o, n = sections[name]
    for j in range(n // 24):
        at, _, add = struct.unpack_from("<QQq", data, o + 24 * j)
        if at == offset:
            return add
    raise ValueError("no relocation at %d in %s" % (offset, name))


def read_template(path, layouts):
    """Shape, placement, weight-block offsets in the constant buffer, and post-processing flags of a two-conv blob."""
    data = open(path, "rb").read()
    dec = C.decode(path, layouts)
    sections = D.elf_sections(data)
    counts = {n: sections[n][1] // DMA for n in sections if n.startswith("task.dma.")}
    form = tuple(counts.get("task.dma." + n, 0) for n in ("0.0", "0.1", "1.0"))
    if len(counts) != 3 or form not in FORMS or sections["task.dpu.invariant.0.0"][1] != 3 * 352:
        raise ValueError("template is not a three-task, one-DMA-per-buffer form: %s" % counts)
    w2dma = FORMS[form]
    inv = [dec[("task.dpu.invariant.0.0", i)] for i in range(3)]
    g = lambda d, f: d["%s.%s" % (f[0], f[1])]  # noqa: E731
    first, second = inv[1], inv[2]
    c = (g(first, ("tensor_size1", "tensor_size_z")), g(second, ("tensor_size1", "tensor_size_z")),
         g(second, ("te_dim0", "te_dim_z")) + 1)
    k = tuple(g(v, ("kernel_pad_cfg", "kernel_x")) for v in (first, second))
    s = tuple(g(v, ("tensor_mode", "stride")) + 1 for v in (first, second))
    sh = Shape(c, k, g(first, ("tensor_size0", "tensor_size_y")), g(first, ("tensor_size0", "tensor_size_x")), s)
    d5, d6 = dec[("task.dma.0.0", 5)], dec[w2dma]
    p = dict(inp=d5["dma_dst_addr.dma_dst"] - CMX, wt2=d6["dma_dst_addr.dma_dst"] - CMX,
             wt1=dec[("task.dma.1.0", 0)]["dma_dst_addr.dma_dst"] - CMX,
             mid=inv[0]["odu_ac_base.ac_base"] << 4, o1=inv[1]["odu_ac_base.ac_base"] << 4,
             o2=inv[2]["odu_ac_base.ac_base"] << 4, wait=int(d6["dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower"] != 0))
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    strings = struct.unpack_from("<Q", data, shoff + 64 * shstr + 24)[0]
    headers = {}
    for i in range(shnum):
        off = struct.unpack_from("<I", data, shoff + 64 * i)[0]
        headers[bytes(data[strings + off:data.index(b"\0", strings + off)]).decode(errors="replace")] = shoff + 64 * i
    p["end"] = struct.unpack_from("<Q", data, headers["buffer.CMX_NN.0"] + 32)[0]
    blocks = (addend(data, sections, "rela.task.dma.1.0.symtab", 40),
              addend(data, sections, "rela.%s.symtab" % w2dma[0], w2dma[1] * DMA + 40))
    bias = tuple(not v["ppe_scale_ctrl.ppe_fp_scale_override"] for v in (first, second))
    relu = tuple(v["ppe_scale_lclamp.ppe_fp_scale_lclamp"] == 0 for v in (first, second))
    return data, sections, headers, sh, p, blocks, bias, relu, w2dma


def retarget(path, h, w, layouts, strides=(1, 1), weights=(None, None), bias=(None, None), relu=(False, False),
             serialize=False, own=None):
    """Return the blob bytes. `own` overrides the placement (a dict as place() returns)."""
    template, sections, headers, sh0, old, blocks, bias0, relu0, w2dma = read_template(path, layouts)
    sh = Shape(sh0.c, sh0.k, h, w, tuple(strides))
    new = own or place(sh, serialize)
    check_placement(sh, new)
    if new["end"] > MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    data = bytearray(template)

    def put(at, size, before, after, what):
        found = int.from_bytes(data[at:at + size], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + size] = after.to_bytes(size, "little")

    before = dpu_values(sh0, old, bias0, relu0)
    after = dpu_values(sh, new, [b is not None for b in bias], relu)
    for (prefix, entry), fields in after.items():
        start = sections[prefix + ".0.0"][0]
        entry_size, regs = layouts[dict(C.SECTIONS)[prefix]]
        for key, value in fields.items():
            reg, field = key.split(".")
            _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
            width, pos = next((n, q) for f, n, q in members if f == field)
            at = start + entry * entry_size + reg_off
            word = int.from_bytes(data[at:at + reg_size], "little")
            have = (word >> pos) & ((1 << width) - 1)
            if have != before[(prefix, entry)][key]:
                raise ValueError("template does not follow the rule for %s %d %s: holds 0x%x, rule gives 0x%x" % (
                    prefix, entry, key, have, before[(prefix, entry)][key]))
            assert 0 <= value < 1 << width, key
            word = (word & ~(((1 << width) - 1) << pos)) | value << pos
            data[at:at + reg_size] = word.to_bytes(reg_size, "little")
    for (section, off, size, was), (_, _, _, value) in zip(other_values(sh0, old, w2dma), other_values(sh, new, w2dma)):
        put(sections[section][0] + off, size, was, value, "%s+%d" % (section, off))
    constant = sections["buffer.Constant.0.constant"][0]
    for conv, (name, block) in enumerate(zip(("wt1", "wt2"), blocks)):
        cin, cout, k = sh.c[conv], sh.c[conv + 1], sh.k[conv]
        for o in range(cout):
            at = constant + block + 256 * (o // 16) + 16 * (o % 16)
            word = int.from_bytes(data[at:at + 4], "little")
            if not old[name] <= word < old[name] + sh0.size[name]:
                raise ValueError("conv %d weight record %d points outside its weight block: 0x%x" % (conv + 1, o, word))
            data[at:at + 4] = (word + new[name] - old[name]).to_bytes(4, "little")
            data[at + 12:at + 16] = struct.pack("<f", 0.0 if bias[conv] is None else float(bias[conv][o]))
        if weights[conv] is not None:
            if weights[conv].shape != (cout, cin, k, k):
                raise ValueError("weights %d must be %s" % (conv + 1, (cout, cin, k, k)))
            raw = np.ascontiguousarray(weights[conv].transpose(0, 2, 3, 1), np.float16).tobytes()
            start = constant + block + 256 * (cout // 16)
            data[start:start + len(raw)] = raw
    put(headers["io.NetworkInput.0"] + 32, 8, sh0.size["inp"], sh.size["inp"], "input size")
    put(headers["io.NetworkOutput.0"] + 32, 8, sh0.size["o2"], sh.size["o2"], "output size")
    put(headers["buffer.CMX_NN.0"] + 32, 8, old["end"], new["end"], "on-chip size")
    put(sections["symtab.io.NetworkInput"][0] + 40, 8, sh0.size["inp"], sh.size["inp"], "input symbol size")
    put(sections["symtab.io.NetworkOutput"][0] + 40, 8, sh0.size["o2"], sh.size["o2"], "output symbol size")
    return bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template")
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("out")
    ap.add_argument("--strides", type=int, nargs=2, default=(1, 1), choices=[1, 2])
    for i in "12":
        ap.add_argument("--relu" + i, action="store_true")
        ap.add_argument("--weights" + i)
        ap.add_argument("--bias" + i)
    ap.add_argument("--serialize", action="store_true")
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    a = ap.parse_args()
    load = lambda f: np.load(f) if f else None  # noqa: E731
    blob = retarget(a.template, a.height, a.width, C.load_layouts(a.compiler_src), a.strides,
                    (load(a.weights1), load(a.weights2)), (load(a.bias1), load(a.bias2)), (a.relu1, a.relu2), a.serialize)
    open(a.out, "wb").write(blob)


if __name__ == "__main__":
    main()
