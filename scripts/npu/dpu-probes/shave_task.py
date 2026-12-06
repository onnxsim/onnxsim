"""SHAVE (activation kernel) tasks of a compiled NPU 5 blob, and retargeting a one-kernel blob to another tensor size.

What a SHAVE task is in a blob (read from the driver compiler's blobs of Swish, Sigmoid * x, on fp16 [1, S, N]):

- `shave.text` is the kernel's code (`task.shave.range.*`: kernel_entry 0x1D000000, code_size, and a relocation to the
  text), `shave.data` its data, `shave.runtime` the SHAVE runtime (pointed at by `program.nnrt_config`).
- `task.shave.invocation.0.k` is one call of the kernel on SHAVE unit k: its range, wait and post barriers, and a
  relocation to its argument block in `shave.params`. The head of DMA list 0.0 copies ranges and invocations on chip, as
  it does the DPU descriptors.
- An argument block holds the kernel's arguments; its tensors are memref descriptors of 40 bytes: address (u32), 0,
  1, rank, a pointer to the dims (u32 each, innermost first) and one to the strides (u64 each, in bits), the element
  type (2 = fp16), the order (0x4321), 0 and 2. Those two pointers are the block's relocations, so the tensors of any
  kernel can be found without knowing its argument struct; scalars (Swish's beta, 1.0) sit between them.
- An elementwise kernel on [1, S, N] runs as one invocation per SHAVE unit, each on S / units consecutive tokens: dims
  [N, S / units, 1, 1], strides [bits, N bits, N S / units bits, the same], addresses offset by the tokens before.

retarget() gives a blob of such a kernel for another S and N: the arguments, the input and output transfers, the
on-chip size and the graph's input and output descriptions. Nothing else in the blob depends on the size.

Usage: NPU_COMPILER_SRC=... python shave_task.py TEMPLATE.blob S N OUT.blob
"""
import os
import struct
import sys

import blob_sched as B
import chain_decode as C
import retarget_conv as T

MEMREF = 40
FP16_BITS = 16


def params_relocs(elf):
    """[(offset of a pointer in shave.params, offset it points at)] from the section's relocations."""
    rela = elf.section("rela.shave.params.symtab")
    return [(at, addend) for at, _, addend in (struct.unpack_from("<QQq", rela, 24 * i) for i in range(len(rela) // 24))]


def memrefs(elf):
    """{offset of a memref descriptor in shave.params: (dims offset, strides offset)}: a descriptor's dims and strides
    pointers are relocations at +16 and +20."""
    ptrs = dict(params_relocs(elf))
    out = {}
    for at in sorted(ptrs):
        if at - 16 + 20 in ptrs and (at - 16) not in out and (at - 20) not in out:
            out[at - 16] = (ptrs[at], ptrs[at + 4])
    return out


class ElementwiseTemplate:
    """A one-kernel blob whose invocations each run the kernel on a share of the tokens of [1, S, N] fp16 tensors."""

    def __init__(self, path, layouts):
        self.path = path
        self.elf = B.Elf(open(path, "rb").read())
        dec = C.decode(path, layouts)
        self.invocations = sorted(k for k in dec if k[0].startswith("task.shave.invocation"))
        params = self.elf.section("shave.params")
        rela = {}
        for name in (k[0] for k in self.invocations):
            r = self.elf.section("rela.%s.symtab" % name)
            for i in range(len(r) // 24):
                at, _, addend = struct.unpack_from("<QQq", r, 24 * i)
                if at == 8:  # the invocation's argument block
                    rela[name] = addend
        self.blocks = [rela[k[0]] for k in self.invocations]
        refs = memrefs(self.elf)
        # each block's tensors, in order (input, output)
        self.tensors = [[m for m in sorted(refs) if b <= m < b + (self.blocks[i + 1] - b if i + 1 < len(self.blocks) else 1 << 30)]
                        for i, b in enumerate(self.blocks)]
        first = self.tensors[0]
        dims = [struct.unpack_from("<I", params, refs[first[0]][0] + 4 * j)[0] for j in range(4)]
        self.N, share = dims[0], dims[1]
        self.units = len(self.invocations)
        self.S = share * self.units
        self.refs = refs
        self.addr = [[struct.unpack_from("<I", params, m)[0] for m in ts] for ts in self.tensors]
        size = self.S * self.N * 2
        for u in range(self.units):  # the rule, checked on the template itself
            for t, m in enumerate(self.tensors[u]):
                if self.addr[u][t] != self.addr[0][t] + u * share * self.N * 2:
                    raise ValueError("invocation %d's tensor %d is not at its share of the tokens" % (u, t))
        self.in_at, self.out_at = self.addr[0][0], self.addr[0][1]
        if self.out_at - self.in_at < size:
            raise ValueError("the template's output does not follow its input")

    def retarget(self, S, N, layouts):
        if S % self.units:
            raise ValueError("%d tokens do not split over %d SHAVE units" % (S, self.units))
        share = S // self.units
        elf = B.Elf(open(self.path, "rb").read())
        params = elf.section("shave.params")
        size = S * N * 2
        in_at = self.in_at
        out_at = in_at + -(-size // 0x800) * 0x800
        if out_at + size - T.CMX > T.MAX_END:
            raise ValueError("needs on-chip memory up to 0x%x" % (out_at + size - T.CMX))
        for u in range(self.units):
            for t, m in enumerate(self.tensors[u]):
                base = (in_at, out_at)[t]
                struct.pack_into("<I", params, m, base + u * share * N * 2)
                dims_at, strides_at = self.refs[m]
                struct.pack_into("<4I", params, dims_at, N, share, 1, 1)
                bits = FP16_BITS
                struct.pack_into("<4Q", params, strides_at, bits, N * bits, N * share * bits, N * share * bits)
        # the transfers: the input load (to in_at) and the output store (from out_at), whole tensors
        regs = B.Registers(layouts)
        dec = C.decode(self.path, layouts)
        for (section, index), f in dec.items():
            if not section.startswith("task.dma."):
                continue
            moves_in = f["dma_dst_addr.dma_dst"] == self.in_at and f["dma_width.dma_width_src"] == self.S * self.N * 2
            moves_out = f["dma_src_addr.dma_src"] == self.out_at and f["dma_width.dma_width_src"] == self.S * self.N * 2
            if not (moves_in or moves_out):
                continue
            d = bytearray(elf.section(section)[index * B.DMA:(index + 1) * B.DMA])
            for key in ("dma_width.dma_width_src", "dma_width.dma_width_dst", "dma_remote_width_fetch.dma_remote_width_fetch"):
                regs.set("task.dma.", d, key, size)
            if moves_out:
                struct.pack_into("<Q", d, 40, out_at)
            elf.section(section)[index * B.DMA:(index + 1) * B.DMA] = d
        elf.resize("buffer.CMX_NN.0", out_at + size - T.CMX)
        reshape_tokens16(elf, (self.S, self.N), (S, N))
        return elf.bytes()


def reshape_tokens16(elf, skeleton, net):
    """B.reshape_linear for fp16 tensors [1, S, N] in and out: sizes and rows in bits of 16-bit elements."""
    def fields(S, H):
        out = []
        for bases, hw_at in ((T.META_IN, T.META_HW[0]), (T.META_OUT, T.META_HW[1])):
            for b in bases:
                out += [("MetadataSection", b + off, 8, v) for off, v in ((0, S * H * FP16_BITS), (8, H * FP16_BITS),
                                                                         (64, 1 | S << 32), (72, H))]
            out += [("MetadataSection", hw_at - 8, 8, S), ("MetadataSection", hw_at, 8, H)]
        return out

    for (section, off, nbytes, was), (_, _, _, now) in zip(fields(*skeleton), fields(*net)):
        data = elf.section(section)
        if int.from_bytes(data[off:off + nbytes], "little") != was:
            raise ValueError("the template's metadata at 0x%x is not as expected" % off)
        data[off:off + nbytes] = now.to_bytes(nbytes, "little")
    for side in ("Input", "Output"):
        elf.resize("io.Network%s.0" % side, net[0] * net[1] * 2)
        struct.pack_into("<Q", elf.section("symtab.io.Network%s" % side), 40, net[0] * net[1] * 2)


if __name__ == "__main__":
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    t = ElementwiseTemplate(sys.argv[1], layouts)
    open(sys.argv[4], "wb").write(t.retarget(int(sys.argv[2]), int(sys.argv[3]), layouts))
    print("template S %d N %d on %d SHAVE units -> %s" % (t.S, t.N, t.units, sys.argv[4]))
