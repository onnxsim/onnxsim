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

    def __init__(self, path, layouts, alone=True):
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


# A program of SHAVE invocations built by us (rather than the compiler's tiling retargeted): one kernel, a tensor [S, H]
# cut into tiles of tokens, each tile one invocation; tiles go to the two units alternately. What the template blob (the
# compiler's, of the same kernel on one op) supplies: the kernel's text, data and runtime, one argument block, the
# range and invocation records, and the transfer records to copy. Up to 16 invocations a unit (the on-chip room the
# compiler's layout leaves for ranges).
UNITS = 2
RANGE_BYTES, INVOCATION_BYTES = 40, 96
MAX_INVOCATIONS = 16
DOORBELL = (0x2F00C000, 0x2F00C020)  # the units' FIFO registers, and their words in the constant buffer
DOORBELL_WORD = (0x00, 0x40)
SHAVE_TABLE = 0x80  # where the barrier table sits in the constant buffer of a SHAVE program


def rela(elf, section, table="symtab"):
    name = "rela.%s.%s" % (section, table)
    r = elf.section(name) if name in elf.index else bytearray()
    return [struct.unpack_from("<QQq", r, 24 * i) for i in range(len(r) // 24)]


class TokenKernel:
    """The first invocation of a one-kernel blob, whose tensors are either [H, tokens] (per token) or [H, 1] (one row,
    the same for every token, such as RMSNorm's gain): its argument block, records and transfers, for program()."""

    def __init__(self, path, layouts, alone=True):
        self.path = path
        self.elf = elf = B.Elf(open(path, "rb").read())
        self.layouts = layouts
        params = elf.section("shave.params")
        links = {at: addend for at, _, addend in rela(elf, "task.shave.invocation.0.0")}
        start = links[8]
        others = [addend for at, _, addend in rela(elf, "task.shave.invocation.0.1") if at == 8]
        end = min([o for o in others if o > start] + [len(params)])
        self.block = bytes(params[start:end])
        self.refs = {m - start: (d - start, s - start) for m, (d, s) in memrefs(elf).items() if start <= m < end}
        self.range = bytes(elf.section("task.shave.range.0.0")[:RANGE_BYTES])
        self.invocation = bytes(elf.section("task.shave.invocation.0.0")[:INVOCATION_BYTES])
        self.roles = []
        for m, (da, sa) in sorted(self.refs.items()):
            rank = struct.unpack_from("<I", self.block, m + 12)[0]
            dims = struct.unpack_from("<%dI" % rank, self.block, da)
            self.roles.append(("row" if dims[1] == 1 else "tokens", dims[0]))
        self.H = self.roles[0][1]
        if any(h != self.H for _, h in self.roles):
            raise ValueError("the kernel's tensors are not all [H, tokens] or [H, 1]")
        dec = C.decode(path, layouts)
        if alone and any(k[0].startswith("task.dpu") for k in dec):
            raise ValueError("the template has DPU tasks: give a blob of the kernel alone")
        dma = {k: f for k, f in dec.items() if k[0].startswith("task.dma.")}
        # what each transfer of list 0.0 loads, by its source relocation
        source = {at // B.DMA: elf.symbol_name(sym >> 32) for at, sym, _ in rela(elf, "task.dma.0.0") if at % B.DMA == 40}

        def find(pred):
            return next(k for k in sorted(dma) if pred(dma[k], k))
        # transfer records: the barrier table, range and invocation loads, the start, the doorbells, a load from the
        # graph's input, a load from the constant buffer and a store to the graph's output
        self.protos = {}
        self.protos["fifo"] = self.record(*find(lambda f, k: f["dma_dst_addr.dma_dst"] == 0x2F010000))
        self.range_end, self.invocation_end = [0] * UNITS, [0] * UNITS
        for i, name in source.items():
            for kind, ends in (("task.shave.range.0.", self.range_end), ("task.shave.invocation.0.", self.invocation_end)):
                if name.startswith(kind):
                    f = dma[("task.dma.0.0", i)]
                    ends[int(name[-1])] = f["dma_dst_addr.dma_dst"] - T.CMX + f["dma_width.dma_width_src"]
                    self.protos["range" if "range" in kind else "invocation"] = self.record("task.dma.0.0", i)
        start = find(lambda f, k: f["dma_width.dma_width_src"] == 0 and k[0] == "task.dma.0.0")
        self.protos["start"] = self.record(*start)
        self.protos["doorbell"] = self.record(*find(lambda f, k: f["dma_dst_addr.dma_dst"] == DOORBELL[0]))
        io = {}
        for name in ("task.dma.0.0", "task.dma.1.0", "task.dma.0.1", "task.dma.1.1"):
            for at, sym, addend in rela(elf, name, "symtab.io.NetworkInput") + rela(elf, name, "symtab.io.NetworkOutput"):
                io.setdefault("in" if at % B.DMA == 40 else "out", (name, at // B.DMA))
        self.protos["input"], self.protos["output"] = self.record(*io["in"]), self.record(*io["out"])
        const = find(lambda f, k: k[0].endswith(".0") and f["dma_dst_addr.dma_dst"] > T.CMX + T.HEAP - 1
                     and any(at == k[1] * B.DMA + 40 for at, _, _ in rela(elf, k[0])))
        self.protos["const"] = self.record(*const)
        self.work_items = {}
        wi = elf.section("program.workItem")
        for at, sym, addend in rela(elf, "program.workItem"):
            name = next(n for n in elf.index if n.startswith("task.dma.") and elf.symbol("symtab", n) == sym >> 32)
            self.work_items[name] = bytes(wi[at:at + 64])

    def record(self, section, index):
        return bytearray(self.elf.section(section)[index * B.DMA:(index + 1) * B.DMA])

    def attach(self, elf, regs, S, tile, x_at, y_at, constant, constants, row_place, wait, post):
        """Write the kernel's invocations on [S, H] in tiles of `tile` tokens into `elf` (argument blocks, ranges and
        invocations with their relocations), reading the tensor at on-chip `x_at` and writing `y_at`; the row tensors'
        values (`constants`) are appended to `constant` and go to on-chip `row_place`[i]. Every invocation waits for
        barrier `wait` and signals `post`. Returns the transfers to add (descriptor loads, doorbells, row loads), the
        doorbell words ({offset in the constant buffer: word}) and the invocations' barrier uses for finish()."""
        import numpy as np

        H = self.H
        if S % tile:
            raise ValueError("%d tokens do not cut into tiles of %d" % (S, tile))
        tiles = S // tile
        per_unit = [list(range(u, tiles, UNITS)) for u in range(UNITS)]
        if max(len(p) for p in per_unit) > MAX_INVOCATIONS:
            raise ValueError("more than %d invocations on a unit" % MAX_INVOCATIONS)
        row = H * 2
        per_token = [i for i, (r, _) in enumerate(self.roles) if r == "tokens"]
        if len(per_token) != 2:
            raise ValueError("only kernels of one input and one output of [H, tokens] are built")
        params, prelocs, blocks = bytearray(), [], {}
        for t in range(tiles):
            base = len(params)
            blocks[t] = base
            b = bytearray(self.block)
            rows = 0
            for i, (m, (da, sa)) in enumerate(sorted(self.refs.items())):
                rank = struct.unpack_from("<I", b, m + 12)[0]
                if self.roles[i][0] == "tokens":
                    struct.pack_into("<I", b, m, T.CMX + (x_at if i == per_token[0] else y_at) + t * tile * row)
                    struct.pack_into("<%dI" % rank, b, da, *((H, tile) + (1,) * (rank - 2)))
                    struct.pack_into("<%dQ" % rank, b, sa, *([16, 16 * H] + [16 * H * tile] * (rank - 2)))
                else:
                    struct.pack_into("<I", b, m, T.CMX + row_place[rows])
                    rows += 1
                prelocs += [(base + m + 16, base + da), (base + m + 20, base + sa)]
            params += b
        elf.set("shave.params", params)
        symbol = elf.symbol("symtab", "shave.params")
        # the block's pointers are 32-bit fields: the compiler's relocations of them are of type 4 (a 32-bit write), not the
        # 64-bit type 0 of the transfers' addresses, which would overwrite the next pointer
        kind = struct.unpack_from("<QQq", self.elf.section("rela.shave.params.symtab"), 0)[1] & 0xFFFFFFFF
        elf.set("rela.shave.params.symtab", b"".join(struct.pack("<QQq", a, symbol << 32 | kind, t) for a, t in prelocs))
        heads, others, words = [], [], {}
        for u in range(UNITS):
            n = len(per_unit[u])
            r_at = T.CMX + self.range_end[u] - RANGE_BYTES * n
            i_at = T.CMX + self.invocation_end[u] - INVOCATION_BYTES * n
            ranges, invs, irel, rrel = bytearray(), bytearray(), [], []
            for j, t in enumerate(per_unit[u]):
                ranges += self.range
                rrel.append((RANGE_BYTES * j + 16, "shave.text", 0))
                v = bytearray(self.invocation)
                for key, value in (("range.range", r_at + RANGE_BYTES * j), ("invo_index.invo_index", j),
                                   ("kernel_range_index.kernel_range_index", j),
                                   ("next_aki_wl_addr.next_aki_wl_addr", 0 if j + 1 == n else i_at + INVOCATION_BYTES * (j + 1)),
                                   ("barriers_wait_mask_lo_act.barriers_wait_mask_lo_act", 1 << wait % B.PHYSICAL_BARRIERS),
                                   ("barriers_post_mask_lo_act.barriers_post_mask_lo_act", 1 << post % B.PHYSICAL_BARRIERS),
                                   ("barriers_group_mask_act.group_act", 1 << (wait % B.PHYSICAL_BARRIERS) // 8),
                                   ("barriers_group_mask_act.mask_act", 1 << wait % 8)):
                    regs.set("task.shave.invocation", v, key, value)
                invs += v
                irel += [(INVOCATION_BYTES * j + 8, "shave.params", blocks[t]), (INVOCATION_BYTES * j + 16, "shave.data", 0)]
                others.append((wait, post))
            for name, data, refs in (("task.shave.range.0.%d" % u, ranges, rrel), ("task.shave.invocation.0.%d" % u, invs, irel)):
                elf.set(name, data)
                elf.set("rela.%s.symtab" % name, b"".join(struct.pack("<QQq", a, elf.symbol("symtab", sec) << 32, t)
                                                         for a, sec, t in refs))
            heads.append((r_at, len(ranges), i_at, len(invs), u))
            words[DOORBELL_WORD[u]] = (i_at >> 5) & 0xFFFF
        row_at = []
        for values in constants:
            constant += bytes(-len(constant) % 64)
            row_at.append(len(constant))
            constant += np.asarray(values, np.float16).tobytes()
        if len(row_at) != sum(r == "row" for r, _ in self.roles):
            raise ValueError("give the values of every row tensor")
        csym = ("symtab", "buffer.Constant.0.constant")
        mk = B.make_entry
        loads = []
        for r_at, rn, i_at, inn, u in reversed(heads):  # unit 1 first, as the compiler has it
            loads += [mk(self.protos["range"], False, rn, 0, r_at, relocs=((40, "symtab", "task.shave.range.0.%d" % u, 0),)) + (False,),
                      mk(self.protos["invocation"], False, inn, 0, i_at,
                         relocs=((40, "symtab", "task.shave.invocation.0.%d" % u, 0),)) + (False,)]
        doorbells = [mk(self.protos["doorbell"], False, None, 0, DOORBELL[u], relocs=((40, *csym, DOORBELL_WORD[u]),)) + (False,)
                     for u in range(UNITS)]

        def widths(d, n):
            for key in ("dma_width.dma_width_src", "dma_width.dma_width_dst", "dma_remote_width_fetch.dma_remote_width_fetch"):
                regs.set("task.dma.", d, key, n)
            return d

        row_loads = [mk(widths(bytearray(self.protos["const"]), row), False, None, 0, T.CMX + row_place[i], None, wait,
                        ((40, *csym, row_at[i]),)) + (False,) for i in range(len(row_at))]
        return dict(loads=loads, doorbells=doorbells, row_loads=row_loads, words=words, others=others)

    def program(self, S, tile, constants=None):
        """The blob running the kernel on a tensor [S, H] (one graph input, one output, fp16) in tiles of `tile` tokens,
        one invocation each, alternately on the two units. `constants` gives the row tensors' values (fp16 arrays of H),
        in the kernel's order of row tensors."""
        H = self.H
        regs = B.Registers(self.layouts)
        elf = B.Elf(open(self.path, "rb").read())
        size, row = S * H * 2, H * 2
        at, place = T.HEAP, {}
        nrows = sum(r == "row" for r, _ in self.roles)
        for name, n in [("out", size), ("in", size)] + [("row%d" % i, row) for i in range(nrows)]:
            place[name] = at
            at += -(-n // 0x800) * 0x800
        end = at
        if end > T.MAX_END:
            raise ValueError("needs on-chip memory up to 0x%x" % end)
        constant = bytearray(SHAVE_TABLE + B.BARRIER_TABLE)
        # barriers: 0 the start, 1 the loads, 2 the invocations, 3 the output (final)
        parts = self.attach(elf, regs, S, tile, place["in"], place["out"], constant, list(constants or []),
                            [place["row%d" % i] for i in range(nrows)], 1, 2)
        for at_, word in parts["words"].items():
            struct.pack_into("<I", constant, at_, word)
        csym = ("symtab", "buffer.Constant.0.constant")
        mk = B.make_entry
        config = [(self.protos["fifo"], None, None, ((40, *csym, SHAVE_TABLE),), True)] + parts["loads"]
        config += [mk(self.protos["start"], post=0, relocs=((40, "symtab", "buffer.DDR.0", 0), (48, "symtab", "buffer.DDR.0", 0))) + (False,)]
        door = parts["doorbells"]
        d0 = bytearray(door[0][0])
        struct.pack_into("<QQ", d0, 64, 0, 1)  # the first doorbell waits for the start
        config += [(d0, 0, None, door[0][3], True), door[1]]

        def widths(d, n):
            for key in ("dma_width.dma_width_src", "dma_width.dma_width_dst", "dma_remote_width_fetch.dma_remote_width_fetch"):
                regs.set("task.dma.", d, key, n)
            return d

        loads = [mk(widths(bytearray(self.protos["input"]), size), False, None, 0, T.CMX + place["in"], None, 1,
                    ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", 0),)) + (False,)]
        loads += [mk(bytearray(r[0]), False, None, None, None, None, 1, r[3]) + (False,) for r in parts["row_loads"]]
        store = mk(widths(bytearray(self.protos["output"]), size), False, None, T.CMX + place["out"], 0, 2, 3,
                   ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", 0),)) + (True,)
        lists = {"task.dma.0.0": config + loads, "task.dma.0.1": [store], "task.dma.1.0": [], "task.dma.1.1": []}
        self.set_work_items(elf, regs, lists)
        reshape_tokens16(elf, self.template_tokens(), (S, H))
        return B.finish(elf, regs, lists, 0, 4, constant, b"", b"", end, table_at=SHAVE_TABLE, others=parts["others"])

    def set_work_items(self, elf, regs, lists):
        """One work item per list that has transfers, and mapped_inference's counts and engine masks to match; the
        relocation sections of lists left empty are emptied."""
        wi, wrel = bytearray(), []
        used = [n for n in ("task.dma.0.0", "task.dma.1.0", "task.dma.0.1", "task.dma.1.1") if lists.get(n)]
        for k, name in enumerate(used):
            wrel.append((64 * k, name))
            wi += self.work_items[name]
        elf.set("program.workItem", wi)
        elf.set("rela.program.workItem.symtab", b"".join(struct.pack("<QQq", a, elf.symbol("symtab", n) << 32, 0) for a, n in wrel))
        mi = elf.section("program.mapped_inference")
        for key, value in (("taskReferenceCount_MMI_work_item.taskReferenceCount_MMI_work_item", len(used)),
                           ("MMI_bootstrap_workitems_count.MMI_bootstrap_workitems_count", len(used)),
                           ("MMI_dma_from_ddr_used.MMI_dma_from_ddr_used", sum(1 << int(n[9]) for n in used if n[-1] == "0")),
                           ("MMI_dma_from_cmx_used.MMI_dma_from_cmx_used", sum(1 << int(n[9]) for n in used if n[-1] == "1"))):
            regs.set("program.mapped_inference", mi, key, value)
        for name in ("task.dma.0.0", "task.dma.1.0", "task.dma.0.1", "task.dma.1.1"):
            if lists.get(name):
                continue
            lists[name] = []
            for table in ("symtab", "symtab.io.NetworkInput", "symtab.io.NetworkOutput"):
                if "rela.%s.%s" % (name, table) in elf.index:
                    elf.set("rela.%s.%s" % (name, table), b"")

    def template_tokens(self):
        """(S, H) of the template graph's input."""
        size = struct.unpack_from("<Q", self.elf.section("symtab.io.NetworkInput"), 40)[0]
        return size // (2 * self.H), self.H
