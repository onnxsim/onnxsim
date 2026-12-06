"""Our own scheduler for NPU 5 blobs: several int8 identity blocks, one after another, in a single blob. The compiler has no
part in the program: this module decides on-chip placement, task order, transfers and barriers, and writes the DMA lists,
barrier tables, relocations and the ELF image.

What still comes from a compiler-made blob (a one-block template): the ELF skeleton with the sections that do not depend on
the number of tasks, one DMA descriptor of each kind as a bit pattern, and the DPU descriptors of the five tasks of a block,
as block_retarget.py rewrites them for the size and quantization at hand.

Two ways of joining blocks:
  "chained"   as the compiler does: only the first block copies its input into the layout the convs read; the third convs and
              the adds work in that layout, a later block reads the add before it directly, and only the last add writes the
              network's output layout. 4 n + 1 tasks, no second load of the input. The last add changes layout, so it cannot
              write over an operand.
  "separate"  every block is the five tasks of a one-block program: n times a copy of its input, three convs, an add.
The default is "chained" for two blocks or more, "separate" if the activations then do not fit on chip.

The program, as read off compiler blobs of one to six convs and a block:
  DMA list 0.0  barrier table -> barrier FIFO; DPU invariants and variants -> on-chip, each ending at a fixed address; an
                empty transfer posting the start barrier; the variants' start offset / 32 -> DPU FIFO; input loads
  DMA list 1.0  weight loads
  DMA list 0.1  relays (see below), then the output
  barriers      0 = start, 1 + i = "task i may run", n + 1 = last task done, n + 2 = final. DPU task i waits for barrier 1 + i
                and posts barrier 2 + i; a load posts the barrier of the task that reads what it loads.
There are 16 physical barriers and masks name those: barrier b is use b // 16 of physical barrier b % 16, its counts in
that slot of the table. Two things keep a use apart from the one before. A load waits for a barrier at most WINDOW below the
one it posts. And list 0.1, whose output would otherwise look at its barrier from the very start, first walks through the
program in empty transfers, each waiting for a barrier and posting the next, as the compiler does. barrier_check.py checks
the result.
At most 32 tasks (what one descriptor load holds on chip; the compiler alternates and refills past that): seven blocks
chained, six separate.

Scope: as block_retarget.py, and all blocks with the same channels, kernels and size; each block's input quantization is the
output quantization of the one before (zero point 0).

Usage:
  from blob_sched import blocks
  blob = blocks(template_path, height, width, layouts, [(qs, out_scale), ...], layout=None)
Needs a checkout of Intel's npu_compiler for the register names (see decode_dpu.py).
"""
import itertools
import struct
import tempfile

import block_retarget as R
import chain_decode as C
import numpy as np
import retarget_conv as T

CMX, HEAP, DMA, MAX_END = T.CMX, T.HEAP, T.DMA_BYTES, T.MAX_END
INV, VAR = R.INV, R.VAR
INV_BYTES, VAR_BYTES = 352, 224
INV_END, VAR_END = 0x6800, 0xCC00  # on-chip offsets the descriptor loads end at
PHYSICAL_BARRIERS, SLOTS = 16, 4
MAX_TASKS = 32
WINDOW = 8  # how many barriers below its own a load may wait, and the step of the relays
TILE_FIFO_BARRIERS = 64  # where the barrier table starts in the constant buffer
BARRIER_TABLE = PHYSICAL_BARRIERS * SLOTS * 4
SHT_RELA, SHF_INFO_LINK = 4, 0x40
FINAL_FLAG = 0x100  # in the final barrier's producer count, in the table only


class Elf:
    """The sections of a blob, rewritable. Section headers directly follow the file header; contents follow in header order,
    sections without contents still aligning what comes next; the ELF image is padded to 4 KB and followed by OpenVINO's
    footer, which holds that padded size."""

    def __init__(self, blob):
        shoff = struct.unpack_from("<Q", blob, 0x28)[0]
        shnum, shstr = struct.unpack_from("<HH", blob, 0x3C)
        assert shoff == 64
        self.head = blob[:64]
        self.headers = [list(struct.unpack_from("<IIQQQQIIQQ", blob, shoff + 64 * i)) for i in range(shnum)]
        self.data = [bytearray(blob[h[4]:h[4] + h[5]]) if h[4] and h[1] != 8 else None for h in self.headers]
        names = self.data[shstr]
        self.index = {bytes(names[h[0]:names.index(0, h[0])]).decode(): i for i, h in enumerate(self.headers) if i}
        assert blob[-5:] == b"OVNPU"
        image = struct.unpack_from("<Q", blob, len(blob) - 13)[0]
        self.footer = blob[image:]

    def section(self, name):
        return self.data[self.index[name]]

    def set(self, name, data):
        self.data[self.index[name]] = bytearray(data)
        self.headers[self.index[name]][5] = len(data)

    def resize(self, name, size):
        """For a section without contents."""
        self.headers[self.index[name]][5] = size

    def add_rela(self, name, table, target):
        """An empty relocation section for `target` against symbol table `table`, appended (so no index changes)."""
        shstr = struct.unpack_from("<H", self.head, 0x3E)[0]
        offset = len(self.data[shstr])
        self.data[shstr] += name.encode() + b"\0"
        self.headers[shstr][5] = len(self.data[shstr])
        # name, type, flags, address, offset, size, link, info, alignment, entry size
        self.headers.append([offset, SHT_RELA, SHF_INFO_LINK, 0, 1, 0, self.index[table], self.index[target], 4, 24])
        self.data.append(bytearray())
        self.index[name] = len(self.headers) - 1
        head = bytearray(self.head)
        struct.pack_into("<H", head, 0x3C, len(self.headers))
        self.head = bytes(head)

    def symbol(self, table, section):
        """Index of the symbol of `section` in symbol table `table`."""
        entries = self.section(table)
        for i in range(len(entries) // 24):
            if i and struct.unpack_from("<H", entries, 24 * i + 6)[0] == self.index[section]:
                return i
        raise ValueError("no symbol for %s in %s" % (section, table))

    def bytes(self):
        out = bytearray(64 + 64 * len(self.headers))
        for i, d in enumerate(self.data):
            if i:
                out += bytes(-len(out) % max(self.headers[i][8], 1))
            if d is not None:
                self.headers[i][4] = len(out)
                out += d
        out[:64] = self.head
        for i, h in enumerate(self.headers):
            struct.pack_into("<IIQQQQIIQQ", out, 64 + 64 * i, *h)
        out += bytes(-len(out) % 4096)
        footer = bytearray(self.footer)
        struct.pack_into("<Q", footer, len(footer) - 13, len(out))
        return bytes(out + footer)


class Registers:
    """Set named fields of a descriptor held in a bytearray."""

    def __init__(self, layouts):
        self.layouts = {name: layouts[mapped] for name, mapped in C.SECTIONS}

    def set(self, kind, record, key, value):
        reg, field = key.split(".")
        _, regs = self.layouts[kind]
        _, offset, size, members = next(r for r in regs if r[0] == reg)
        width, pos = next((a, b) for f, a, b in members if f == field)
        assert 0 <= value < 1 << width, (key, value)
        word = int.from_bytes(record[offset:offset + size], "little")
        word = (word & ~(((1 << width) - 1) << pos)) | value << pos
        record[offset:offset + size] = word.to_bytes(size, "little")


def position(regs, inv, var, task, ntasks):
    """Set everything in task `task`'s descriptors that depends on its place among `ntasks` tasks: barriers, the tables'
    addresses, and the links the compiler writes while serializing (none of these has a relocation in the blob). Applied to
    a compiler blob of a linear sequence of tasks this changes nothing (blob_sched_verify.py --positions)."""
    inv_at = CMX + INV_END - INV_BYTES * (ntasks - task)
    var_at = CMX + VAR_END - VAR_BYTES * (ntasks - task)
    # task masks name physical barriers
    wait, post = (1 + task) % PHYSICAL_BARRIERS, (2 + task) % PHYSICAL_BARRIERS
    for key, value in (("barriers_wait_mask_lo_.barriers_wait_mask_lo_", 1 << wait),
                       ("barriers_post_mask_lo_.barriers_post_mask_lo_", 1 << post),
                       # which group of eight the waited barrier is in, and its bit within the group
                       ("barriers_group_mask_.group_", 1 << (wait // 8)), ("barriers_group_mask_.mask_", 1 << (wait % 8))):
        regs.set(INV, inv, key, value)
    for key, value in (("cbarrier_lo.cbarrier_lo", 1 << wait), ("pbarrier_lo.pbarrier_lo", 1 << post),
                       ("invariant_index_.invariant_index_", task), ("invariant_.invariant_", inv_at),
                       ("invar_ptr.invar_ptr", (inv_at >> 5) & 0xFFFF), ("invar_ptr.var_tag", task + 1)):
        regs.set(VAR, var, key, value)
    regs.set(INV, inv, "nvar_tag.nvar_tag", task + 1)
    # the invariant's own address, in the upper half of the word that holds tensor_mode
    struct.pack_into("<H", inv, 0x36, (inv_at >> 5) & 0xFFFF)
    # the variant's own address, lowest bit dropped, in the upper half of dpu_cfg
    struct.pack_into("<H", var, 0xA2, (var_at >> 5) & 0xFFFE)
    # var_cfg: bit 15 says there is a next variant, the upper half is its address
    last = task + 1 == ntasks
    low = struct.unpack_from("<H", var, 0x1C)[0] & 0x7FFF
    struct.pack_into("<HH", var, 0x1C, low | (0 if last else 0x8000), 0 if last else ((var_at + VAR_BYTES) >> 5) & 0xFFFF)


class Buffer:
    """An on-chip buffer, alive while tasks first..last run."""

    def __init__(self, name, size, first, last):
        self.name, self.size, self.first, self.last, self.addr = name, size, first, last, None


def first_fit(size, busy):
    at = HEAP
    for a, n in sorted(busy):
        if a - at >= size:
            break
        at = max(at, a + n)
    return at if at + size <= MAX_END else None


def assign(buffers, placed):
    """First fit for each of `buffers` in turn against everything placed that is alive at the same time. All or nothing."""
    done = list(placed)
    for b in buffers:
        b.addr = first_fit(b.size, [(o.addr, o.size) for o in done if o.first <= b.last and b.first <= o.last])
        if b.addr is None:
            return False
        done.append(b)
    return True


class Load:
    def __init__(self, buffer, source, offset=0):
        self.buffer, self.source, self.offset = buffer, source, offset  # source: "input" or "const"

    @property
    def wait(self):
        """The barrier this load starts at: the start barrier, or that of the first task its memory is its own from."""
        return 0 if self.buffer.first == 0 else 1 + self.buffer.first


def tasks_of(j, chain):
    """Which of a one-block program's five tasks block j has: chained blocks after the first need no copy of their input."""
    return range(1 if chain and j else 0, 5)


def plan(c, k, h, w, n, chain):
    """Buffers and loads of n blocks. Returns (per-block {name: Buffer}, loads, end of on-chip use)."""
    size = c[0] * h * w
    per = 4 if chain else 5
    ntasks = per * n + (1 if chain else 0)
    names, outs = [], []
    for j in range(n):
        first = per * j + (1 if chain else 0)  # the block's first task of the three convs, less one if it has its own copy
        conv = first if chain else first + 1
        add = conv + 3
        x = {"o0": Buffer("o0.%d" % j, c[1] * h * w, conv, conv + 1), "o1": Buffer("o1.%d" % j, c[2] * h * w, conv + 1, conv + 2),
             "o2": Buffer("o2.%d" % j, size, conv + 2, add)}
        # the input in the layout the convs read: written by the copy task, read by conv 1 and, chained, by the add
        if not chain:
            x["mid"] = Buffer("mid%d" % j, size, first, conv)
        elif not j:
            x["mid"] = Buffer("mid0", size, 0, add)
        names.append(x)
        # a block's output is read until the next block's add; the last one by the output DMA, after the end
        outs.append(Buffer("o3.%d" % j, size, add, add + per if j + 1 < n else ntasks))
    names[0]["inp"] = Buffer("inp", size, 0, 0)
    for j in range(n):
        names[j]["o3"] = outs[j]
        if j:
            names[j]["inp"] = outs[j - 1]
        if chain:  # the add's second operand is what conv 1 reads
            if j:
                names[j]["mid"] = outs[j - 1]
            names[j]["b"] = names[j]["mid"]
        elif j:
            names[j]["b"] = outs[j - 1]
    own = ["mid", "o0", "o1", "o2", "o3"]
    activations = [names[0]["inp"]] + [x[key] for j, x in enumerate(names) for key in own
                                       if key != "mid" or not chain or not j]
    # separate blocks load the first one's input a second time for its add. Which load time, order of placement and which
    # adds write over their own first operand: take the first combination that fits, fewest in-place adds and earliest load
    # first. A chained program's last add changes layout and cannot work in place
    placements = ([a for a in activations], sorted(activations, key=lambda b: (-b.size, b.first)))
    choices = [(False, True)] * (n - 1) + [(False,) if chain else (False, True)]
    seconds = ((None, False),) if chain else tuple(itertools.product(range(4), (False, True)))
    for in_place, order, (load_at, b_first) in itertools.product(
            sorted(itertools.product(*choices), key=sum), placements, seconds):
        merged = {}
        for j in range(n):
            if in_place[j]:
                merged[outs[j]] = names[j]["o2"]
        todo = []
        for b in order:
            if b in merged:
                continue
            alias = [o for o, o2 in merged.items() if o2 is b]
            todo.append((b, Buffer(b.name, b.size, b.first, max([b.last] + [o.last for o in alias]))))
        shadows = [s for _, s in todo]
        second = None if chain else Buffer("b", size, load_at, 4)
        if second:
            shadows.insert(0 if b_first else len(shadows), second)
        if not assign(shadows, []):
            continue
        for b, s in todo:
            b.addr = s.addr
        for o, o2 in merged.items():
            o.addr = o2.addr
        placed = shadows
        break
    else:
        raise ValueError("activations do not fit on chip")
    loads = [Load(names[0]["inp"], "input")]
    if second:
        names[0]["b"] = second
        loads.append(Load(second, "input"))
    # weights: each loaded as early as it fits, but not more than WINDOW barriers before it is needed
    for j in range(n):
        for i in range(3):
            task, bytes_ = per * j + 1 + i, R.N.weight_bytes(c[i], c[i + 1], k[i])
            for load_at in range(max(0, task - WINDOW + 1), task):
                buf = Buffer("w%d.%d" % (i, j), bytes_, load_at, task)
                if assign([buf], placed):
                    break
            else:
                raise ValueError("weights do not fit on chip")
            placed.append(buf)
            names[j]["w%d" % i] = buf
            loads.append(Load(buf, "const"))
    return names, loads, max(b.addr + b.size for b in placed)


def chain_values(c, h, w, values, last):
    """Change the DPU values of a one-block program's third conv and add into those of a block of a chained program."""
    values[(INV, 3)].update({"odu_cfg.mode": 0, "odu_cfg.permutation": 0})
    sx, sy, sz = w, h, c[0]  # the add runs over the layout the convs use
    values[(INV, 4)].update({
        "tensor_size0.tensor_size_x": sx, "tensor_size0.tensor_size_y": sy, "tensor_size1.tensor_size_z": sz,
        "te_dim0.te_dim_y": sy - 1, "te_dim0.te_dim_z": sz - 1, "te_dim1.te_dim_x": sx - 1,
        # the last add writes the network's output layout; mode 1 is for widths that are no multiple of 16
        "odu_cfg.mode": int(last and w % 16 != 0), "odu_cfg.permutation": 5 if last else 0})
    values[(VAR, 4)].update({
        "workload_size0.workload_size_x": sx, "workload_size0.workload_size_y": sy, "workload_size1.workload_size_z": sz,
        "te_end0.te_end_y": sy - 1, "te_end0.te_end_z": sz - 1, "te_end1.te_end_x": sx - 1, "weight_num.weight_num": sz})


def blocks(path, h, w, layouts, quants, relays=True, layout=None):
    """`relays` False leaves the relays out, which is unsafe once barriers are reused: only for showing that
    barrier_check.py notices.

    The blob running the blocks given as [(three conv quantization dicts, output scale)] one after another on a template
    one-block blob of the same channels and kernels. `layout` is "chained", "separate" or None for the module's choice."""
    assert layout in (None, "chained", "separate")
    n = len(quants)
    for j in range(1, n):
        if np.float32(quants[j][0][0]["x_scale"]) != np.float32(quants[j - 1][1]):
            raise ValueError("block %d's input scale must be block %d's output scale" % (j + 1, j))
    regs = Registers(layouts)
    # per block: the template retargeted to this size and quantization, then taken apart
    parts = []
    for qs, out_scale in quants:
        blob = R.retarget(path, h, w, layouts, qs, out_scale)
        tmp = Elf(blob)
        with tempfile.NamedTemporaryFile() as f:
            f.write(blob)
            f.flush()
            parsed = R.read_template(f.name, layouts)
        _, _, _, (c, k, _, _), old, dmas, offsets, post, add, _ = parsed
        parts.append(dict(elf=tmp, c=c, k=k, old=old, dmas=dmas, offsets=offsets, post=post, add=add))
    c, k = parts[0]["c"], parts[0]["k"]
    refusal = None
    for chain in [layout == "chained"] if layout else [True, False] if n > 1 else [False]:
        ntasks = (4 * n + 1) if chain else 5 * n
        if ntasks > MAX_TASKS:
            refusal = ValueError("%d tasks: one descriptor load holds %d" % (ntasks, MAX_TASKS))
            continue
        try:
            names, loads, end = plan(c, k, h, w, n, chain)
            break
        except ValueError as e:
            refusal = e
    else:
        raise refusal
    nbar = ntasks + 3
    assert nbar <= PHYSICAL_BARRIERS * SLOTS
    elf = parts[0]["elf"]
    dmas = parts[0]["dmas"]

    def descriptor(section, index):
        return bytearray(elf.section(section)[index * DMA:(index + 1) * DMA])

    protos = {"fifo": descriptor("task.dma.0.0", 0), "inv": descriptor("task.dma.0.0", 1),
              "var": descriptor("task.dma.0.0", 2), "start": descriptor("task.dma.0.0", 3),
              "doorbell": descriptor("task.dma.0.0", 4), "input": descriptor(*dmas["inp"]),
              "const": descriptor(*dmas["w0"]), "output": descriptor(*dmas["o3"])}

    # constant buffer: DPU FIFO word, barrier table, weight blocks
    variants_at = VAR_END - VAR_BYTES * ntasks
    invariants_at = INV_END - INV_BYTES * ntasks
    constant = bytearray(TILE_FIFO_BARRIERS + BARRIER_TABLE)
    struct.pack_into("<I", constant, 0, variants_at >> 5)
    invariants, variants = bytearray(), bytearray()
    weight_at = {}
    for j, part in enumerate(parts):
        p = {key: b.addr for key, b in names[j].items()}
        old = part["old"]
        values = R.dpu_values(c, k, h, w, p, part["post"], part["add"])
        src = part["elf"]
        if chain:
            chain_values(c, h, w, values, j + 1 == n)
        for i in tasks_of(j, chain):
            task = len(variants) // VAR_BYTES
            inv = bytearray(src.section(INV + ".0.0")[i * INV_BYTES:(i + 1) * INV_BYTES])
            var = bytearray(src.section(VAR + ".0.0")[i * VAR_BYTES:(i + 1) * VAR_BYTES])
            for key, value in values[(INV, i)].items():
                regs.set(INV, inv, key, value)
            for key, value in values[(VAR, i)].items():
                regs.set(VAR, var, key, value)
            position(regs, inv, var, task, ntasks)
            invariants += inv
            variants += var
        for i in range(3):
            name = "w%d" % i
            size = R.N.weight_bytes(c[i], c[i + 1], k[i])
            block = bytearray(src.section("buffer.Constant.0.constant")[part["offsets"][i]:part["offsets"][i] + size])
            for o in range(c[i + 1]):
                word = struct.unpack_from("<I", block, 16 * o)[0]
                struct.pack_into("<I", block, 16 * o, word - old[name] + p[name])
            constant += bytes(-len(constant) % 64)
            weight_at[names[j][name]] = len(constant)
            constant += block

    # DMA lists. Each entry: (descriptor, {field offset: value}, wait barrier or None, posted barrier or None, relocations)
    def entry(kind, width=None, src=None, dst=None, wait=None, post=None, relocs=()):
        d = bytearray(protos[kind])
        if width is not None:
            struct.pack_into("<Q", d, 24, width | width << 32)
        if src is not None:
            struct.pack_into("<Q", d, 40, src)
        if dst is not None:
            struct.pack_into("<Q", d, 48, dst)
        if kind != "fifo":
            mask = lambda b: 0 if b is None else 1 << b % PHYSICAL_BARRIERS  # noqa: E731
            struct.pack_into("<QQ", d, 64, mask(post), mask(wait))
        return d, wait, post, relocs

    def load(x):
        if x.source == "input":
            reloc = ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", 0),)
            kind = "input"
        else:
            reloc = ((40, "symtab", "buffer.Constant.0.constant", weight_at[x.buffer]),)
            kind = "const"
        # the input loads of the template start right after the DPU FIFO write, in their list's order
        wait = x.wait if x.source == "const" or x.wait else None
        return entry(kind, x.buffer.size, 0, CMX + x.buffer.addr, wait, 1 + x.buffer.last if x.buffer.name != "b" else 5,
                     reloc)

    assert len(variants) == ntasks * VAR_BYTES
    constant_symbol = ("symtab", "buffer.Constant.0.constant")
    head = [bytearray(protos["fifo"])]
    config = [(head[0], None, None, ((40, *constant_symbol, TILE_FIFO_BARRIERS),)),
              entry("inv", INV_BYTES * ntasks, 0, CMX + invariants_at, relocs=((40, "symtab", INV + ".0.0", 0),)),
              entry("var", VAR_BYTES * ntasks, 0, CMX + variants_at, relocs=((40, "symtab", VAR + ".0.0", 0),)),
              entry("start", post=0, relocs=((40, "symtab", "buffer.DDR.0", 0), (48, "symtab", "buffer.DDR.0", 0))),
              entry("doorbell", wait=0, relocs=((40, *constant_symbol, 0),))]
    inputs = sorted((x for x in loads if x.source == "input"), key=lambda x: x.wait)
    weights = sorted((x for x in loads if x.source == "const"), key=lambda x: x.wait)
    final = nbar - 1
    lists = {"task.dma.0.0": config + [load(x) for x in inputs], "task.dma.1.0": [load(x) for x in weights],
             "task.dma.0.1": [entry("start", wait=b, post=b + 1, relocs=((40, "symtab", "buffer.DDR.0", 0),
                                                                          (48, "symtab", "buffer.DDR.0", 0)))
                              for b in range(WINDOW, ntasks + 1, WINDOW) if relays and ntasks + 1 >= PHYSICAL_BARRIERS]
             + [entry("output", names[-1]["o3"].size, CMX + names[-1]["o3"].addr, 0, ntasks + 1, final,
                      ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", 0),))]}

    for section, entries in lists.items():
        data, relocs = bytearray(), {}
        for i, (d, _, _, refs) in enumerate(entries):
            d = bytearray(d)
            struct.pack_into("<Q", d, 0, 0)
            # set by the compiler on the head of each list and on the DPU FIFO write, nowhere else
            regs.set("task.dma.", d, "dma_cfg_fields.dma_cfg_fields_ord", int(i == 0 or (section == "task.dma.0.0" and i == 4)))
            for at, table, target, addend in refs:
                struct.pack_into("<Q", d, at, 0)
                relocs.setdefault(table, []).append((i * DMA + at, elf.symbol(table, target), addend))
            if i + 1 < len(entries):
                relocs.setdefault("symtab", []).append((i * DMA, elf.symbol("symtab", section), (i + 1) * DMA))
            data += d
        elf.set(section, data)
        for table in ("symtab", "symtab.io.NetworkInput", "symtab.io.NetworkOutput"):
            name = "rela.%s.%s" % (section, table)
            if table in relocs and name not in elf.index:
                elf.add_rela(name, table, section)
            if name in elf.index:
                elf.set(name, b"".join(struct.pack("<QQq", at, symbol << 32, addend)
                                       for at, symbol, addend in sorted(relocs.pop(table, []))))
        if relocs:
            raise ValueError("%s: the template has no relocation section for %s" % (section, list(relocs)))

    # barrier counts, from the masks of every task and transfer
    producers, consumers = [0] * nbar, [0] * nbar
    for entries in lists.values():
        for _, wait, post, _ in entries:
            if wait is not None:
                consumers[wait] += 1
            if post is not None:
                producers[post] += 1
    for task in range(ntasks):
        consumers[1 + task] += 1
        producers[2 + task] += 1
    managed = bytearray()
    for b in range(nbar):
        following = b + PHYSICAL_BARRIERS if b + PHYSICAL_BARRIERS < nbar else 0xFFFFFFFF
        physical, slot = b % PHYSICAL_BARRIERS, b // PHYSICAL_BARRIERS
        managed += struct.pack("<IHHHxxIII", following, producers[b], consumers[b], physical, 0, 0, 0)
        word = producers[b] | consumers[b] << 16
        if b == final:  # the host waits for it
            word = (producers[b] | FINAL_FLAG) | (consumers[b] + 1) << 16
        struct.pack_into("<I", constant, TILE_FIFO_BARRIERS + 4 * (SLOTS * physical + slot), word)

    elf.set("buffer.Constant.0.constant", constant)
    elf.set("program.managedBarrier", managed)
    elf.set(INV + ".0.0", invariants)
    elf.set(VAR + ".0.0", variants)
    mapped = elf.section("program.mapped_inference")
    struct.pack_into("<I", mapped, 4, final)
    struct.pack_into("<I", mapped, 0x50, nbar)
    elf.resize("buffer.CMX_NN.0", end)
    return elf.bytes()
