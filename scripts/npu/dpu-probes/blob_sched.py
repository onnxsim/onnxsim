"""Our own scheduler for NPU 5 blobs: several int8 residual blocks, one after another, in a single blob. The compiler has no
part in the program: this module decides on-chip placement, task order, transfers and barriers, and writes the DMA lists,
barrier tables, relocations and the ELF image.

What still comes from compiler-made one-block blobs: from one identity block (the skeleton) the ELF sections that do not
depend on the blocks and one DMA descriptor of each kind as a bit pattern; from a template per block shape the DPU
descriptors of its tasks, as block_retarget.py or down_block.py rewrite them for the size and quantization at hand.

Two ways of joining blocks:
  "chained"   as the compiler does: only the first block copies its input into the layout the convs read; the third convs and
              the adds work in that layout, a later block reads the add before it directly, and only the last add writes the
              network's output layout. 4 n + 1 tasks, no second load of the input. The last add changes layout, so it cannot
              write over an operand.
  "separate"  every block is the five tasks of a one-block program: n times a copy of its input, three convs, an add.
The default is "chained" for two blocks or more, "separate" if the activations then do not fit on chip.

Blocks with a convolution shortcut (down_block.py; at stride 1 or 2, so that channels and size change inside a run) exist
only chained: one more task each, the shortcut's, before the three convs, all reading the add before them.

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
Block and MLP programs: at most 32 tasks (one region of the descriptor ring), seven identity blocks chained, six separate.
linear() goes past that as the compiler does: descriptors in a ring of two 32-task regions (the first two batches loaded at
the start, each later one reloaded into its region REFILL_AHEAD tasks before it runs), and barriers past the 64 the first
FIFO write holds pushed into the barrier FIFO half a round at a time (check_pushes() checks nothing touches them before).
linear_split() does a layer of more than 8192 inputs as the compiler does, K cut in two: fp16 partial sums per half, then
one elementwise add that quantizes.

Scope: as block_retarget.py and down_block.py, each block reading what the one before writes, with its output quantization
(zero point 0) as input quantization; identity blocks need height x width a multiple of 16 as block_retarget.py does.

Usage:
  from blob_sched import blocks, run
  blob = blocks(template_path, height, width, layouts, [(qs, out_scale), ...], layout=None)   # identity blocks of one shape
  blob = run(skeleton_path, height, width, layouts, [dict(template=..., qs=..., out_scale=..., short=None or quantization,
             stride=1), ...])   # `skeleton`: any identity block's one-block blob
Needs a checkout of Intel's npu_compiler for the register names (see decode_dpu.py).
"""
import itertools
import struct
import tempfile

import block_retarget as R
import chain_decode as C
import down_block as W
import linear_block as LB
import mlp_block as M
import nchain_retarget as N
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
# Past 32 tasks: a ring of 64 descriptor slots in two regions of 32 (A, then B), as the compiler lays them out; region A
# is where up to 32 tasks have always gone. Invariants: A at 0x3C00, B right after it; variants: A at 0xB000, B at 0xE800.
REGION = 32
INV_RING, VAR_RING, VAR_B = INV_END - INV_BYTES * REGION, VAR_END - VAR_BYTES * REGION, 0xE800
FIFO_REGISTER, FIFO_ROW = 0x2F010000, 0x20  # the barrier FIFO: one row per physical barrier, written 4 words (slots) at a time
PUSH_BYTES = 8 * SLOTS * 4  # one push: the next 4 slots of 8 physical barriers
REFILL_AHEAD = 16  # a reload of a batch's descriptors lands before the task this many before the batch starts
SHT_RELA, SHF_INFO_LINK = 4, 0x40
FINAL_FLAG = 0x100  # in the final barrier's producer count, in the table only


class Elf:
    """The sections of a blob, rewritable. Section headers directly follow the file header; contents follow in header order,
    sections without contents still aligning what comes next; the ELF image is padded to 4 KB. A blob OpenVINO exported is
    followed by its footer (ending "OVNPU", holding that padded size), kept; one straight from the driver has none."""

    def __init__(self, blob):
        shoff = struct.unpack_from("<Q", blob, 0x28)[0]
        shnum, shstr = struct.unpack_from("<HH", blob, 0x3C)
        assert shoff == 64
        self.head = blob[:64]
        self.headers = [list(struct.unpack_from("<IIQQQQIIQQ", blob, shoff + 64 * i)) for i in range(shnum)]
        self.data = [bytearray(blob[h[4]:h[4] + h[5]]) if h[4] and h[1] != 8 else None for h in self.headers]
        names = self.data[shstr]
        self.index = {bytes(names[h[0]:names.index(0, h[0])]).decode(): i for i, h in enumerate(self.headers) if i}
        if blob[-5:] == b"OVNPU":
            image = struct.unpack_from("<Q", blob, len(blob) - 13)[0]
            self.footer = blob[image:]
        else:
            self.footer = b""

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

    def symbol_name(self, index, table="symtab"):
        """The name of the section symbol `index` of `table` stands for."""
        entries = self.section(table)
        shndx = struct.unpack_from("<H", entries, 24 * index + 6)[0]
        return next(n for n, i in self.index.items() if i == shndx)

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
        if not self.footer:
            return bytes(out)
        footer = bytearray(self.footer)
        struct.pack_into("<Q", footer, len(footer) - 13, len(out))
        return bytes(out + footer)


def reshape_io(elf, skeleton_in, skeleton_out, net_in, net_out):
    """Give the graph's input and output (channels, height, width) of the skeleton new values: metadata, buffer and symbol
    sizes."""
    def metadata(i, o):
        assert i[1] // o[1] == i[2] // o[2] and not i[1] % o[1]
        return N.metadata([(i[0], o[0], 1, i[1], i[2], i[1] // o[1])], None, None)

    # the channel counts themselves, which a retargeter keeping them never writes: after the batch size where the strides
    # are, and in front of the height
    def channels(i, o):
        return [("MetadataSection", at, n, shape[0]) for bases, hw_at, shape in ((T.META_IN, T.META_HW[0], i),
                (T.META_OUT, T.META_HW[1], o)) for at, n in [(b + 68, 4) for b in bases] + [(hw_at - 8, 8)]]

    before = metadata(skeleton_in, skeleton_out) + channels(skeleton_in, skeleton_out)
    for (section, off, nbytes, was), (_, _, _, now) in zip(before, metadata(net_in, net_out) + channels(net_in, net_out)):
        data = elf.section(section)
        assert int.from_bytes(data[off:off + nbytes], "little") == was, (section, off)
        data[off:off + nbytes] = now.to_bytes(nbytes, "little")
    for side, shape in (("Input", net_in), ("Output", net_out)):
        size = shape[0] * shape[1] * shape[2]
        elf.resize("io.Network%s.0" % side, size)
        struct.pack_into("<Q", elf.section("symtab.io.Network%s" % side), 40, size)


def reshape_tokens(elf, skeleton, net):
    """As reshape_io for token tensors [1, S, H] in and out: give the skeleton's (S, H) the run's."""
    def fields(S, H):
        # per side: the size in bits and (1, S) in the strides' record, and S in the shape table, where a 4-D tensor has
        # its channels (the 3-D shape is 1, S, H)
        return [("MetadataSection", b + off, 8, v) for bases in (T.META_IN, T.META_OUT)
                for b in bases for off, v in ((0, S * H * 8), (64, 1 | S << 32))] + [
                    ("MetadataSection", hw_at - 8, 8, S) for hw_at in T.META_HW]

    if skeleton[1] != net[1]:
        raise ValueError("the skeleton's hidden size must be the run's")
    for (section, off, nbytes, was), (_, _, _, now) in zip(fields(*skeleton), fields(*net)):
        data = elf.section(section)
        assert int.from_bytes(data[off:off + nbytes], "little") == was, (section, off)
        data[off:off + nbytes] = now.to_bytes(nbytes, "little")
    for side in ("Input", "Output"):
        elf.resize("io.Network%s.0" % side, net[0] * net[1])
        struct.pack_into("<Q", elf.section("symtab.io.Network%s" % side), 40, net[0] * net[1])


def reshape_linear(elf, skeleton, net, bits=8):
    """Give the skeleton's token tensors [1, S, K] in and [1, S, N] out, as (S, K, N), the run's: per side the size in
    bits, a row in bits, (1, S) and the row length in the strides' record, and S and the row length in the shape table."""
    def fields(S, K, N_):
        out = []
        for bases, hw_at, H in ((T.META_IN, T.META_HW[0], K), (T.META_OUT, T.META_HW[1], N_)):
            for b in bases:
                out += [("MetadataSection", b + off, 8, v) for off, v in ((0, S * H * bits), (8, H * bits), (64, 1 | S << 32), (72, H))]
            out += [("MetadataSection", hw_at - 8, 8, S), ("MetadataSection", hw_at, 8, H)]
        return out

    for (section, off, nbytes, was), (_, _, _, now) in zip(fields(*skeleton), fields(*net)):
        data = elf.section(section)
        assert int.from_bytes(data[off:off + nbytes], "little") == was, (section, off)
        data[off:off + nbytes] = now.to_bytes(nbytes, "little")
    for side, size in (("Input", net[0] * net[1] * bits // 8), ("Output", net[0] * net[2] * bits // 8)):
        elf.resize("io.Network%s.0" % side, size)
        struct.pack_into("<Q", elf.section("symtab.io.Network%s" % side), 40, size)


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


def descriptor_slots(ntasks):
    """On-chip (invariant, variant) offsets of every task's descriptors. Tasks go in batches of 32, alternately to regions
    A and B of the ring; a batch of fewer than 32 sits at the end of its region (so up to 32 tasks end at INV_END and
    VAR_END, as they always have; the compiler places 129 tasks so too)."""
    out = []
    for task in range(ntasks):
        batch = task // REGION
        size = min(REGION, ntasks - REGION * batch)
        slot = REGION - size + task % REGION
        region = batch % 2
        out.append((INV_RING + INV_BYTES * (REGION * region + slot), VAR_RING + VAR_BYTES * slot + (VAR_B - VAR_RING) * region))
    return out


def position(regs, inv, var, task, ntasks, barriers=None):
    """Set everything in task `task`'s descriptors that depends on its place among `ntasks` tasks: barriers, the tables'
    addresses, and the links the compiler writes while serializing (none of these has a relocation in the blob). Applied to
    a compiler blob of a linear sequence of tasks this changes nothing (blob_sched_verify.py --positions)."""
    slots = descriptor_slots(ntasks)
    inv_at, var_at = (CMX + a for a in slots[task])
    # task masks name physical barriers; `barriers` (wait, signal) overrides the chain's 1 + task, 2 + task
    wait, post = [b % PHYSICAL_BARRIERS for b in (barriers or (1 + task, 2 + task))]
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
    following = 0 if last else ((CMX + slots[task + 1][1]) >> 5) & 0xFFFF
    struct.pack_into("<HH", var, 0x1C, low | (0 if last else 0x8000), following)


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
    def __init__(self, buffer, source, reader):
        """`reader`: the first task that reads what is loaded; the load posts the barrier that lets it run."""
        self.buffer, self.source, self.reader = buffer, source, reader  # source: "input" or "const"

    @property
    def wait(self):
        """The barrier this load starts at: the start barrier, or that of the first task its memory is its own from."""
        return 0 if self.buffer.first == 0 else 1 + self.buffer.first


def steps_of(blocks, j, chain):
    """Block j's tasks in order as (task kind, buffer written, size, [buffers read]). "in" is the block's input; "b" the
    second operand of a separate block's add."""
    return blocks[j].steps(j == 0 or not chain, chain)


def tasks_of(blocks, j, chain):
    return [kind for kind, _, _, _ in steps_of(blocks, j, chain)]


OWN = ("mid", "sh", "o0", "o1", "o2", "o3")  # the order buffers are placed in


def plan(blocks, chain):
    """Buffers and loads. Returns (per-block {name: Buffer}, loads, end of on-chip use, number of tasks)."""
    n = len(blocks)
    at, steps, ntasks = [], [], 0  # per block {task kind: task number}
    for j in range(n):
        steps.append(steps_of(blocks, j, chain))
        at.append({kind: ntasks + i for i, (kind, _, _, _) in enumerate(steps[-1])})
        ntasks += len(steps[-1])
    names = []
    for j in range(n):
        x = {}
        for kind, out, size, _ in steps[j]:
            x[out] = Buffer("%s.%d" % (out, j), size, at[j][kind], None)
        for kind, _, _, reads in steps[j]:
            for r in reads:
                if r in x:
                    x[r].last = max(x[r].last or 0, at[j][kind])
        if "mid" not in x:  # the convs read the block input where it is
            x["mid"] = "in"
        names.append(x)

    def readers(j, name):
        return [at[j][kind] for kind, _, _, reads in steps[j] if name in reads or (name == "in" and names[j]["mid"] == "in"
                                                                                   and "mid" in reads)]

    first = Buffer("inp", blocks[0].size("in"), 0, max(readers(0, "in")))
    for j in range(n):
        names[j]["inp"] = first if j == 0 else names[j - 1]["o3"]
        if names[j]["mid"] == "in":
            names[j]["mid"] = names[j]["inp"]
        if j + 1 < n:
            names[j]["o3"].last = max(readers(j + 1, "in") + readers(j + 1, "b"))
        else:
            names[j]["o3"].last = ntasks  # read by the output DMA, after the end
        if j:
            names[j]["b"] = names[j]["inp"]
        elif not chain:
            names[j]["b"] = None  # loaded a second time, below
        if chain and "b" not in names[j]:
            names[j]["b"] = names[j]["mid"]
    outs = [x["o3"] for x in names]
    activations = [first] + [x[key] for x in names for key in OWN if isinstance(x.get(key), Buffer)
                             and x[key] is not first and x[key].name.startswith(key)]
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
                merged[outs[j]] = names[j][blocks[j].add_operand]
        todo = []
        for b in order:
            if b in merged:
                continue
            alias = [o for o, o2 in merged.items() if o2 is b]
            todo.append((b, Buffer(b.name, b.size, b.first, max([b.last] + [o.last for o in alias]))))
        shadows = [s for _, s in todo]
        second = None if chain else Buffer("b", blocks[0].size("in"), load_at, 4)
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
    loads = [Load(first, "input", 0)]
    if second:
        names[0]["b"] = second
        loads.append(Load(second, "input", at[0]["add"]))
    # weights: each loaded as early as it fits, but not more than WINDOW barriers before it is needed
    for j, b in enumerate(blocks):
        for key, kind, bytes_ in b.weights():
            task = at[j][kind]
            for load_at in range(max(0, task - WINDOW + 1), max(task, 1)):  # a first task's weights load at the start
                buf = Buffer("%s.%d" % (key, j), bytes_, load_at, task)
                if assign([buf], placed):
                    break
            else:
                raise ValueError("weights do not fit on chip")
            placed.append(buf)
            names[j][key] = buf
            loads.append(Load(buf, "const", task))
    return names, loads, max(b.addr + b.size for b in placed), ntasks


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


class Identity:
    """An identity block, from block_retarget.py: its descriptors are those of the template retargeted to its size."""
    down = False
    add_operand = "o2"

    def steps(self, copy, chain):
        return ([("copy", "mid", self.size("in"), ["in"])] if copy else []) + [
            (0, "o0", self.size(0), ["mid"]), (1, "o1", self.size(1), ["o0"]), (2, "o2", self.size(2), ["o1"]),
            ("add", "o3", self.size("out"), ["o2", "mid" if chain else "b"])]

    def __init__(self, spec, h, w, layouts):
        blob = R.retarget(spec["template"], h, w, layouts, spec["qs"], spec["out_scale"])
        with tempfile.NamedTemporaryFile() as f:
            f.write(blob)
            f.flush()
            parsed = R.read_template(f.name, layouts)
        _, _, _, (self.c, self.k, _, _), self.old, _, self.offsets, self.post, self.add, _ = parsed
        elf = Elf(blob)
        self.constant = elf.section("buffer.Constant.0.constant")
        self.inv, self.var = elf.section(INV + ".0.0"), elf.section(VAR + ".0.0")
        self.h, self.w, self.s = h, w, 1
        if self.c[0] != self.c[3]:
            raise ValueError("not an identity block")

    def size(self, what):
        cout = {0: self.c[1], 1: self.c[2]}.get(what, self.c[0])
        return cout * self.h * self.w

    def weights(self):
        """[(buffer name, task kind, bytes)]"""
        return [("w%d" % i, i, N.weight_bytes(self.c[i], self.c[i + 1], self.k[i])) for i in range(3)]

    def tasks(self, p, chain, last):
        """[(task kind, {field: value} of the invariant, of the variant, invariant, variant)]"""
        values = R.dpu_values(self.c, self.k, self.h, self.w, p, self.post, self.add)
        if chain:
            chain_values(self.c, self.h, self.w, values, last)
        return [(kind, values[(INV, i)], values[(VAR, i)], self.inv[i * INV_BYTES:(i + 1) * INV_BYTES],
                 self.var[i * VAR_BYTES:(i + 1) * VAR_BYTES]) for i, kind in enumerate(("copy", 0, 1, 2, "add"))]

    def weight_blocks(self, p):
        out = []
        for i, (name, _, size) in enumerate(self.weights()):
            block = bytearray(self.constant[self.offsets[i]:self.offsets[i] + size])
            for o in range(self.c[i + 1]):
                word = struct.unpack_from("<I", block, 16 * o)[0]
                struct.pack_into("<I", block, 16 * o, word - self.old[name] + p[name])
            out.append(block)
        return out


class Mlp:
    """A transformer MLP block with its residual, on tokens, from mlp_block.py. h * w is the number of tokens."""
    down = False
    add_operand = "o1"

    def __init__(self, spec, h, w, layouts):
        self.template = M.Template(spec["template"], layouts)
        self.S, self.H, self.F = h * w, self.template.H, self.template.F
        M.check_shape(self.S, self.H, self.F)
        self.c, self.s = (self.H, self.F, self.F, self.H), 1
        self.qs = spec["qs"]
        if int(self.qs[1]["x_zp"]) != int(self.qs[0]["y_zp"]) or np.float32(self.qs[1]["x_scale"]) != np.float32(
                self.qs[0]["y_scale"]):
            raise ValueError("the second linear layer must read the first one's output quantization")
        self.post, self.add = M.quantization(self.qs, spec["out_scale"], spec["out_zp"])

    def size(self, what):
        return self.S * (self.F if what == 0 else self.H)

    def steps(self, copy, chain):
        return [(0, "o0", self.size(0), ["in"]), (1, "o1", self.size(1), ["o0"]), ("add", "o3", self.size("out"), ["o1", "in"])]

    def weights(self):
        return [("w0", 0, N.weight_bytes(self.H, self.F, 1)), ("w1", 1, N.weight_bytes(self.F, self.H, 1))]

    def tasks(self, p, chain, last):
        p = dict(p, **{"in": p["inp"]})
        values = M.values(self.S, self.H, self.F, p, self.post, self.add)
        t = self.template
        return [(kind, values[(INV, i)], values[(VAR, i)], t.inv[i * INV_BYTES:(i + 1) * INV_BYTES],
                 t.var[i * VAR_BYTES:(i + 1) * VAR_BYTES]) for i, kind in enumerate((0, 1, "add"))]

    def weight_blocks(self, p):
        return self.template.weight_blocks(self.qs, p)


class Down:
    """A block with a convolution shortcut, from down_block.py."""
    down = True
    add_operand = "o2"

    def steps(self, copy, chain):
        return ([("copy", "mid", self.size("in"), ["in"])] if copy else []) + [
            ("short", "sh", self.size("sh"), ["mid"]), (0, "o0", self.size(0), ["mid"]), (1, "o1", self.size(1), ["o0"]),
            (2, "o2", self.size(2), ["o1"]), ("add", "o3", self.size("out"), ["o2", "sh"])]

    def __init__(self, spec, h, w, layouts):
        self.template = W.Template(spec["template"], layouts)
        self.c, self.h, self.w, self.s = self.template.c, h, w, spec["stride"]
        W.check_shape(self.c, h, w, self.s)
        self.qs, self.short = spec["qs"], spec["short"]
        if int(self.qs[0]["x_zp"]) or int(self.short["x_zp"]) or np.float32(self.short["x_scale"]) != np.float32(
                self.qs[0]["x_scale"]):
            raise ValueError("the block input's zero point must be 0, and the shortcut must read it with the same scale")
        self.post, self.add = W.quantization(self.qs, self.short, spec["out_scale"])

    def size(self, what):
        if what == "in":
            return self.c[0] * self.h * self.w
        if what == 0:
            return self.c[1] * self.h * self.w
        return {1: self.c[2]}.get(what, self.c[3]) * (self.h // self.s) * (self.w // self.s)

    def weights(self):
        shapes = W.convs(self.c, self.h, self.w, self.s)
        return [(name, kind, N.weight_bytes(*shapes[i][:3])) for i, (name, kind) in enumerate(zip(W.WEIGHTS, ("short", 0, 1, 2)))]

    def tasks(self, p, chain, last):
        assert chain
        values = W.values(self.c, self.h, self.w, self.s, p, self.post, self.add)
        if last:
            W.last_values(self.w, self.s, values)
        t = self.template
        return [(kind, values[(INV, i)], values[(VAR, i)], t.inv[i * INV_BYTES:(i + 1) * INV_BYTES],
                 t.var[i * VAR_BYTES:(i + 1) * VAR_BYTES]) for i, kind in enumerate(("copy", "short", 0, 1, 2, "add"))]

    def weight_blocks(self, p):
        # the template's own size gives its weight records' addresses; the shape does not enter the weight blocks
        return self.template.weight_blocks(self.qs, self.short, p)


def blocks(path, h, w, layouts, quants, relays=True, layout=None):
    """The blob running identity blocks given as [(three conv quantization dicts, output scale)] one after another on a
    template one-block blob of their channels and kernels. For `relays` and `layout` see run()."""
    return run(path, h, w, layouts, [dict(template=path, qs=qs, out_scale=s) for qs, s in quants], relays, layout)


def make_entry(proto, fifo=False, width=None, src=None, dst=None, wait=None, post=None, relocs=()):
    """A DMA list entry: (descriptor, waited barrier or None, posted barrier or None, relocations as (byte, symbol table,
    target section, addend))."""
    d = bytearray(proto)
    if width is not None:
        struct.pack_into("<Q", d, 24, width | width << 32)
    if src is not None:
        struct.pack_into("<Q", d, 40, src)
    if dst is not None:
        struct.pack_into("<Q", d, 48, dst)
    if not fifo:
        mask = lambda b: 0 if b is None else 1 << b % PHYSICAL_BARRIERS  # noqa: E731
        struct.pack_into("<QQ", d, 64, mask(post), mask(wait))
    return d, wait, post, relocs


def finish(elf, regs, lists, ntasks, nbar, constant, invariants, variants, end, pushes=None, table_at=TILE_FIFO_BARRIERS,
           others=(), tasks=None):
    """Write the DMA lists (entries from entry()), their relocations, the barrier counts and tables, the descriptors and
    the sizes into `elf`; return the blob. DPU task i waits for barrier 1 + i and posts 2 + i; the last barrier is the
    final one. An entry may carry a fifth item, whether it is ordered (waits for the transfers before it in its list);
    otherwise the head of each list and the DPU FIFO write are, as the compiler has them. `pushes` {(round, half): offset
    in the constant buffer} holds the table words of barriers 64 and up, pushed into the barrier FIFO by the program.
    `table_at` is where the first barrier table sits in the constant buffer; `others` are the (wait, signal) barriers of
    tasks that are neither DPU tasks nor transfers (SHAVE invocations); `tasks` the DPU tasks' (wait, signal) barriers when
    they are not 1 + i and 2 + i."""
    final = nbar - 1
    for section, entries in lists.items():
        data, relocs = bytearray(), {}
        for i, (d, _, _, refs, *flag) in enumerate(entries):
            d = bytearray(d)
            struct.pack_into("<Q", d, 0, 0)
            ordered = flag[0] if flag else i == 0 or (section == "task.dma.0.0" and i == 4)
            regs.set("task.dma.", d, "dma_cfg_fields.dma_cfg_fields_ord", int(ordered))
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
        for _, wait, post, _, *_ in entries:
            if wait is not None:
                consumers[wait] += 1
            if post is not None:
                producers[post] += 1
    for wait, post in list(tasks or [(1 + t, 2 + t) for t in range(ntasks)]) + list(others):
        if wait is not None:
            consumers[wait] += 1
        if post is not None:
            producers[post] += 1
    managed = bytearray()
    for b in range(nbar):
        following = b + PHYSICAL_BARRIERS if b + PHYSICAL_BARRIERS < nbar else 0xFFFFFFFF
        physical, slot = b % PHYSICAL_BARRIERS, b // PHYSICAL_BARRIERS
        managed += struct.pack("<IHHHxxIII", following, producers[b], consumers[b], physical, 0, 0, 0)
        word = producers[b] | consumers[b] << 16
        if b == final:  # the host waits for it
            word = (producers[b] | FINAL_FLAG) | (consumers[b] + 1) << 16
        if slot < SLOTS:
            struct.pack_into("<I", constant, table_at + 4 * (SLOTS * physical + slot), word)
        else:  # in the block pushed for its round and half of the physical barriers
            half = physical // 8
            at = pushes[(b // (PHYSICAL_BARRIERS * SLOTS), half)]
            struct.pack_into("<I", constant, at + 4 * (SLOTS * (physical - 8 * half) + slot % SLOTS), word)

    elf.set("buffer.Constant.0.constant", constant)
    elf.set("program.managedBarrier", managed)
    if INV + ".0.0" in elf.index:  # a program of SHAVE tasks only has no DPU descriptors
        elf.set(INV + ".0.0", invariants)
        elf.set(VAR + ".0.0", variants)
    mapped = elf.section("program.mapped_inference")
    struct.pack_into("<I", mapped, 4, final)
    struct.pack_into("<I", mapped, 0x50, nbar)
    elf.resize("buffer.CMX_NN.0", end)
    return elf.bytes()


def run(skeleton, h, w, layouts, specs, relays=True, layout=None):
    """The blob running the blocks `specs` one after another on an input of height h and width w. Each is a dict with
    `template`, `qs` (three conv quantization dicts), `out_scale`, and for a block with a convolution shortcut `short` (its
    quantization dict) and `stride`. A transformer MLP block has "mlp": True, `qs` of its two linear layers and `out_zp`; a
    run of them works on h * w tokens. `skeleton` is a one-block identity blob, or for MLP blocks one MLP block's blob of
    the same hidden size, which supplies the ELF sections that do not depend on the blocks. `relays` False leaves the relays out, which is unsafe once barriers are reused: only for showing
    that barrier_check.py notices. `layout` is "chained", "separate" or None for the module's choice."""
    assert layout in (None, "chained", "separate")
    n = len(specs)
    for j in range(1, n):
        if np.float32(specs[j]["qs"][0]["x_scale"]) != np.float32(specs[j - 1]["out_scale"]) or int(
                specs[j]["qs"][0]["x_zp"]) != int(specs[j - 1].get("out_zp", 0)):
            raise ValueError("block %d's input quantization must be block %d's output quantization" % (j + 1, j))
    tokens = bool(specs[0].get("mlp"))
    if any(bool(s.get("mlp")) != tokens for s in specs):
        raise ValueError("MLP blocks on tokens cannot be mixed with conv blocks")
    regs = Registers(layouts)
    parts, hh, ww = [], h, w
    for spec in specs:
        part = (Mlp if tokens else Down if spec.get("short") is not None else Identity)(spec, hh, ww, layouts)
        if parts and part.c[0] != parts[-1].c[3]:
            raise ValueError("a block of %d input channels after one of %d output channels" % (part.c[0], parts[-1].c[3]))
        parts.append(part)
        hh, ww = hh // part.s, ww // part.s
    plain = all(isinstance(p, Identity) for p in parts) and len({tuple(p.c) for p in parts}) == 1
    if layout == "separate" and not plain:
        raise ValueError("only identity blocks of one shape can be separate")
    refusal = None
    for chain in [layout == "chained"] if layout else [False] if plain and n == 1 else [True, False] if plain else [True]:
        count = sum(len(tasks_of(parts, j, chain)) for j in range(n))
        if count > MAX_TASKS:
            refusal = ValueError("%d tasks: one descriptor load holds %d" % (count, MAX_TASKS))
            continue
        try:
            names, loads, end, ntasks = plan(parts, chain)
            break
        except ValueError as e:
            refusal = e
    else:
        raise refusal
    nbar = ntasks + 3
    assert nbar <= PHYSICAL_BARRIERS * SLOTS
    def descriptor(section, index):
        return bytearray(elf.section(section)[index * DMA:(index + 1) * DMA])

    if tokens:
        # an MLP block's blob: the input load follows the DPU FIFO write in list 0.0, the first weight load heads list 1.0
        # and the output is the last transfer of list 0.1
        elf = Elf(open(skeleton, "rb").read())
        own = M.Template(skeleton, layouts)
        reshape_tokens(elf, (own.S, own.H), (h * w, parts[0].H))
        dmas = {"inp": ("task.dma.0.0", 5), "w0": ("task.dma.1.0", 0),
                "o3": ("task.dma.0.1", len(elf.section("task.dma.0.1")) // DMA - 1)}
    else:
        elf = Elf(R.retarget(skeleton, h, w, layouts))
        with tempfile.NamedTemporaryFile() as f:
            f.write(elf.bytes())
            f.flush()
            parsed = R.read_template(f.name, layouts)
        own, dmas = parsed[3][0], parsed[5]
        reshape_io(elf, (own[0], h, w), (own[0], h, w), (parts[0].c[0], h, w), (parts[-1].c[3], hh, ww))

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
        wanted = tasks_of(parts, j, chain)
        for kind, inv_values, var_values, inv, var in part.tasks(p, chain, j + 1 == n):
            if kind not in wanted:
                continue
            task = len(variants) // VAR_BYTES
            inv, var = bytearray(inv), bytearray(var)
            for key, value in inv_values.items():
                regs.set(INV, inv, key, value)
            for key, value in var_values.items():
                regs.set(VAR, var, key, value)
            position(regs, inv, var, task, ntasks)
            invariants += inv
            variants += var
        for (name, _, _), block in zip(part.weights(), part.weight_blocks(p)):
            constant += bytes(-len(constant) % 64)
            weight_at[names[j][name]] = len(constant)
            constant += block

    assert len(variants) == ntasks * VAR_BYTES
    constant_symbol = ("symtab", "buffer.Constant.0.constant")
    # DMA lists. Each entry: (descriptor, {field offset: value}, wait barrier or None, posted barrier or None, relocations)
    def entry(kind, width=None, src=None, dst=None, wait=None, post=None, relocs=()):
        return make_entry(protos[kind], kind == "fifo", width, src, dst, wait, post, relocs)

    def load(x):
        if x.source == "input":
            reloc = ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", 0),)
            kind = "input"
        else:
            reloc = ((40, "symtab", "buffer.Constant.0.constant", weight_at[x.buffer]),)
            kind = "const"
        # the input loads of the template start right after the DPU FIFO write, in their list's order
        wait = x.wait if x.source == "const" or x.wait else None
        return entry(kind, x.buffer.size, 0, CMX + x.buffer.addr, wait, 1 + x.reader, reloc)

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

    return finish(elf, regs, lists, ntasks, nbar, constant, invariants, variants, end)


def pushed_round(b):
    """(round, half) of the barrier FIFO push that brings barrier b's counts, or None for the first 64."""
    table = PHYSICAL_BARRIERS * SLOTS
    return None if b < table else (b // table, (b % PHYSICAL_BARRIERS) // 8)


def check_pushes(lists, ntasks, pushes, tasks=None):
    """Nothing may touch a barrier of a pushed round before its push lands. A push is followed in its list by an ordered
    load whose signal (barrier a) then implies it; an entry is safe if it comes after the push in that list, or waits for
    a barrier not below a (barrier completion follows the chain of tasks). DPU task j waits for 1 + j."""
    after = {}
    for section, entries in lists.items():
        for k, e in enumerate(entries):
            if len(e) > 4 and e[4] and e[1] is not None and e[2] is None and bytes(e[0][48:52]) != bytes(4) and \
                    struct.unpack_from("<I", e[0], 48)[0] & 0xFFFF0000 == FIFO_REGISTER:
                rh = [x for x, at in pushes.items() if any(r[3] == at for r in e[3])][0]
                after[rh] = (section, k, entries[k + 1][2])
    assert set(after) == set(pushes), "a push is missing"
    for section, entries in lists.items():
        for k, (_, wait, post, _, *_) in enumerate(entries):
            for b in (wait, post):
                rh = None if b is None else pushed_round(b)
                if rh is None:
                    continue
                s_, k_, a = after[rh]
                if not ((section == s_ and k > k_) or (wait is not None and wait >= a)):
                    raise AssertionError("%s entry %d touches barrier %d before its push" % (section, k, b))
    # task j starts once barrier 1 + j is done, and then signals 2 + j (and its own wait was signalled by task j - 1, so
    # this covers the barriers tasks wait for too); `tasks` gives other (wait, signal) pairs, SHAVE stages included
    for j, (wait, post) in enumerate(tasks or [(1 + t, 2 + t) for t in range(ntasks)]):
        rh = pushed_round(post)
        if rh and wait < after[rh][2]:
            raise AssertionError("task %d signals barrier %d before its push" % (j, post))


def config_protos(elf, path, layouts):
    """The records of a template's program head by what they do: the barrier table write, the DPU invariant and variant
    loads, the start and the DPU FIFO write (entries 0 to 4 of list 0.0 in a blob of DPU tasks only)."""
    dec = C.decode(path, layouts)
    head = sorted(k for k in dec if k[0] == "task.dma.0.0")
    source = {}
    rel = elf.section("rela.task.dma.0.0.symtab")
    for j in range(len(rel) // 24):
        at, info, _ = struct.unpack_from("<QQq", rel, 24 * j)
        if at % DMA == 40:
            source[at // DMA] = elf.symbol_name(info >> 32)
    pick = {}
    for _, i in head:
        f = dec[("task.dma.0.0", i)]
        name = source.get(i, "")
        role = ("fifo" if f["dma_dst_addr.dma_dst"] == 0x2F010000 else "doorbell" if f["dma_dst_addr.dma_dst"] == 0x2F000000
                else "inv" if name == INV + ".0.0" else "var" if name == VAR + ".0.0"
                else "start" if name == "buffer.DDR.0" and not f["dma_width.dma_width_src"] else None)
        if role and role not in pick:
            pick[role] = bytearray(elf.section("task.dma.0.0")[i * DMA:(i + 1) * DMA])
    return pick


def linear(template, S, layouts, q, pre=None):
    """The blob of one int8 linear layer on S tokens whose weights are streamed through on-chip memory (linear_block.py):
    one task per chunk of the template's output channels, weights double-buffered and loaded on both DMA lists, each
    chunk's output written to its columns of the network output. `q`: weights [N, K, 1, 1] int8, w_scale [N], bias [N] or
    None, x_scale, x_zp, y_scale, y_zp (no zero points or scales of x and y for fp16 activations).

    `pre` puts a SHAVE kernel before the layer in the same program: dict(kernel=shave_task.TokenKernel of the template,
    tile=tokens an invocation, constants=its row tensors' values). Then the graph's input goes to the kernel, whose output
    is the layer's input on chip; the template is a compiler blob of the kernel and one chunk of the layer."""
    t = LB.Template(template, layouts)
    K, c = t.K, t.c
    N_ = q["weights"].shape[0]
    LB.check_shape(S, K, N_)
    if q["weights"].shape[1] != K or N_ % c:
        raise ValueError("the template's chunk of %d channels does not divide %d, or K is not %d" % (c, N_, K))
    n = N_ // c
    nbar = n + 3
    final = nbar - 1
    regs = Registers(layouts)
    elf = Elf(open(template, "rb").read())
    e = t.e  # bytes an activation: 1 (uint8) or 2 (fp16)
    reshape_linear(elf, (t.S, K, t.N), (S, K, N_), 8 * e)

    def descriptor(section, index):
        return bytearray(elf.section(section)[index * DMA:(index + 1) * DMA])

    protos = config_protos(elf, template, layouts)
    protos.update({k: descriptor(*v) for k, v in t.dmas.items()})
    # on-chip: the input, two weight buffers and two output buffers (and with a kernel before: the graph's input and the
    # kernel's row tensors; the kernel's output is the layer's input)
    wbytes = N.weight_bytes(K, c, 1)
    at, place = HEAP, {}
    rows = sum(r == "row" for r, _ in pre["kernel"].roles) if pre else 0
    extra = ([("x", S * K * e)] + [("row%d" % i, K * 2) for i in range(rows)]) if pre else []
    for name, size in [("in", S * K * e), ("w0", wbytes), ("w1", wbytes), ("o0", S * c * e), ("o1", S * c * e)] + extra:
        place[name] = at
        at += -(-size // 256) * 256
    end = at
    if end > MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x" % end)
    slots = descriptor_slots(n)
    table = PHYSICAL_BARRIERS * SLOTS  # barriers whose counts the first FIFO write holds
    halves = [(r, h) for r in range(1, -(-nbar // table)) for h in (0, 1) if table * r + 8 * h < nbar]
    # the constant buffer starts with the DPU FIFO word and the barrier table; with SHAVE units the words of their FIFOs
    # come first (0 and 0x40), then the DPU's (0x80) and the table (0xC0), as the compiler lays them out
    dpu_word, table_at = (0x80, 0xC0) if pre else (0, TILE_FIFO_BARRIERS)
    pushes = {rh: table_at + BARRIER_TABLE + PUSH_BYTES * k for k, rh in enumerate(halves)}
    constant = bytearray(table_at + BARRIER_TABLE + PUSH_BYTES * len(halves))
    struct.pack_into("<I", constant, dpu_word, slots[0][1] >> 5)
    shave = None
    if pre:  # its invocations wait for barrier 0 (the start and the input) and signal 1, which the first DPU task waits for
        shave = pre["kernel"].attach(elf, regs, S, pre["tile"], place["x"], place["in"], constant, pre["constants"],
                                     [place["row%d" % i] for i in range(rows)], 0, 1)
        for at_, word in shave["words"].items():
            struct.pack_into("<I", constant, at_, word)
    invariants, variants, weight_at = bytearray(), bytearray(), []
    post = None if t.fp16 else (int(q["x_zp"]), int(q["y_zp"]))
    for i in range(n):
        p = {"in": place["in"], "out": place["o%d" % (i % 2)], "w": place["w%d" % (i % 2)]}
        inv, var = bytearray(t.inv), bytearray(t.var)
        for (section, _), fields in LB.values(S, K, c, p, post).items():
            for key, value in fields.items():
                regs.set(section, inv if section == INV else var, key, value)
        position(regs, inv, var, i, n)
        invariants += inv
        variants += var
        constant += bytes(-len(constant) % 64)
        weight_at.append(len(constant))
        constant += t.weight_block(q, i * c, (i + 1) * c, p["w"])

    def entry(kind, wait=None, post_=None, relocs=(), src=0, dst=0, widths=None, rows=None):
        d, w_, p_, r_ = make_entry(protos[kind], kind == "fifo", None, src, dst, wait, post_, relocs)
        if widths:
            for key, value in (("dma_width.dma_width_src", widths[0]), ("dma_width.dma_width_dst", widths[1]),
                               ("dma_remote_width_fetch.dma_remote_width_fetch", widths[0])):
                regs.set("task.dma.", d, key, value)
        if rows:  # rows of `widths[1]` bytes, `rows[1]` apart, at the destination
            for key, value in (("dma_cfg_fields.dma_cfg_fields_num_dim", 1), ("dma_dim_size.dma_dim_size_dst_1", rows[0] - 1),
                               ("dma_list_size.dma_list_size_dst", rows[0] - 1), ("dma_stride_dst_1.dma_stride_dst_1", rows[1])):
                regs.set("task.dma.", d, key, value)
        return d, w_, p_, r_

    constant_symbol = ("symtab", "buffer.Constant.0.constant")

    def descriptors(batch, wait=None):
        """The loads of one batch of 32 tasks' invariants and variants into their slots."""
        first, last = REGION * batch, min(n, REGION * (batch + 1))
        return [make_entry(protos["inv"], False, INV_BYTES * (last - first), 0, CMX + slots[first][0], wait,
                           relocs=((40, "symtab", INV + ".0.0", INV_BYTES * first),)),
                make_entry(protos["var"], False, VAR_BYTES * (last - first), 0, CMX + slots[first][1], wait,
                           relocs=((40, "symtab", VAR + ".0.0", VAR_BYTES * first),))]

    batches = -(-n // REGION)
    config = ([(bytearray(protos["fifo"]), None, None, ((40, *constant_symbol, table_at),), True)]
              + [e + (False,) for b in range(min(batches, 2)) for e in descriptors(b)]
              + (shave["loads"] if shave else [])
              + [make_entry(protos["start"], post=0, relocs=((40, "symtab", "buffer.DDR.0", 0),
                                                              (48, "symtab", "buffer.DDR.0", 0))) + (False,)])
    if shave:  # the input and the kernel's rows, both signalling barrier 0, before the DPU FIFO write that waits for it
        config += [entry("inp", None, 0, ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", 0),), dst=CMX + place["x"],
                         widths=(S * K * e, S * K * e)) + (False,)] + shave["row_loads"]
    config += [make_entry(protos["doorbell"], wait=0, relocs=((40, *constant_symbol, dpu_word),)) + (True,)]
    config += shave["doorbells"] if shave else []

    def push(r, h, wait):
        """The barrier FIFO write of the next four slots of physical barriers 8h..8h+7 (round r), from the constant."""
        d, w_, p_, r_ = make_entry(protos["fifo"], False, None, 0, FIFO_REGISTER + FIFO_ROW * 8 * h, wait, None,
                                   ((40, *constant_symbol, pushes[(r, h)]),))
        for key, value in (("dma_width.dma_width_src", PUSH_BYTES), ("dma_remote_width_fetch.dma_remote_width_fetch", PUSH_BYTES),
                           ("dma_list_size.dma_list_size_dst", 7), ("dma_dim_size.dma_dim_size_dst_1", 7)):
            regs.set("task.dma.", d, key, value)
        return d, w_, p_, r_, True

    # before chunk i's load (and fencing it): batch b's descriptors, REFILL_AHEAD tasks before the batch (its region's
    # tasks two batches back are done by then), and each barrier FIFO push, before the load that signals the barrier just
    # under the pushed ones (so nothing touches them before the push; the half's earlier slots are all used by then)
    before = {}
    for b in range(2, batches):
        before.setdefault(REGION * b - REFILL_AHEAD, []).append(("descriptors", b))
    for r, h in halves:
        i = min(table * r + 8 * h - 2, n - 1)
        if i < table * r + 8 * h - 9:  # its wait (barrier i) must follow the half's last barrier of the round before
            raise ValueError("%d tasks: no load to push barrier round %d half %d before" % (n, r, h))
        before.setdefault(i, []).append(("push", (r, h)))

    def load(i):
        # chunk i's buffer is free once task i - 2 is done; the first chunk heads list 1.0 and waits for the start
        wait = 0 if i == 0 else None if i == 1 else i
        out = []
        for kind, arg in before.get(i, []):
            out += [e + (False,) for e in descriptors(arg, wait)] if kind == "descriptors" else [push(*arg, wait)]
        out.append(entry("const", wait, 1 + i, ((40, "symtab", "buffer.Constant.0.constant", weight_at[i]),),
                         dst=CMX + place["w%d" % (i % 2)], widths=(wbytes, wbytes)) + (bool(out),))
        return out

    inputs = [] if shave else [entry("inp", None, 1, ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", 0),),
                                      dst=CMX + place["in"], widths=(S * K * e, S * K * e))]
    # chunk i's output goes once task i is done, and frees its buffer for task i + 2
    outputs = [entry("output", 2 + i, 3 + i if i + 2 < n else final,
                     ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", i * c * e),), src=CMX + place["o%d" % (i % 2)],
                     widths=(S * c * e, c * e), rows=(S, N_ * e) if S > 1 else None) for i in range(n)]
    lists = {"task.dma.0.0": config + inputs + [e for i in range(1, n, 2) for e in load(i)],
             "task.dma.1.0": [e for i in range(0, n, 2) for e in load(i)], "task.dma.0.1": outputs}
    check_pushes(lists, n, pushes)
    if shave:
        pre["kernel"].set_work_items(elf, regs, lists)
    elif n <= REGION:  # as before: the compiler's order flags (list heads and the DPU FIFO write), byte for byte
        lists = {k: [e[:4] for e in v] for k, v in lists.items()}
    return finish(elf, regs, lists, n, nbar, constant, invariants, variants, end, pushes, table_at,
                  shave["others"] if shave else ())



def linear_split(template, S, layouts, q):
    """The blob of an int8 linear layer whose chunks fit on chip only with K cut in two (linear_block.SplitTemplate): for
    each chunk of c output channels a partial-sum task over the first half of K, then all chunks over the second half, each
    writing fp16 partial sums into its half's partial tensor [S, N]; one elementwise task adds the two into the uint8 output
    [S, N], which one transfer writes out. Weights double-buffered as in linear(), the descriptor ring and barrier pushes
    too. `q` as for linear()."""
    t = LB.SplitTemplate(template, layouts)
    K, Kh, c, H = t.K, t.Kh, t.c, LB.HALVES
    N_ = q["weights"].shape[0]
    LB.check_shape(S, K, N_)
    if q["weights"].shape[1] != K or N_ % c:
        raise ValueError("the template's chunk of %d channels does not divide %d, or K is not %d" % (c, N_, K))
    chunks = N_ // c
    n = H * chunks + 1  # the partial tasks, then the add
    nbar = n + 3
    final = nbar - 1
    regs = Registers(layouts)
    elf = Elf(open(template, "rb").read())
    reshape_linear(elf, (t.S, K, c), (S, K, N_))

    def descriptor(section, index):
        return bytearray(elf.section(section)[index * DMA:(index + 1) * DMA])

    protos = {"fifo": descriptor("task.dma.0.0", 0), "inv": descriptor("task.dma.0.0", 1),
              "var": descriptor("task.dma.0.0", 2), "start": descriptor("task.dma.0.0", 3),
              "doorbell": descriptor("task.dma.0.0", 4)}
    protos.update({k: descriptor(*v) for k, v in t.dmas.items()})
    wbytes = N.weight_bytes(Kh, c, 1)
    at, place = HEAP, {}
    for name, size in ([("in%d" % h, S * Kh) for h in range(H)] + [("w0", wbytes), ("w1", wbytes)]
                       + [("p%d" % h, 2 * S * N_) for h in range(H)] + [("out", S * N_)]):
        place[name] = at
        at += -(-size // 256) * 256
    end = at
    if end > MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x" % end)
    slots = descriptor_slots(n)
    table = PHYSICAL_BARRIERS * SLOTS
    halves = [(r, h) for r in range(1, -(-nbar // table)) for h in (0, 1) if table * r + 8 * h < nbar]
    pushes = {rh: TILE_FIFO_BARRIERS + BARRIER_TABLE + PUSH_BYTES * k for k, rh in enumerate(halves)}
    constant = bytearray(TILE_FIFO_BARRIERS + BARRIER_TABLE + PUSH_BYTES * len(halves))
    struct.pack_into("<I", constant, 0, slots[0][1] >> 5)
    invariants, variants, weight_at = bytearray(), bytearray(), []
    for i in range(n - 1):
        h, j = divmod(i, chunks)
        p = {"in": place["in%d" % h], "out": place["p%d" % h] + 2 * c * j, "w": place["w%d" % (i % 2)]}
        inv, var = bytearray(t.inv[h]), bytearray(t.var[h])
        for (section, _), fields in LB.partial_values(S, N_, p, q["x_zp"]).items():
            for key, value in fields.items():
                regs.set(section, inv if section == INV else var, key, value)
        position(regs, inv, var, i, n)
        invariants += inv
        variants += var
        constant += bytes(-len(constant) % 64)
        weight_at.append(len(constant))
        constant += t.weight_block(q, h, j * c, (j + 1) * c, p["w"])
    inv, var = bytearray(t.inv[H]), bytearray(t.var[H])
    for (section, _), fields in LB.add_values(S, N_, {"p0": place["p0"], "p1": place["p1"], "out": place["out"]},
                                              q["y_scale"], q["y_zp"]).items():
        for key, value in fields.items():
            regs.set(section, inv if section == INV else var, key, value)
    position(regs, inv, var, n - 1, n)
    invariants += inv
    variants += var

    def entry(kind, wait=None, post_=None, relocs=(), src=0, dst=0, widths=None, rows=None):
        d, w_, p_, r_ = make_entry(protos[kind], kind == "fifo", None, src, dst, wait, post_, relocs)
        if widths:
            for key, value in (("dma_width.dma_width_src", widths[0]), ("dma_width.dma_width_dst", widths[1]),
                               ("dma_remote_width_fetch.dma_remote_width_fetch", widths[0])):
                regs.set("task.dma.", d, key, value)
        if rows is not None:  # rows of `widths[0]` bytes, `rows[1]` apart, at the source; one row is a plain copy
            many = rows[0] > 1
            for key, value in (("dma_cfg_fields.dma_cfg_fields_num_dim", int(many)),
                               ("dma_dim_size.dma_dim_size_src_1", rows[0] - 1), ("dma_list_size.dma_list_size_src", rows[0] - 1),
                               ("dma_stride_src_1.dma_stride_src_1", rows[1] if many else 0)):
                regs.set("task.dma.", d, key, value)
        return d, w_, p_, r_

    constant_symbol = ("symtab", "buffer.Constant.0.constant")

    def descriptors(batch, wait=None):
        first, last = REGION * batch, min(n, REGION * (batch + 1))
        return [make_entry(protos["inv"], False, INV_BYTES * (last - first), 0, CMX + slots[first][0], wait,
                           relocs=((40, "symtab", INV + ".0.0", INV_BYTES * first),)),
                make_entry(protos["var"], False, VAR_BYTES * (last - first), 0, CMX + slots[first][1], wait,
                           relocs=((40, "symtab", VAR + ".0.0", VAR_BYTES * first),))]

    batches = -(-n // REGION)
    config = ([(bytearray(protos["fifo"]), None, None, ((40, *constant_symbol, TILE_FIFO_BARRIERS),), True)]
              + [e + (False,) for b in range(min(batches, 2)) for e in descriptors(b)]
              + [make_entry(protos["start"], post=0, relocs=((40, "symtab", "buffer.DDR.0", 0),
                                                              (48, "symtab", "buffer.DDR.0", 0))) + (False,),
                 make_entry(protos["doorbell"], wait=0, relocs=((40, *constant_symbol, 0),)) + (True,)])

    def push(r, h, wait):
        d, w_, p_, r_ = make_entry(protos["fifo"], False, None, 0, FIFO_REGISTER + FIFO_ROW * 8 * h, wait, None,
                                   ((40, *constant_symbol, pushes[(r, h)]),))
        for key, value in (("dma_width.dma_width_src", PUSH_BYTES), ("dma_remote_width_fetch.dma_remote_width_fetch", PUSH_BYTES),
                           ("dma_list_size.dma_list_size_dst", 7), ("dma_dim_size.dma_dim_size_dst_1", 7)):
            regs.set("task.dma.", d, key, value)
        return d, w_, p_, r_, True

    loads = n - 1  # one weight load per partial task; the add has none
    before = {}
    for b in range(2, batches):
        before.setdefault(min(REGION * b - REFILL_AHEAD, loads - 1), []).append(("descriptors", b))
    for r, h in halves:
        i = min(table * r + 8 * h - 2, loads - 1)
        if i < table * r + 8 * h - 9:
            raise ValueError("%d tasks: no load to push barrier round %d half %d before" % (n, r, h))
        before.setdefault(i, []).append(("push", (r, h)))

    def load(i):
        wait = 0 if i == 0 else None if i == 1 else i
        out = []
        for kind, arg in before.get(i, []):
            out += [e + (False,) for e in descriptors(arg, wait)] if kind == "descriptors" else [push(*arg, wait)]
        out.append(entry("const", wait, 1 + i, ((40, "symtab", "buffer.Constant.0.constant", weight_at[i]),),
                         dst=CMX + place["w%d" % (i % 2)], widths=(wbytes, wbytes)) + (bool(out),))
        return out

    # the input, half by half: rows of K / 2 bytes, K apart, into a half tensor [S, K / 2]; both signal barrier 1
    inputs = [entry("inp%d" % h, None, 1, ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", h * Kh),),
                    dst=CMX + place["in%d" % h], widths=(Kh, S * Kh), rows=(S, K)) + (False,)
              for h in range(H)]
    # the add (task n - 1) signals barrier n + 1; then the output. Alone at the head of its list it would look at that
    # barrier from the start, so empty transfers (relays) walk the program first, as in run()
    relays = [make_entry(protos["start"], wait=b, post=b + 1, relocs=((40, "symtab", "buffer.DDR.0", 0),
                                                                     (48, "symtab", "buffer.DDR.0", 0)))
              for b in range(WINDOW, n + 1, WINDOW)]
    output = entry("output", n + 1, final, ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", 0),),
                   src=CMX + place["out"], widths=(S * N_, S * N_))
    lists = {"task.dma.0.0": config + inputs + [e for i in range(1, loads, 2) for e in load(i)],
             "task.dma.1.0": [e for i in range(0, loads, 2) for e in load(i)],
             "task.dma.0.1": [e + (k == 0,) for k, e in enumerate(relays + [output])]}
    check_pushes(lists, n, pushes)
    return finish(elf, regs, lists, n, nbar, constant, invariants, variants, end, pushes)
