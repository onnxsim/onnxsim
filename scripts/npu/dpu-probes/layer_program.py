"""Programs of several stages: fp16 x int8 linear layers on the DPU (blob_sched.linear()'s streaming, one task per chunk
of output channels) and SHAVE stages (shave_task.ShaveProgram calls) in one program, every activation between them kept
on chip; PLaMo 3's MLP (RMSNorm, gate/up, SwiGLU, down) as one program.

Barriers follow the program's items in order: a SHAVE stage or a DPU task waits for barrier b and signals b + 1, the next
item waiting for b + 1. A layer's task i loads its weights signalling the barrier the task waits for, once the task two
before (in the whole program) has signalled; its output transfer waits for the task and signals the next barrier, so the
task two after waits for it (its output buffer is free) and, after a layer's last task, the item after the layer waits
for it (the layer's output is all written): each layer takes one barrier more than its tasks. Barrier 0 is the start;
the graph's input and the SHAVE constants signal the first item's barrier (0 if it is a SHAVE stage, 1 if a task).

Usage:
  p = Program(skeleton, layouts)      # skeleton: the compiler's blob of RMSNorm then one chunk of a linear layer
  p.buffer(...); p.shave([...]); p.linear(template, q, src, dst); blob = p.build(S, (S, K), (S, N))
"""
import struct

import blob_sched as B
import linear_block as LB
import nchain_retarget as N
import shave_task as ST

SHAVE_WORDS, DPU_WORD, TABLE_AT = 0x00, 0x80, 0xC0  # the constant buffer of a program of both engines


class Program:
    def __init__(self, skeleton, layouts):
        self.skeleton, self.layouts = skeleton, layouts
        self.base = ST.TokenKernel(skeleton, layouts, alone=False)
        self.sp = ST.ShaveProgram(self.base, layouts)  # on-chip buffers and the SHAVE calls
        self.items = []

    def buffer(self, name, nbytes, role=None, values=None):
        return self.sp.buffer(name, nbytes, role, values)

    def shave(self, calls):
        """One SHAVE stage: calls [(kernel, unit, tensors, scalars)] as for ShaveProgram.call()."""
        stage = sum(kind == "shave" for kind, _ in self.items)
        for kernel, unit, tensors, scalars in calls:
            self.sp.call(kernel, unit, stage, tensors, scalars)
        self.items.append(("shave", stage))

    def linear(self, template, q, src, dst):
        """One fp16 layer: `template` the compiler's blob of one chunk of it, `q` dict(weights [N, K, 1, 1] int8, w_scale
        [N], bias None), `src` the name of its input buffer ([S, K] packed), `dst` "output" (the graph's output) or a
        function of an output column giving (buffer name, byte offset of that column's first row, bytes between rows)."""
        self.items.append(("linear", dict(t=LB.Template(template, self.layouts), q=q, src=src, dst=dst)))

    def build(self, S, io_in, io_out):
        regs = B.Registers(self.layouts)
        elf = B.Elf(open(self.skeleton, "rb").read())
        sk = LB.Template(self.skeleton, self.layouts)
        protos = B.config_protos(elf, self.skeleton, self.layouts)
        protos.update({k: bytearray(elf.section(s_)[i * B.DMA:(i + 1) * B.DMA]) for k, (s_, i) in sk.dmas.items()})
        layers = [x for kind, x in self.items if kind == "linear"]
        for L in layers:
            t = L["t"]
            if not t.fp16:
                raise ValueError("only fp16 layers")
            L["N"] = L["q"]["weights"].shape[0]
            if L["q"]["weights"].shape[1] != t.K or L["N"] % t.c:
                raise ValueError("the template's chunk of %d does not divide %d, or K is not %d" % (t.c, L["N"], t.K))
            L["n"] = L["N"] // t.c
            LB.check_shape(S, t.K, L["N"])
        e = 2
        wbytes = max(N.weight_bytes(L["t"].K, L["t"].c, 1) for L in layers)
        obytes = max(S * L["t"].c * e for L in layers)
        place = {name: self.buffer(name, size) for name, size in (("w0", wbytes), ("w1", wbytes), ("o0", obytes), ("o1", obytes))}
        place.update(self.sp.places)
        if self.items[-1][0] != "linear" or self.items[-1][1]["dst"] != "output":
            raise ValueError("the program must end with a layer writing the graph's output")
        b0, stage_bar, steps, nbar, late = plan([(kind, x if kind == "shave" else x["n"]) for kind, x in self.items])
        layer_of = [L for kind, L in self.items if kind == "linear" for _ in range(L["n"])]
        chunk_of = [i for kind, L in self.items if kind == "linear" for i in range(L["n"])]
        tasks = [(layer_of[j], chunk_of[j], w, p_) for j, (w, p_) in enumerate(steps)]  # (layer, chunk, wait, signal)
        final = nbar - 1
        n = len(tasks)
        slots = B.descriptor_slots(n)
        table = B.PHYSICAL_BARRIERS * B.SLOTS
        halves = [(r, h) for r in range(1, -(-nbar // table)) for h in (0, 1) if table * r + 8 * h < nbar]
        pushes = {rh: TABLE_AT + B.BARRIER_TABLE + B.PUSH_BYTES * k for k, rh in enumerate(halves)}
        constant = bytearray(TABLE_AT + B.BARRIER_TABLE + B.PUSH_BYTES * len(halves))
        struct.pack_into("<I", constant, DPU_WORD, slots[0][1] >> 5)
        shave = self.sp.attach(elf, regs, constant, lambda s: stage_bar[s], b0, enqueue=late)
        # descriptors and weight blocks
        invariants, variants, weight_at = bytearray(), bytearray(), []
        for j, (L, i, wait, post) in enumerate(tasks):
            t = L["t"]
            p = {"in": place[L["src"]], "out": place["o%d" % (j % 2)], "w": place["w%d" % (j % 2)]}
            inv, var = bytearray(t.inv), bytearray(t.var)
            for (section, _), fields in LB.values(S, t.K, t.c, p, None).items():
                for key, value in fields.items():
                    regs.set(section, inv if section == B.INV else var, key, value)
            B.position(regs, inv, var, j, n, (wait, post))
            invariants += inv
            variants += var
            constant += bytes(-len(constant) % 64)
            weight_at.append(len(constant))
            constant += t.weight_block(L["q"], i * t.c, (i + 1) * t.c, p["w"])

        def entry(kind, wait=None, post_=None, relocs=(), src=0, dst=0, widths=None, rows=None):
            d, w_, p_, r_ = B.make_entry(protos[kind], kind == "fifo", None, src, dst, wait, post_, relocs)
            if widths:
                for key, value in (("dma_width.dma_width_src", widths[0]), ("dma_width.dma_width_dst", widths[1]),
                                   ("dma_remote_width_fetch.dma_remote_width_fetch", widths[0])):
                    regs.set("task.dma.", d, key, value)
            if rows:  # rows of `widths[1]` bytes, `rows[1]` apart, at the destination
                for key, value in (("dma_cfg_fields.dma_cfg_fields_num_dim", 1), ("dma_dim_size.dma_dim_size_dst_1", rows[0] - 1),
                                   ("dma_list_size.dma_list_size_dst", rows[0] - 1), ("dma_stride_dst_1.dma_stride_dst_1", rows[1])):
                    regs.set("task.dma.", d, key, value)
            return d, w_, p_, r_

        csym = ("symtab", "buffer.Constant.0.constant")

        def descriptors(batch, wait=None):
            first, last = B.REGION * batch, min(n, B.REGION * (batch + 1))
            return [B.make_entry(protos["inv"], False, B.INV_BYTES * (last - first), 0, B.CMX + slots[first][0], wait,
                                 relocs=((40, "symtab", B.INV + ".0.0", B.INV_BYTES * first),)),
                    B.make_entry(protos["var"], False, B.VAR_BYTES * (last - first), 0, B.CMX + slots[first][1], wait,
                                 relocs=((40, "symtab", B.VAR + ".0.0", B.VAR_BYTES * first),))]

        batches = -(-n // B.REGION)
        name, nbytes = self.sp.input
        config = ([(bytearray(protos["fifo"]), None, None, ((40, *csym, TABLE_AT),), True)]
                  + [x + (False,) for bt in range(min(batches, 2)) for x in descriptors(bt)]
                  + shave["loads"]
                  + [B.make_entry(protos["start"], post=0, relocs=((40, "symtab", "buffer.DDR.0", 0),
                                                                    (48, "symtab", "buffer.DDR.0", 0))) + (False,)]
                  + [entry("inp", None, b0, ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", 0),), dst=B.CMX + place[name],
                           widths=(nbytes, nbytes)) + (False,)] + shave["const_loads"]
                  + [B.make_entry(protos["doorbell"], wait=0, relocs=((40, *csym, DPU_WORD),)) + (True,)]
                  + shave["doorbells"])

        def push(r, h, wait):
            d, w_, p_, r_ = B.make_entry(protos["fifo"], False, None, 0, B.FIFO_REGISTER + B.FIFO_ROW * 8 * h, wait, None,
                                         ((40, *csym, pushes[(r, h)]),))
            for key, value in (("dma_width.dma_width_src", B.PUSH_BYTES), ("dma_remote_width_fetch.dma_remote_width_fetch", B.PUSH_BYTES),
                               ("dma_list_size.dma_list_size_dst", 7), ("dma_dim_size.dma_dim_size_dst_1", 7)):
                regs.set("task.dma.", d, key, value)
            return d, w_, p_, r_, True

        before = {}
        for bt in range(2, batches):
            before.setdefault(B.REGION * bt - B.REFILL_AHEAD, []).append(("descriptors", bt))
        for r, h in halves:  # before the load signalling the highest barrier under the pushed ones
            under = table * r + 8 * h - 1
            cands = [j for j, (_, _, wait, _) in enumerate(tasks) if wait <= under]
            if not cands or tasks[cands[-1]][2] < under - 8:
                raise ValueError("no load to push barrier round %d half %d before" % (r, h))
            before.setdefault(cands[-1], []).append(("push", (r, h)))

        def load_wait(j):
            return 0 if j == 0 else None if j == 1 else tasks[j - 2][3]

        # a later SHAVE stage (waiting for barrier b) is started once barrier b - 1 is done, by doorbell writes placed
        # before the first load that waits for b - 1 or later (the lists keep barrier order), or at the end of list 0.0
        tail = []
        for stage, writes in sorted(shave["enqueues"].items()):
            w = stage_bar[stage][0] - 1
            entries = [B.make_entry(d, False, None, None, None, w, None, r) for d, _, _, r in writes]
            at = [j for j in range(n) if load_wait(j) is not None and load_wait(j) >= w]
            if at:
                before.setdefault(at[0], []).append(("enqueue", entries))
            else:
                tail += [x + (False,) for x in entries]

        def load(j):
            wait = load_wait(j)
            out = []
            for kind, arg in before.get(j, []):
                if kind == "descriptors":
                    out += [x + (False,) for x in descriptors(arg, wait)]
                elif kind == "push":
                    out.append(push(*arg, wait))
                else:
                    out += [x + (False,) for x in arg]
            out.append(entry("const", wait, tasks[j][2], ((40, *csym, weight_at[j]),), dst=B.CMX + place["w%d" % (j % 2)],
                             widths=(wbytes_of(tasks[j]), wbytes_of(tasks[j]))) + (bool(out),))
            return out

        def wbytes_of(task):
            return N.weight_bytes(task[0]["t"].K, task[0]["t"].c, 1)

        outputs = []
        for j, (L, i, wait, post) in enumerate(tasks):
            c = L["t"].c
            src = B.CMX + place["o%d" % (j % 2)]
            if L["dst"] == "output":
                outputs.append(entry("output", post, post + 1, ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", i * c * e),),
                                     src=src, widths=(S * c * e, c * e), rows=(S, L["N"] * e) if S > 1 else None))
            else:
                buf, off, stride = L["dst"](i * c)
                outputs.append(entry("output", post, post + 1, (), src=src, dst=B.CMX + place[buf] + off,
                                     widths=(S * c * e, c * e), rows=(S, stride) if S > 1 else None))
        if outputs[-1][2] != final:
            raise AssertionError("the last output does not signal the final barrier")
        lists = {"task.dma.0.0": config + [x for j in range(1, n, 2) for x in load(j)] + tail,
                 "task.dma.1.0": [x for j in range(0, n, 2) for x in load(j)], "task.dma.0.1": outputs}
        steps = sorted([(w, p) for _, _, w, p in tasks] + list(set(stage_bar.values())))
        B.check_pushes(lists, n, pushes, steps)
        self.base.set_work_items(elf, regs, lists)
        B.reshape_linear(elf, (sk.S, sk.K, sk.N), (S, io_in[1], io_out[1]), 16)
        return B.finish(elf, regs, lists, n, nbar, constant, invariants, variants, self.sp.at, pushes, TABLE_AT,
                        shave["others"], [(w, p) for _, _, w, p in tasks])


def plan(items):
    """Barriers of a program's items [("shave", stage) or ("linear", tasks)]: (the first item's barrier, {stage: (wait,
    signal)}, the DPU tasks' (wait, signal) in order, the number of barriers, the stages that start on their own (those
    after DPU tasks: see ShaveProgram.attach; a stage right after another follows it in its unit's chain))."""
    b0 = 0 if items[0][0] == "shave" else 1
    b, stage_bar, tasks = b0, {}, []
    for kind, x in items:
        if kind == "shave":
            stage_bar[x] = (b, b + 1)
            b += 1
        else:
            for _ in range(x):
                tasks.append((b, b + 1))
                b += 1
            b += 1  # the layer's last output transfer signals this one
    late = {x for k, (kind, x) in enumerate(items) if kind == "shave" and k and items[k - 1][0] != "shave"}
    return b0, stage_bar, tasks, b + 1, late
