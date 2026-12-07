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
import chain_decode as C
import decode_dpu as D
import linear_block as LB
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
        [N], bias None), `src` its input buffer's name or (name, byte offset) ([S, K] packed), `dst` "output" (the graph's output) or a
        function of an output column giving (buffer name, byte offset of that column's first row, bytes between rows)."""
        self.items.append(("linear", dict(t=LB.Template(template, self.layouts), q=q, src=src, dst=dst)))

    def add(self, task, a, b, y):
        """One DPU task adding on-chip buffers `a` and `b` into `y`: `task` an AddTask (the compiler's fp16 Add of the
        program's shape)."""
        self.task(task, a, b, y)

    def task(self, task, *at):
        """One DPU task without weight loads: `task` has inv, var and values(*addresses); `at` its buffers, each a name
        or (name, byte offset)."""
        self.items.append(("eltwise", dict(task=task, at=at)))

    def weights(self, nbytes):
        """Place the two weight buffers (w0, w1, `nbytes` each) now, so that tables can point into them before build()."""
        self.wsize = nbytes
        self.buffer("w0", nbytes)
        self.buffer("w1", nbytes)

    def turn(self):
        """The weight buffer ("w0" or "w1") the next task with weights loads into."""
        m = sum(x["q"]["weights"].shape[0] // x["t"].c if kind == "linear" else 1 for kind, x in self.items if kind in ("linear", "stream"))
        return "w%d" % (m % 2)

    def stream(self, task, at, src, nbytes, dst=0, rows=None):
        """One DPU task whose weights are `nbytes` of the graph's input from byte `src` (an attention cache's rows, left in
        DDR), loaded as a layer's chunks are: double-buffered, into the weight buffer its turn gives (returned, "w0" or
        "w1"), at byte `dst` of it; `rows` None, or (n, stride): n rows, `stride` bytes apart there. `at` the task's
        buffers as for task(), "w" naming that weight buffer."""
        buf = self.turn()
        self.items.append(("stream", dict(task=task, at=at, src=src, nbytes=nbytes, dst=dst, rows=rows, buf=buf)))
        return buf

    def store(self, name, at=0, nbytes=None):
        """Write buffer `name` (or `nbytes` of it) to the graph's output at byte `at`; the program ends with stores (or a
        layer writing the graph's output)."""
        self.items.append(("store", dict(name=name, at=at, nbytes=nbytes)))

    def copy(self, moves):
        """On-chip transfers, all at once: moves [(src, dst, nbytes, rows)], src and dst a name or (name, byte offset);
        rows None (one block) or (n, stride): n rows of nbytes / n bytes, packed at the source, `stride` bytes apart at
        the destination; or ((n1, stride1), (n2, stride2)): n1 x n2 pieces of nbytes / (n1 n2) bytes, packed at the
        source, the first dim innermost at the destination (2-byte pieces transpose, as the compiler's DMAs do); or ("src",
        n, stride): n rows of nbytes / n bytes, `stride` bytes apart at the source, packed at the destination (a gather)."""
        self.items.append(("copy", moves))

    def alias(self, name, other, offset=0):
        """Buffer `name` lies where `other` does, or `offset` bytes into it (its use begins once what was there is
        over)."""
        self.sp.places[name] = self.sp.places[other] + offset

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
        streams = [x for kind, x in self.items if kind == "stream"]
        wbytes = max([L["t"].wbytes for L in layers]
                     + [x["dst"] + (x["nbytes"] if not x["rows"] else (x["rows"][0] - 1) * x["rows"][1] + x["nbytes"] // x["rows"][0])
                        for x in streams] + [0])
        if "w0" in self.sp.places:
            if wbytes > self.wsize:
                raise ValueError("the weight buffers hold %d bytes, %d are needed" % (self.wsize, wbytes))
        elif wbytes:
            self.buffer("w0", wbytes)
            self.buffer("w1", wbytes)
        if layers:
            obytes = max(S * L["t"].c * e for L in layers)
            self.buffer("o0", obytes)
            self.buffer("o1", obytes)
        place = dict(self.sp.places)
        addr = lambda x: place[x[0]] + x[1] if isinstance(x, tuple) else place[x]  # noqa: E731
        last = self.items[-1]
        if not (last[0] == "store" or (last[0] == "linear" and last[1]["dst"] == "output")):
            raise ValueError("the program must end with a store or a layer writing the graph's output")
        counts = {"shave": lambda x: x, "linear": lambda x: x["n"], "eltwise": lambda x: 1, "stream": lambda x: 1, "store": lambda x: 0,
                  "copy": lambda x: 0}
        b0, stage_bar, steps, nbar, late, move_bar = plan([(kind, counts[kind](x)) for kind, x in self.items])
        # every DPU task: (item, chunk, wait, signal); weighted ones (the layers') load weights and write outputs, counted
        # by their own index m for the double buffers
        owner = [(kind, x, i) for kind, x in self.items if kind in ("linear", "eltwise", "stream") for i in range(counts[kind](x))]
        tasks = [(kind, x, i, w, p_) for (kind, x, i), (w, p_) in zip(owner, steps)]
        weighted = [j for j, t_ in enumerate(tasks) if t_[0] in ("linear", "stream")]
        m_of = {j: m for m, j in enumerate(weighted)}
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
        invariants, variants, weight_at = bytearray(), bytearray(), {}
        for j, (kind, x, i, wait, post) in enumerate(tasks):
            if kind == "linear":
                t, m = x["t"], m_of[j]
                src = x["src"] if isinstance(x["src"], tuple) else (x["src"], 0)
                p = {"in": place[src[0]] + src[1], "out": place["o%d" % (m % 2)], "w": place["w%d" % (m % 2)]}
                inv, var = bytearray(t.inv), bytearray(t.var)
                values = LB.values(S, t.K, t.c, p, None)
            else:
                task = x["task"]
                inv, var = bytearray(task.inv), bytearray(task.var)
                if kind == "stream" and x["buf"] != "w%d" % (m_of[j] % 2):
                    raise AssertionError("a streamed task's weight buffer is not its turn's")
                values = task.values(*[place[x["buf"]] if a == "w" else addr(a) for a in x["at"]])
            for (section, _), fields in values.items():
                for key, value in fields.items():
                    regs.set(section, inv if section == B.INV else var, key, value)
            B.position(regs, inv, var, j, n, (wait, post))
            invariants += inv
            variants += var
            if kind == "linear":
                constant += bytes(-len(constant) % 64)
                weight_at[j] = len(constant)
                constant += t.weight_block(x["q"], i * t.c, (i + 1) * t.c, p["w"])

        def entry(kind, wait=None, post_=None, relocs=(), src=0, dst=0, widths=None, rows=None):
            d, w_, p_, r_ = B.make_entry(protos[kind], kind == "fifo", None, src, dst, wait, post_, relocs)
            if widths:
                for key, value in (("dma_width.dma_width_src", widths[0]), ("dma_width.dma_width_dst", widths[1]),
                                   ("dma_remote_width_fetch.dma_remote_width_fetch", widths[0])):
                    regs.set("task.dma.", d, key, value)
            if rows and rows[0] == "src":  # rows of `widths[0]` bytes, `rows[2]` apart, at the source (as blob_sched)
                for key, value in (("dma_cfg_fields.dma_cfg_fields_num_dim", 1), ("dma_dim_size.dma_dim_size_src_1", rows[1] - 1),
                                   ("dma_list_size.dma_list_size_src", rows[1] - 1), ("dma_stride_src_1.dma_stride_src_1", rows[2])):
                    regs.set("task.dma.", d, key, value)
            elif rows and isinstance(rows[0], tuple):  # pieces of `widths[1]` bytes in two dims at the destination
                (n1, s1), (n2, s2) = rows
                for key, value in (("dma_cfg_fields.dma_cfg_fields_num_dim", 2), ("dma_dim_size.dma_dim_size_dst_1", n1 - 1),
                                   ("dma_list_size.dma_list_size_dst", n1 - 1), ("dma_stride_dst_1.dma_stride_dst_1", s1),
                                   ("dma_dim_size_2.dma_dim_size_dst_2", n2 - 1), ("dma_list_addr.dma_list_addr_dst", n2 - 1),
                                   ("dma_stride_dst_2.dma_stride_dst_2", s2),
                                   ("dma_remote_width_store.dma_remote_width_store", widths[1])):
                    regs.set("task.dma.", d, key, value)
            elif rows:  # rows of `widths[1]` bytes, `rows[1]` apart, at the destination
                for key, value in (("dma_cfg_fields.dma_cfg_fields_num_dim", 1), ("dma_dim_size.dma_dim_size_dst_1", rows[0] - 1),
                                   ("dma_list_size.dma_list_size_dst", rows[0] - 1), ("dma_stride_dst_1.dma_stride_dst_1", rows[1])):
                    regs.set("task.dma.", d, key, value)
            return d, w_, p_, r_

        csym = ("symtab", "buffer.Constant.0.constant")

        def descriptors(batch, wait=None):
            first, last_ = B.REGION * batch, min(n, B.REGION * (batch + 1))
            return [B.make_entry(protos["inv"], False, B.INV_BYTES * (last_ - first), 0, B.CMX + slots[first][0], wait,
                                 relocs=((40, "symtab", B.INV + ".0.0", B.INV_BYTES * first),)),
                    B.make_entry(protos["var"], False, B.VAR_BYTES * (last_ - first), 0, B.CMX + slots[first][1], wait,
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

        def load_wait(j):
            """A layer task's weight buffer is free once the weighted task two before it is done; and a load waits for
            a barrier at most WINDOW below the one it signals (its task's), so that it never signals a use of a
            physical barrier whose use 16 before is not over (tasks without weights may lie between)."""
            m = m_of[j]
            free = 0 if m == 0 else None if m == 1 else tasks[weighted[m - 2]][4]
            floor = tasks[j][3] - B.WINDOW
            wait = free if floor <= (free or 0) else floor
            c = push_at.get(B.pushed_round(tasks[j][3]))
            if c is not None and not (m % 2 == m_of[c] % 2 and m > m_of[c]) and (wait or 0) < tasks[c][3]:
                # a load signalling a pushed barrier from the other list than the push's waits for the load after the
                # push (with tasks without weights between, the task two before can be done before it)
                wait = tasks[c][3]
            return wait

        # barrier pushes go before the load signalling the highest barrier under the pushed ones
        push_at = {}
        for r, h in halves:
            under = table * r + 8 * h - 1
            cands = [j for j in weighted if tasks[j][3] <= under]
            if not cands or tasks[cands[-1]][3] < under - 8:
                raise ValueError("no load to push barrier round %d half %d before" % (r, h))
            push_at[(r, h)] = cands[-1]
        # transfers placed before weight loads: descriptor reloads, barrier pushes, later SHAVE stages' doorbells
        before = {}
        # batch bt's descriptors go into the region of batch bt - 2 once the task two before REFILL_AHEAD tasks before the
        # batch is done (as linear() has it): before the first load waiting for that or later. Earlier (a load waiting
        # less, with tasks without weights between) the launch failed (attention: reloaded after task 41 of 68)
        for bt in range(2, batches):
            done = tasks[B.REGION * bt - B.REFILL_AHEAD - 2][4]
            at = [j for j in weighted if (load_wait(j) or 0) >= done]
            if not at or at[0] >= B.REGION * bt:
                raise ValueError("no weight load to reload descriptor batch %d before" % bt)
            before.setdefault(at[0], []).append(("descriptors", bt))
        for r, h in halves:
            before.setdefault(push_at[(r, h)], []).append(("push", (r, h)))
        # a later SHAVE stage (waiting for barrier b) is started once barrier b - 1 is done, by doorbell writes placed
        # before the first load that waits for b - 1 or later (the lists keep barrier order), or at the end of list 0.0
        tail = []
        for stage, writes in sorted(shave["enqueues"].items()):
            w = stage_bar[stage][0] - 1
            entries = [B.make_entry(d, False, None, None, None, w, None, r) for d, _, _, r in writes]
            at = [j for j in weighted if load_wait(j) is not None and load_wait(j) >= w]
            if at:
                before.setdefault(at[0], []).append(("enqueue", entries))
            else:
                tail += [x + (False,) for x in entries]

        def load(j):
            wait = load_wait(j)
            out = []
            # a barrier push goes right before the load: check_pushes() takes the next entry's signal as the push's
            # landing (with int4's fewer, larger chunks a later stage's doorbells can share a load with a push)
            for kind, arg in sorted(before.get(j, []), key=lambda x: x[0] == "push"):
                if kind == "descriptors":
                    out += [x + (False,) for x in descriptors(arg, wait)]
                elif kind == "push":
                    out.append(push(*arg, wait))
                else:
                    out += [x + (False,) for x in arg]
            if tasks[j][0] == "stream":
                x = tasks[j][1]
                rows = x["rows"]
                out.append(entry("inp", wait, tasks[j][3], ((40, "symtab.io.NetworkInput", "io.NetworkInput.0", x["src"]),),
                                 dst=B.CMX + place[x["buf"]] + x["dst"],
                                 widths=(x["nbytes"], x["nbytes"] // rows[0] if rows else x["nbytes"]), rows=rows) + (bool(out),))
                return out
            size = tasks[j][1]["t"].wbytes
            out.append(entry("const", wait, tasks[j][3], ((40, *csym, weight_at[j]),),
                             dst=B.CMX + place["w%d" % (m_of[j] % 2)], widths=(size, size)) + (bool(out),))
            return out

        outputs = []
        for j in weighted:
            if tasks[j][0] != "linear":
                continue
            _, L, i, wait, post = tasks[j]
            c = L["t"].c
            src = B.CMX + place["o%d" % (m_of[j] % 2)]
            if L["dst"] == "output":
                outputs.append(entry("output", post, post + 1, ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", i * c * e),),
                                     src=src, widths=(S * c * e, c * e), rows=(S, L["N"] * e) if S > 1 else None))
            else:
                buf, off, stride = L["dst"](i * c)
                outputs.append(entry("output", post, post + 1, (), src=src, dst=B.CMX + place[buf] + off,
                                     widths=(S * c * e, c * e), rows=(S, stride) if S > 1 else None))
        for (kind, x), (wait, post) in zip([(k, x) for k, x in self.items if k in ("store", "copy")], move_bar):
            if kind == "store":
                nbytes = x["nbytes"] or io_out[0] * io_out[1] * e
                outputs.append(entry("output", wait, post, ((48, "symtab.io.NetworkOutput", "io.NetworkOutput.0", x["at"]),),
                                     src=B.CMX + place[x["name"]], widths=(nbytes, nbytes)))
            else:
                for src, dst, nbytes, rows in x:
                    if rows and rows[0] == "src":
                        outputs.append(entry("output", wait, post, (), src=B.CMX + addr(src), dst=B.CMX + addr(dst),
                                             widths=(nbytes // rows[1], nbytes), rows=rows))
                        continue
                    width = nbytes // (rows[0][0] * rows[1][0] if isinstance(rows[0], tuple) else rows[0]) if rows else nbytes
                    outputs.append(entry("output", wait, post, (), src=B.CMX + addr(src), dst=B.CMX + addr(dst),
                                         widths=(nbytes, width), rows=rows))
        outputs.sort(key=lambda x: x[1])  # the list runs in order: by the barrier each waits for
        if outputs[-1][2] != final:
            raise AssertionError("the last output does not signal the final barrier")
        lists = {"task.dma.0.0": config + [x for m, j in enumerate(weighted) if m % 2 for x in load(j)] + tail,
                 "task.dma.1.0": [x for m, j in enumerate(weighted) if not m % 2 for x in load(j)], "task.dma.0.1": outputs}

        def relay(b):  # an empty transfer
            return B.make_entry(protos["start"], wait=b, post=b + 1,
                                relocs=((40, "symtab", "buffer.DDR.0", 0), (48, "symtab", "buffer.DDR.0", 0))) + (False,)
        lists = {name: relayed(entries, relay) for name, entries in lists.items()}
        all_steps = sorted([(w, p_) for *_, w, p_ in tasks] + list(set(stage_bar.values())))
        B.check_pushes(lists, n, pushes, all_steps)
        self.base.set_work_items(elf, regs, lists)
        B.reshape_linear(elf, (sk.S, sk.K, sk.N), (S, io_in[1], io_out[1]), 16)
        return B.finish(elf, regs, lists, n, nbar, constant, invariants, variants, self.sp.at, pushes, TABLE_AT,
                        shave["others"], [(w, p_) for *_, w, p_ in tasks])


class AddTask:
    """The compiler's blob of an fp16 Add of two [S, H] tensors: one elementwise DPU task (no weights; the second input
    is read through the weight port), retargeted to other on-chip addresses. Its first input is act_offset1..3 and
    tensor_start (>> 4), the second weight_start (>> 4), the output odu_ac_base (>> 4); the rest depends on the shape."""

    def __init__(self, path, layouts):
        data = open(path, "rb").read()
        dec = C.decode(path, layouts)
        sections = D.elf_sections(data)
        keys = [k for k in dec if k[0] == B.INV + ".0.0"]
        if len(keys) != 1 or not dec[keys[0]]["elops_wload.elop_wload"]:
            raise ValueError("the template is not one elementwise task")
        f, v = dec[keys[0]], dec[(B.VAR + ".0.0", 0)]
        self.old = (f["act_offset1.act_offset1"], v["weight_start.weight_start"] << 4, f["odu_ac_base.ac_base"] << 4)
        for (section, _), fields in self.values(*self.old).items():
            have = f if section == B.INV else v
            for key, value in fields.items():
                if have[key] != value:
                    raise ValueError("the template's %s is 0x%x, not 0x%x" % (key, have[key], value))
        start, _ = sections[B.INV + ".0.0"]
        self.inv = data[start:start + B.INV_BYTES]
        start, _ = sections[B.VAR + ".0.0"]
        self.var = data[start:start + B.VAR_BYTES]

    @staticmethod
    def values(a, b, y):
        inv = {"act_offset1.act_offset1": a, "act_offset2.act_offset2": a, "act_offset3.act_offset3": a,
               "tensor_start.tensor_start": a >> 4, "odu_ac_base.ac_base": y >> 4}
        return {(B.INV, 0): inv, (B.VAR, 0): {"weight_start.weight_start": b >> 4}}


class TableTask:
    """A product of two activations, as the compiler builds MatMul(a [n, R, K], Transpose(b [n, N, K])) in fp16: one 1x1
    conv task per n whose weights are b's rows where they lie on chip, reached through a weight table of N records of 16
    bytes (the row's address, 0xffffff, a scale and a bias as fp32). Its input a ([R, K] packed) is act_offset0..3, the
    table weight_start, the output ([R, N] packed) odu_ac_base (>> 4). The compiler's task takes its scale and bias from
    its own registers (ppe_fp_scale_override; scale 1.0, bias 0, the records 1.0 and 0.0); ours clears the override, so
    each output channel takes the scale and bias of its record (as the fp16 linear layers' weight records do).
    Attention's two products are this: q x k^T with k's rows, the scale 1 / sqrt(hd) and a mask as the bias, and p x v
    with the rows of v transposed (v^T [hd, C])."""

    def __init__(self, path, layouts):
        data = open(path, "rb").read()
        dec = C.decode(path, layouts)
        sections = D.elf_sections(data)
        f, v = dec[(B.INV + ".0.0", 0)], dec[(B.VAR + ".0.0", 0)]
        if not (f["kernel_pad_cfg.wt_dense"] and f["kernel_pad_cfg.kernel_x"] == 1 and f["odu_cfg.dtype"] == 4
                and f["ppe_scale_ctrl.ppe_fp_scale_override"] and not f["elops_wload.elop_wload"]):
            raise ValueError("the template is not an fp16 1x1 conv with an overriding scale")
        self.K, self.N = f["tensor_size1.tensor_size_z"], f["te_dim0.te_dim_z"] + 1
        self.R = f["tensor_size0.tensor_size_x"] * f["tensor_size0.tensor_size_y"]
        self.old = (f["act_offset0.act_offset0"], v["weight_start.weight_start"], f["odu_ac_base.ac_base"] << 4)
        for (section, _), fields in self.addresses(*self.old).items():
            have = f if section == B.INV else v
            for key, value in fields.items():
                if have[key] != value:
                    raise ValueError("the template's %s is 0x%x, not 0x%x" % (key, have[key], value))
        start, _ = sections[B.INV + ".0.0"]
        self.inv = data[start:start + B.INV_BYTES]
        start, _ = sections[B.VAR + ".0.0"]
        self.var = data[start:start + B.VAR_BYTES]

    @staticmethod
    def addresses(a, table, y):
        inv = {"act_offset%d.act_offset%d" % (i, i): a for i in range(4)}
        inv["odu_ac_base.ac_base"] = y >> 4
        return {(B.INV, 0): inv, (B.VAR, 0): {"weight_start.weight_start": table}}

    def values(self, a, table, y):
        out = self.addresses(a, table, y)
        out[(B.INV, 0)]["ppe_scale_ctrl.ppe_fp_scale_override"] = 0
        return out

    @staticmethod
    def table(rows, scale=1.0, bias=None):
        """The weight table of rows at on-chip addresses `rows` (one record each): every output channel scaled by
        `scale`, then `bias` (fp32 per row) added."""
        out = bytearray()
        for i, at in enumerate(rows):
            out += struct.pack("<IIff", at, 0xFFFFFF, scale, 0.0 if bias is None else float(bias[i]))
        return bytes(out)


def relayed(entries, relay):
    """A DMA list's entries (d, wait, signal, ...) with relays (relay(w): an empty transfer waiting for barrier w and
    signalling w + 1, as blob_sched has them) wherever its waits jump by more than WINDOW. The head of a list looks at the
    physical barrier of the barrier it waits for, and must not while that physical barrier's use 16 before is not over:
    a transfer waiting for barrier 49 right after one waiting for 33 passed at once (33 was done) and copied too early."""
    out, last = [], 0
    for x in entries:
        if x[1] is not None:
            while x[1] - last > B.WINDOW:
                last += B.WINDOW
                out.append(relay(last))
            last = max(last, x[1])
        out.append(x)
    return out


def plan(items):
    """Barriers of a program's items [("shave", stage), ("linear", tasks), ("eltwise", 1), ("copy", 0), ("store", 0) last]: (the
    first item's barrier, {stage: (wait, signal)}, the DPU tasks' (wait, signal) in order, the number of barriers, the
    stages that start on their own (those after DPU tasks: see ShaveProgram.attach; a stage right after another follows
    it in its unit's chain), the (wait, signal) of each store and copy in order). A layer's last output transfer signals
    one barrier more than its tasks; an elementwise task writes its output itself."""
    b0 = 0 if items[0][0] == "shave" else 1
    b, stage_bar, tasks, moves = b0, {}, [], []
    for kind, x in items:
        if kind == "shave":
            stage_bar[x] = (b, b + 1)
            b += 1
        elif kind in ("store", "copy"):
            moves.append((b, b + 1))
            b += 1
        else:
            for _ in range(x):
                tasks.append((b, b + 1))
                b += 1
            if kind == "linear":
                b += 1  # the layer's last output transfer signals this one
    late = {x for k, (kind, x) in enumerate(items) if kind == "shave" and k and items[k - 1][0] != "shave"}
    return b0, stage_bar, tasks, b + 1, late, moves
