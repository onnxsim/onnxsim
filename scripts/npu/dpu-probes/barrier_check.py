"""Check on the host that a compiled NPU 5 blob's barrier reuse is safe, for a program whose DPU tasks run in a chain.

Task and DMA masks name the 16 physical barriers; each is used again and again, and use v of the program ("instance v",
physical v % 16) takes its counts from slot v // 16 of the table. A transfer or task that looks at or signals instance v
while instance v - 16 is still in use would act on the wrong one: pass a wait early, or spoil a count. So everything that
touches instance v - 16 (its signals and its waiters) must have happened before.

Model of what happens before what: DPU task i + 1 starts after task i ends; the first task starts after the DPU FIFO write;
the transfers of one DMA list start in list order (nothing more is assumed about when they end); a waiter starts after every
signal of its instance. A wait is looked at from the end of the previous DPU task, or the start of the previous transfer of
its list, or the very beginning for the head of a list. A signal is given when its task or transfer ends.

This model is ours. It is checked by compiler blobs passing it; passing it does not prove a blob safe on the device.

Which instance a mask bit means is not written in a blob. It is reconstructed (DPU task i waits for instance 1 + i and
signals 2 + i; in each list the waited instances only increase; a signal is the first instance of its barrier above the
transfer's wait, or above the list's last wait if it has none) and must then reproduce the signal and waiter counts of
program.managedBarrier. Signals need not increase along a list: a load for a later task may start earlier.

Usage: NPU_COMPILER_SRC=... python barrier_check.py BLOB...
"""
import os
import sys

import chain_decode as C

PHYSICAL = 16
BEGIN = ("begin",)


def next_instance(mask, at_least):
    """The first instance not below `at_least` of the one physical barrier named by `mask`."""
    if mask & (mask - 1) or mask >> PHYSICAL:
        raise ValueError("a mask naming other than one physical barrier: 0x%x" % mask)
    p = mask.bit_length() - 1
    return at_least + (p - at_least) % PHYSICAL


def program(path, layouts):
    """({node: (instance waited for or None, instance signalled or None, node it looks from)}, counts per instance)."""
    dec = C.decode(path, layouts)
    items = sorted(dec.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    counts = [(v["tb_producer_count.tb_producer_count"], v["tb_consumer_count.tb_consumer_count"])
              for (s, _), v in items if s.startswith("program.managed")]
    nodes, lists = {}, {}
    for (section, i), v in items:
        if section.startswith("task.dma."):
            lists.setdefault(section, []).append(v)
    doorbell = None
    for section, descriptors in lists.items():
        wait_floor, waited, previous = 0, False, BEGIN
        for i, v in enumerate(descriptors):
            cons = v.get("dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower", 0)
            prod = v.get("dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower", 0)
            wait = next_instance(cons, wait_floor) if cons else None
            if wait is not None:
                wait_floor, waited = wait, True
            post = next_instance(prod, wait_floor + 1 if waited else 0) if prod else None
            node = (section, i)
            nodes[node] = (wait, post, previous)
            previous = ("start", node)
            if v.get("dma_dst_addr.dma_dst", 0) == 0x2F000000:
                doorbell = node
    tasks = sum(1 for s, _ in dec if s.startswith("task.dpu.invariant"))
    for i in range(tasks):
        v = next(v for (s, j), v in dec.items() if s.startswith("task.dpu.invariant") and j == i)
        for key, instance in (("barriers_wait_mask_lo_", 1 + i), ("barriers_post_mask_lo_", 2 + i)):
            if v["%s.%s" % (key, key)] != 1 << instance % PHYSICAL:
                raise ValueError("DPU tasks are not a chain at task %d" % i)
        nodes[("dpu", i)] = (1 + i, 2 + i, ("end", ("dpu", i - 1)) if i else ("end", doorbell))
    return nodes, counts


def check(path, layouts):
    """A list of what is wrong; empty if the blob passes."""
    nodes, counts = program(path, layouts)
    waiters, signals = {}, {}
    for node, (wait, post, _) in nodes.items():
        if wait is not None:
            waiters.setdefault(wait, []).append(node)
        if post is not None:
            signals.setdefault(post, []).append(node)
    wrong = []
    for v, (producers, consumers) in enumerate(counts):
        have = (len(signals.get(v, [])), len(waiters.get(v, [])))
        if have != (producers, consumers):
            wrong.append("instance %d: %d signals and %d waiters found, the table has %d and %d" % (v, *have, producers, consumers))
    extra = [v for v in set(waiters) | set(signals) if v >= len(counts)]
    if extra or wrong:
        return wrong + ["instances past the table: %s" % extra] * bool(extra)
    after = {}

    def edge(a, b):
        after.setdefault(b, set()).add(a)

    for node, (wait, _, looks_from) in nodes.items():
        edge(("start", node), ("end", node))
        edge(BEGIN, ("start", node))
        if looks_from != BEGIN:
            edge(looks_from, ("start", node))
        for signal in signals.get(wait, []) if wait is not None else []:
            edge(("end", signal), ("start", node))
    before = {}

    def history(x, open_):
        """Everything that has happened by the time `x` happens, itself included."""
        if x not in before:
            if x in open_:
                raise ValueError("deadlock through %s" % (x,))
            open_.add(x)
            found = {x}
            for a in after.get(x, ()):
                found |= history(a, open_)
            open_.discard(x)
            before[x] = found
        return before[x]

    try:
        for node in nodes:
            history(("end", node), set())
    except ValueError as e:
        return [str(e)]
    for v in range(PHYSICAL, len(counts)):
        old = v - PHYSICAL
        events = [("end", n) for n in signals.get(old, [])] + [("start", n) for n in waiters.get(old, [])]
        for node in waiters.get(v, []):
            missing = [e for e in events if e not in history(nodes[node][2], set())]
            if missing:
                wrong.append("%s waits for instance %d and may see instance %d: not yet done %s" % (node, v, old, missing[:2]))
        for node in signals.get(v, []):
            missing = [e for e in events if e not in history(("end", node), set())]
            if missing:
                wrong.append("%s signals instance %d while %d may be in use: %s" % (node, v, old, missing[:2]))
    return wrong


if __name__ == "__main__":
    layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
    failed = 0
    for path in sys.argv[1:]:
        wrong = check(path, layouts)
        failed += bool(wrong)
        n = len(program(path, layouts)[1])
        print("%s: %d barrier instances, %s" % (os.path.basename(path), n, "passes" if not wrong else wrong[:4]))
    sys.exit(failed)
