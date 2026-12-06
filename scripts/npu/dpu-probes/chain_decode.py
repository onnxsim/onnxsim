"""Print the task-ordering descriptors of a compiled NPU 5 blob: barrier masks of DPU and DMA tasks, the managed barrier
map, work items and task counts. Register names are read from npu_compiler's types.td (see decode_dpu.py).

Usage: NPU_COMPILER_SRC=... python chain_decode.py BLOB [--all]
"""
import os
import re
import sys

import decode_dpu as D

SECTIONS = (("task.dpu.invariant", "DpuInvariantRegister"), ("task.dpu.variant", "DpuVariantRegister"),
            ("task.dma.", "DMARegister"), ("program.managedBarrier", "VpuTaskBarrierMap"), ("program.workItem", "WorkItem"),
            ("program.mapped_inference", "VpuManagedMappedInference"), ("task.shave.range", "VpuActKernelRange"),
            ("task.shave.invocation", "VpuActKernelInvocation"))
ORDER = ("barrier", "tb_", "start_after", "clean_after", "wi_", "next_workitem", "desc_ptr", "variant_count", "invariant_index",
         "Count", "dma_link", "dma_width", "dma_src_addr", "dma_dst_addr")


def load_layouts(compiler_src):
    """Like decode_dpu.load_layouts, but a mapped register is looked up by the name in its quotes."""
    text = re.sub(r"//[^\n]*", "", open(os.path.join(compiler_src, D.TD)).read())
    fields, regs = {}, {}
    for m in re.finditer(r'def\s+bf_\w+\s*:\s*\w+RegFieldWrapper<\s*"([^"]+)"\s*,\s*(\d+)\s*,\s*(\d+)', text):
        fields.setdefault(m.group(1), []).append((m.start(), int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r'def\s+re[gf]_\w+\s*:\s*\w+RegisterWrapper<\s*"([^"]+)"\s*,\s*(\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*,'
                         r'\s*\[([^\]]*)\]', text):
        members = []
        for f in re.findall(r'"([^"]+)"', m.group(4)):
            above = [d for d in fields[f] if d[0] < m.start()]
            _, width, pos = above[-1] if above else fields[f][0]
            members.append((f, width, pos))
        regs.setdefault(m.group(1), (int(m.group(2)), int(m.group(3), 0), members))
    layouts = {}
    for _, name in SECTIONS:
        m = re.search(r'RegMappedWrapper<\s*"%s"\s*,\s*\[([^\]]*)\]' % name, text)
        entries = [(r, regs[r][1], regs[r][0], regs[r][2]) for r in re.findall(r'"([^"]+)"', m.group(1))]
        layouts[name] = (max(off + size for _, off, size, _ in entries), entries)
    return layouts


def decode(blob, layouts):
    old, D.SECTIONS = D.SECTIONS, SECTIONS
    try:
        return D.decode(blob, layouts)
    finally:
        D.SECTIONS = old


if __name__ == "__main__":
    layouts = load_layouts(os.environ["NPU_COMPILER_SRC"])
    dec = decode(sys.argv[1], layouts)
    for (sec, i), v in dec.items():
        print("== %s [%d]" % (sec, i))
        for k, x in v.items():
            if x and ("--all" in sys.argv or any(s in k for s in ORDER)):
                print("    %-60s 0x%x" % (k, x))
