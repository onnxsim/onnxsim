"""Compile-only: how the compiler lays out a large conv. Prints the DPU tasks (tensor sizes, pads, on-chip addresses) and
the DMA descriptors of its blob.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python split_probe.py CIN,COUT,K,H,W[,STRIDE] ...
"""
import os
import struct
import sys
import tempfile

import decode_dpu as D
from check_field_names import compile_conv


def show(layouts, work, cin, cout, k, h, w, stride=1):
    blob = compile_conv(work, "p_%d_%d_%d_%d_%d_%d" % (cin, cout, k, h, w, stride), cin, cout, h, w, k, k, (k // 2,) * 4,
                        (stride,) * 2)[0]
    data = open(blob, "rb").read()
    secs = D.elf_sections(data)
    dec = D.decode(blob, layouts)
    inv = {key: v for key, v in dec.items() if key[0].startswith("task.dpu.invariant")}
    var = {key: v for key, v in dec.items() if key[0].startswith("task.dpu.variant")}
    print("== cin %d cout %d k %d %dx%d s%d: %d bytes, %d invariant and %d variant entries" % (
        cin, cout, k, h, w, stride, len(data), len(inv), len(var)))
    print("  ", {n: s for n, (_, s) in secs.items() if n.startswith("task.") or n.startswith("buffer.CMX_NN")})
    for key, v in sorted(inv.items()):
        print("   inv %d in x%d y%d z%d | out x%d y%d z%d | kernel %d | in@0x%x out@0x%x" % (
            key[1], v["tensor_size0.tensor_size_x"], v["tensor_size0.tensor_size_y"], v["tensor_size1.tensor_size_z"],
            v["te_dim1.te_dim_x"] + 1, v["te_dim0.te_dim_y"] + 1, v["te_dim0.te_dim_z"] + 1, v["kernel_pad_cfg.kernel_x"],
            v["act_offset0.act_offset0"], v["odu_ac_base.ac_base"] << 4))
    for key, v in sorted(var.items()):
        print("   var %d of inv %d | workload x%d y%d z%d | pads up %d left %d down %d right %d" % (
            key[1], v["invariant_index_.invariant_index_"], v["workload_size0.workload_size_x"],
            v["workload_size0.workload_size_y"], v["workload_size1.workload_size_z"], v["workload_size1.pad_count_up"],
            v["workload_size1.pad_count_left"], v["workload_size1.pad_count_down"], v["workload_size1.pad_count_right"]))
    for name, (off, size) in secs.items():
        if name.startswith("task.dma"):
            for d in range(size // 224):  # 224-byte descriptors: width, source and destination at bytes 24, 40, 48
                words = struct.unpack_from("<28Q", data, off + 224 * d)
                print("   %s[%d] width 0x%x src 0x%x dst 0x%x" % (name, d, words[3], words[5], words[6]))


def main():
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_probe_")
    for a in sys.argv[1:]:
        show(layouts, work, *map(int, a.split(",")))


if __name__ == "__main__":
    main()
