"""Print the DPU task descriptors of a compiled NPU 5 blob with register and field names, or the fields that differ between
two blobs.

The names, offsets and bit positions are read at run time from Intel's open-source NPU compiler
(github.com/openvinotoolkit/npu_compiler), file
src/vpux_compiler/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td. Nothing from that repository is copied here.

Usage:
  NPU_COMPILER_SRC=/path/to/npu_compiler python decode_dpu.py BLOB            # every non-zero field of every entry
  NPU_COMPILER_SRC=/path/to/npu_compiler python decode_dpu.py BLOB_A BLOB_B   # only the fields that differ

Standard library only.
"""
import argparse
import os
import re
import struct

TD = "src/vpux_compiler/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td"
SECTIONS = (("task.dpu.invariant", "DpuInvariantRegister"), ("task.dpu.variant", "DpuVariantRegister"))


def load_layouts(compiler_src):
    """Return {mapped name: (entry size in bytes, [(register, offset, size, [(field, width, bit position)])])}."""
    text = re.sub(r"//[^\n]*", "", open(os.path.join(compiler_src, TD)).read())
    fields = {}
    for m in re.finditer(r'def\s+bf_\w+\s*:\s*\w+RegFieldWrapper<\s*"([^"]+)"\s*,\s*(\d+)\s*,\s*(\d+)', text):
        fields.setdefault(m.group(1), []).append((m.start(), int(m.group(2)), int(m.group(3))))
    regs = {}
    for m in re.finditer(r'def\s+reg_\w+\s*:\s*\w+RegisterWrapper<\s*"([^"]+)"\s*,\s*(\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*,'
                         r'\s*\[([^\]]*)\]', text):
        members = []
        for f in re.findall(r'"([^"]+)"', m.group(4)):
            # field names repeat across register files: take the closest definition above the register
            above = [d for d in fields[f] if d[0] < m.start()]
            _, width, pos = above[-1] if above else fields[f][0]
            members.append((f, width, pos))
        regs.setdefault(m.group(1), (int(m.group(2)), int(m.group(3), 0), members))
    layouts = {}
    for _, name in SECTIONS:
        m = re.search(r'def\s+reg_mapped_%s\s*:\s*\w+RegMappedWrapper<\s*"[^"]+"\s*,\s*\[([^\]]*)\]' % name, text)
        entries = [(r, regs[r][1], regs[r][0], regs[r][2]) for r in re.findall(r'"([^"]+)"', m.group(1))]
        layouts[name] = (max(off + size for _, off, size, _ in entries), entries)
    return layouts


def elf_sections(data):
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + 64 * i) for i in range(shnum)]
    strings = secs[shstr][4]
    out = {}
    for s in secs:
        end = data.index(b"\0", strings + s[0])
        out[data[strings + s[0]:end].decode(errors="replace")] = (s[4], s[5])  # (file offset, size)
    return out


def decode(blob, layouts):
    """Return {(section name, entry index): {"register.field": value}}."""
    data = open(blob, "rb").read()
    out = {}
    for name, (off, size) in sorted(elf_sections(data).items()):
        for prefix, mapped in SECTIONS:
            if not name.startswith(prefix):
                continue
            entry_size, entries = layouts[mapped]
            if size % entry_size:
                raise ValueError("%s: %d bytes is not a multiple of the %d-byte %s" % (name, size, entry_size, mapped))
            for i in range(size // entry_size):
                values = {}
                for reg, reg_off, reg_size, members in entries:
                    start = off + i * entry_size + reg_off
                    word = int.from_bytes(data[start:start + reg_size], "little")
                    for field, width, pos in members:
                        values["%s.%s" % (reg, field)] = (word >> pos) & ((1 << width) - 1)
                out[(name, i)] = values
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("blob")
    ap.add_argument("other", nargs="?")
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    args = ap.parse_args()
    if not args.compiler_src:
        ap.error("set NPU_COMPILER_SRC or pass --compiler-src")
    layouts = load_layouts(args.compiler_src)
    a = decode(args.blob, layouts)
    if args.other is None:
        for (section, i), values in a.items():
            print("== %s entry %d" % (section, i))
            for key, v in values.items():
                if v:
                    print("  %-48s %d (0x%x)" % (key, v, v))
        return
    b = decode(args.other, layouts)
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            print("== %s entry %d only in %s" % (key[0], key[1], args.blob if key in a else args.other))
            continue
        diff = [(f, a[key][f], b[key][f]) for f in a[key] if a[key][f] != b[key][f]]
        if diff:
            print("== %s entry %d" % key)
            for f, x, y in diff:
                print("  %-48s 0x%-10x 0x%x" % (f, x, y))


if __name__ == "__main__":
    main()
