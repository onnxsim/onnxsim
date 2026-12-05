"""Device check of DPU descriptor fields by name: edit the pad counts and the x stride of a compiled 3x3 conv and compare
the NPU output with a numpy prediction made from the field names alone. The unedited blob runs first and last.

The two cases with a top pad of 2 miss in output row 0 only. The compiler itself does not use pad_count_up = 2 for this
3x3 kernel: compiled with a top pad of 2 it keeps the count at 1 and makes the conv input one row taller instead.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python verify_fields_device.py
Needs compile_tool and infer_tool from an OpenVINO build (OPENVINO_BIN, default ~/openvino_git/bin/intel64/Release),
numpy and onnx. Runs on the NPU, one inference at a time.
"""
import os
import subprocess
import tempfile

import decode_dpu as D
import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

OV = os.environ.get("OPENVINO_BIN") or os.path.expanduser("~/openvino_git/bin/intel64/Release")
CIN, COUT, HW = 16, 32, 16


def patch(blob, layouts, section, entry, edits):
    """Return a copy of the blob bytes with {"register.field": value} written into one descriptor entry."""
    data = bytearray(blob)
    offset, _ = next(v for k, v in D.elf_sections(blob).items() if k.startswith(section))
    entry_size, regs = layouts[dict(D.SECTIONS)[section]]
    for key, value in edits.items():
        reg, field = key.split(".")
        _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
        width, pos = next((w, p) for f, w, p in members if f == field)
        assert 0 <= value < (1 << width), key
        at = offset + entry * entry_size + reg_off
        word = int.from_bytes(data[at:at + reg_size], "little")
        word = (word & ~(((1 << width) - 1) << pos)) | (value << pos)
        data[at:at + reg_size] = word.to_bytes(reg_size, "little")
    return bytes(data)


def conv(x, w, pads, stride_x=1, out_w=HW):
    """pads = (top, left, bottom, right)."""
    top, left, bottom, right = pads
    xp = np.pad(x, ((0, 0), (top, bottom), (left, right + 2 * out_w)))
    out = np.zeros((w.shape[0], HW, out_w))
    for i in range(3):
        for j in range(3):
            out += np.einsum("oc,chw->ohw", w[:, :, i, j], xp[:, i:i + HW, j:j + stride_x * out_w:stride_x])
    return out


def pad_counts(top, left, bottom, right):
    return {"workload_size1.pad_count_up": top, "workload_size1.pad_count_left": left,
            "workload_size1.pad_count_down": bottom, "workload_size1.pad_count_right": right}


def main():
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_fields_")
    rng = np.random.default_rng(11)
    w = (rng.standard_normal((COUT, CIN, 3, 3)) * 0.3).astype(np.float16)
    x = rng.standard_normal((1, CIN, HW, HW)).astype(np.float16)
    x.tofile(os.path.join(work, "in.bin"))
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "W"], ["y"], kernel_shape=[3, 3], pads=[1] * 4)], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, CIN, HW, HW])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, COUT, HW, HW])], [numpy_helper.from_array(w, "W")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    save(model, os.path.join(work, "t.onnx"))
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", os.path.join(work, "t.onnx"), "-d", "NPU", "-o",
                    os.path.join(work, "t.blob"), "-ip", "FP16", "-op", "FP16"], check=True, capture_output=True, cwd=work)
    template = open(os.path.join(work, "t.blob"), "rb").read()
    dec = D.decode(os.path.join(work, "t.blob"), layouts)
    entry = next(i for (s, i), v in dec.items() if s.startswith("task.dpu.invariant") and v["kernel_pad_cfg.kernel_x"] == 3)
    variant = next(i for (s, i), v in dec.items()
                   if s.startswith("task.dpu.variant") and v["invariant_index_.invariant_index_"] == entry)

    def infer(blob):
        out = tempfile.mkdtemp(dir=work)
        open(os.path.join(work, "p.blob"), "wb").write(blob)
        r = subprocess.run([os.path.join(OV, "infer_tool"), "-m", os.path.join(work, "p.blob"), "-d", "NPU", "-i",
                            os.path.join(work, "in.bin"), "-o", out], capture_output=True, text=True, timeout=120, cwd=work)
        if r.returncode != 0 or not os.listdir(out):
            return None
        return np.fromfile(os.path.join(out, os.listdir(out)[0]), np.float16).astype(np.float64).reshape(COUT, HW, HW)

    xd, wd = x[0].astype(np.float64), w.astype(np.float64)
    plain = conv(xd, wd, (1, 1, 1, 1))
    cases = [("unedited", {}, {}, plain, HW)]
    for p in ((1, 0, 1, 2), (1, 2, 1, 0), (2, 1, 0, 1), (0, 1, 2, 1), (2, 2, 0, 0), (0, 0, 2, 2)):
        cases.append(("pad t,l,b,r=%s" % (p,), {}, pad_counts(*p), conv(xd, wd, p), HW))
    # x stride 2: the fields in which a compiled stride-(1,2) conv differs from this template, except the output address
    # (odu_ac_base). The output DMA is left alone and still moves the full-size buffer; the narrower result is a compact
    # planar (channel, row, column) tensor in its first half. (That layout was read off the device output, not predicted.)
    cases.append(("stride_x=2", {"tensor_mode.stride": 1, "kernel_pad_cfg.stride_y_en": 1, "odu_cfg.mode": 0,
                                 "te_dim1.te_dim_x": HW // 2 - 1},
                  {"te_end1.te_end_x": HW // 2 - 1, "workload_size1.pad_count_right": 0},
                  conv(xd, wd, (1, 1, 1, 0), 2, HW // 2), HW // 2))
    cases.append(("unedited again", {}, {}, plain, HW))
    for label, inv_edits, var_edits, expect, cols in cases:
        blob = patch(template, layouts, "task.dpu.invariant", entry, inv_edits)
        blob = patch(blob, layouts, "task.dpu.variant", variant, var_edits)
        got = infer(blob)
        if got is None:
            print("%-24s device error" % label, flush=True)
            continue
        if cols != HW:
            got = got.ravel()[:expect.size].reshape(expect.shape)
        diff = np.abs(got - expect)
        err = diff.max()
        rows = np.flatnonzero(diff.max(axis=(0, 2)) > 0.05)
        change = np.abs(expect - plain[:, :, :cols]).max()  # against the first `cols` columns of the unedited conv
        print("%-24s max err %.4f | prediction differs from the plain conv by %.2f | ref max %.2f%s" % (
            label, err, change, np.abs(expect).max(), " | wrong rows %s" % rows.tolist() if len(rows) else ""), flush=True)


if __name__ == "__main__":
    main()
