"""Compile-only check that the named DPU descriptor fields hold what the conv's shape says they should.

Usage: NPU_COMPILER_SRC=... LD_LIBRARY_PATH=<level-zero loader>:<openvino bin> python check_field_names.py
Needs compile_tool (OPENVINO_BIN, default ~/openvino_git/bin/intel64/Release), numpy and onnx. Does not run on the NPU.

One case, the 1x1 conv with stride 2 and 200 input channels, is expected to mismatch: the compiler rewrites it, halving the
input width and doubling the channels.
"""
import os
import subprocess
import tempfile

import decode_dpu as D
import numpy as np
from onnx import TensorProto, helper, numpy_helper, save

OV = os.environ.get("OPENVINO_BIN") or os.path.expanduser("~/openvino_git/bin/intel64/Release")
CASES = [  # cin, cout, h, w, kernel h, kernel w, pads (top, left, bottom, right), strides (y, x)
    (8, 24, 18, 26, 3, 3, (1, 1, 1, 1), (1, 1)),
    (24, 40, 30, 14, 5, 5, (2, 2, 2, 2), (2, 2)),
    (96, 64, 17, 33, 3, 1, (1, 0, 1, 0), (2, 1)),
    (40, 72, 21, 19, 1, 5, (0, 2, 0, 2), (1, 2)),
    (80, 112, 26, 22, 3, 3, (1, 1, 1, 1), (2, 2)),
    (160, 32, 15, 27, 5, 5, (2, 2, 2, 2), (3, 3)),
    (56, 96, 33, 33, 7, 7, (3, 3, 3, 3), (2, 2)),
    (16, 304, 28, 20, 3, 3, (1, 1, 1, 1), (1, 1)),
    (200, 120, 14, 18, 1, 1, (0, 0, 0, 0), (2, 2)),
    (32, 32, 40, 24, 3, 3, (1, 1, 1, 1), (3, 2)),
]


def round16(n):
    return -(-n // 16) * 16


def compile_conv(work, name, cin, cout, h, w, kh, kw, pads, strides, weights=None, bias=None, relu=False):
    ho = (h + pads[0] + pads[2] - kh) // strides[0] + 1
    wo = (w + pads[1] + pads[3] - kw) // strides[1] + 1
    if weights is None:
        weights = np.random.default_rng(0).standard_normal((cout, cin, kh, kw)).astype(np.float16)
    inits = [numpy_helper.from_array(weights.astype(np.float16), "W")]
    if bias is not None:
        inits.append(numpy_helper.from_array(bias.astype(np.float16), "B"))
    nodes = [helper.make_node("Conv", ["x"] + [t.name for t in inits], ["c" if relu else "y"], kernel_shape=[kh, kw],
                              pads=list(pads), strides=list(strides))]
    if relu:
        nodes.append(helper.make_node("Relu", ["c"], ["y"]))
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, ho, wo])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(work, name + ".onnx")
    save(model, path)
    blob = path[:-5] + ".blob"
    subprocess.run([os.path.join(OV, "compile_tool"), "-m", path, "-d", "NPU", "-o", blob, "-ip", "FP16", "-op", "FP16"],
                   check=True, capture_output=True, cwd=work)
    return blob, ho, wo


def main():
    layouts = D.load_layouts(os.environ["NPU_COMPILER_SRC"])
    work = tempfile.mkdtemp(prefix="dpu_names_")
    passed = failed = 0
    for n, case in enumerate(CASES):
        cin, cout, h, w, kh, kw, pads, (sy, sx) = case
        blob, ho, wo = compile_conv(work, "c%d" % n, *case)
        dec = D.decode(blob, layouts)
        inv = {i: v for (s, i), v in dec.items() if s.startswith("task.dpu.invariant")}
        # entry 0 is the task in front of the conv; large convs are split over several tasks along the output channels
        tasks = [i for i in inv if i > 0 and inv[i]["kernel_pad_cfg.kernel_y"] == kh and inv[i]["kernel_pad_cfg.kernel_x"] == kw]
        var = [v for (s, i), v in sorted(dec.items())
               if s.startswith("task.dpu.variant") and v["invariant_index_.invariant_index_"] in tasks]
        v = inv[tasks[0]]

        def used_pad(size, out, k, stride, before):  # padding that some window actually reaches on the far side
            return max(0, (out - 1) * stride + k - size - before)

        checks = {
            "tensor_size x, y, z": ((v["tensor_size0.tensor_size_x"], v["tensor_size0.tensor_size_y"],
                                     v["tensor_size1.tensor_size_z"]), (w, h, round16(cin))),
            "output x, y": ((v["te_dim1.te_dim_x"] + 1, v["te_dim0.te_dim_y"] + 1), (wo, ho)),
            "output channels": (sum(inv[i]["te_dim0.te_dim_z"] + 1 for i in tasks), round16(cout)),
            "weight_num": (sum(x["weight_num.weight_num"] for x in var), round16(cout)),
            "weight_size": (sorted({x["weight_size.weight_size"] for x in var}), [round16(cin) * kh * kw]),
            "pad counts t, l, b, r": (
                tuple(var[0]["workload_size1.pad_count_" + s] for s in ("up", "left", "down", "right")),
                (pads[0], pads[1], used_pad(h, ho, kh, sy, pads[0]), used_pad(w, wo, kw, sx, pads[1]))),
            "stride, stride_y_en, stride_y": (
                (v["tensor_mode.stride"], v["kernel_pad_cfg.stride_y_en"], v["kernel_pad_cfg.stride_y"]),
                (sx - 1, int(sx != sy), sy - 1 if sx != sy else 0)),
        }
        bad = {k: p for k, p in checks.items() if p[0] != p[1]}
        passed += len(checks) - len(bad)
        failed += len(bad)
        print("%s: %s" % (case, "all match" if not bad else "mismatch (got, expected) %s" % bad), flush=True)
    print("fields matched %d, mismatched %d" % (passed, failed))


if __name__ == "__main__":
    main()
