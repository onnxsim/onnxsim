"""Retarget a compiled NPU 5 blob holding two int8 (QDQ) convs to a new input height and width, strides, weights,
quantization parameters, biases and Relus without running the compiler.

The compiler's int8 two-conv blob has the same three tasks, six barriers and one placement-dependent barrier edge as the
fp16 one, so this is chain_retarget.py's ordering with int8_retarget.py's descriptor and record rules, and a placement of
its own (see place()).

Graph: uint8 x -> Conv (int8 per-channel weights, optional int32 bias) -> [Relu] -> uint8 m -> Conv -> [Relu] -> uint8 y.
Scope: odd square kernels, padding k // 2, strides 1 or 2, channels multiple of 16, input width 16, 32 or 64, heights and
widths (also after each stride) multiples of 16. The template is a blob the compiler made for the same channels and kernels
with weights it stored uncompressed.

Usage:
  NPU_COMPILER_SRC=... python int8_chain_retarget.py TEMPLATE.blob HEIGHT WIDTH OUT.blob [--strides 1 1] [--relu1] [--relu2]
      [--quant1 Q1.npz --quant2 Q2.npz]
The .npz files are as for int8_retarget.py; the second conv's x_scale / x_zp must equal the first one's y_scale / y_zp.
"""
import argparse
import os
import struct

import chain_decode as C
import chain_retarget as R
import int8_retarget as I
import numpy as np
import retarget_conv as T

INV, VAR = I.INV, I.VAR


def weight_bytes(cin, cout, k):
    return cout * (-(-cin * k * k // 16) * 16) + 256 * (cout // 16)


class Shape(R.Shape):
    """chain_retarget.Shape with one byte per activation and per weight."""

    def __init__(self, c, k, h, w, s):
        super().__init__(c, k, h, w, s)
        self.size = dict(inp=c[0] * h * w, mid=c[0] * h * w, o1=c[1] * self.h1 * self.w1, o2=c[2] * self.h2 * self.w2,
                         wt1=weight_bytes(c[0], c[1], k[0]), wt2=weight_bytes(c[1], c[2], k[1]))


def place(sh, serialize=False):
    """On-chip placement as the compiler does it for these int8 chains: the input, the reordered input and both weight
    blocks one after another, largest first (equal sizes in that order); then the outputs as chain_retarget.place does. The
    second weights never share the input's space, so their load only waits for B2 with `serialize`."""
    n = sh.size
    p, at = {}, R.HEAP
    for name in sorted(("inp", "mid", "wt1", "wt2"), key=lambda x: -n[x]):
        p[name] = at
        at += n[name]
    p["o1"] = p["inp"] if n["o1"] <= n["inp"] else at
    p["o2"] = R.best_fit(n["o2"], [(p[x], n[x]) for x in ("o1", "wt2")], at)
    p["end"] = max(p[x] + n[x] for x in n)
    p["wait"] = int(serialize)
    return p


def dpu_values(sh, p, post):
    """`post` is [(x_zp, y_zp, relu)] for the two convs."""
    one = I.dpu_values(sh.c[0], sh.c[1], sh.k[0], sh.h, sh.w, sh.s[0],
                       dict(inp=p["inp"], mid=p["mid"], out=p["o1"], w=p["wt1"]))
    two = I.dpu_values(sh.c[1], sh.c[2], sh.k[1], sh.h1, sh.w1, sh.s[1], dict(inp=0, mid=p["o1"], out=p["o2"], w=p["wt2"]))
    one[(INV, 2)], one[(VAR, 2)] = two[(INV, 1)], two[(VAR, 1)]
    for conv in (0, 1):
        values = I.post_values(*post[conv])
        one[(INV, conv + 1)].update(values[(INV, 1)])
        if conv == 0:
            one[(INV, 0)].update(values[(INV, 0)])
    return one


def other_values(sh, p, w2dma):
    """chain_retarget.other_values for byte-sized tensors: the metadata strides count 8 bits per element, not 16."""
    metadata_bits = {b + off for b in T.META_IN + T.META_OUT for off in (0, 8, 16)}
    # the fp16 function takes the DMA widths and addresses from sh and p, and computes metadata strides for 16 bits
    return [(sec, off, size, value // 2 if sec == "MetadataSection" and off in metadata_bits else value)
            for sec, off, size, value in R.other_values(sh, p, w2dma)]


def read_template(path, layouts):
    data, sections, headers, sh0, old, blocks, _, _, w2dma = R.read_template(path, layouts)
    dec = C.decode(path, layouts)
    convs = [dec[("task.dpu.invariant.0.0", i)] for i in (1, 2)]
    if any(v["odu_cfg.dtype"] != I.DTYPE_U8 for v in convs):
        raise ValueError("template convs do not have uint8 outputs")
    if not all(v["kernel_pad_cfg.wt_dense"] for v in convs):
        raise ValueError("template weights are stored compressed")
    post = [(v["mpe_cfg.mpe_actbias"], v["ppe_cfg.ppe_g8_bias_c"], v["ppe_fp_prelu.ppe_fp_prelu"] == I.RELU_PRELU)
            for v in convs]
    return data, sections, headers, Shape(sh0.c, sh0.k, sh0.h, sh0.w, sh0.s), old, blocks, post, w2dma


def retarget(path, h, w, layouts, strides=(1, 1), qs=None, relu=(False, False), serialize=False):
    """Return the blob bytes. `qs` is the two convs' quantization dicts (see int8_retarget.retarget) or None to keep the
    template's weights, scales, zero points and biases."""
    template, sections, headers, sh0, old, blocks, post0, w2dma = read_template(path, layouts)
    sh = Shape(sh0.c, sh0.k, h, w, tuple(strides))
    if w not in I.WIDTHS or sh0.w not in I.WIDTHS:
        raise ValueError("input width must be one of %s" % (I.WIDTHS,))
    if qs is None:
        post = [(post0[i][0], post0[i][1], bool(relu[i])) for i in (0, 1)]
    else:
        if (np.float32(qs[1]["x_scale"]), int(qs[1]["x_zp"])) != (np.float32(qs[0]["y_scale"]), int(qs[0]["y_zp"])):
            raise ValueError("the second conv's input quantization must be the first conv's output quantization")
        post = [(int(qs[i]["x_zp"]), int(qs[i]["y_zp"]), bool(relu[i])) for i in (0, 1)]
    new = place(sh, serialize)
    R.check_placement(sh, new)
    if new["end"] > R.MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    data = bytearray(template)

    def put(at, size, before, after, what):
        found = int.from_bytes(data[at:at + size], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + size] = after.to_bytes(size, "little")

    before, after = dpu_values(sh0, old, post0), dpu_values(sh, new, post)
    for (prefix, entry), fields in after.items():
        start = sections[prefix + ".0.0"][0]
        entry_size, regs = layouts[dict(C.SECTIONS)[prefix]]
        for key, value in fields.items():
            reg, field = key.split(".")
            _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
            width, pos = next((n, q) for f, n, q in members if f == field)
            at = start + entry * entry_size + reg_off
            word = int.from_bytes(data[at:at + reg_size], "little")
            have = (word >> pos) & ((1 << width) - 1)
            if have != before[(prefix, entry)][key]:
                raise ValueError("template does not follow the rule for %s %d %s: holds 0x%x, rule gives 0x%x" % (
                    prefix, entry, key, have, before[(prefix, entry)][key]))
            assert 0 <= value < 1 << width, key
            word = (word & ~(((1 << width) - 1) << pos)) | value << pos
            data[at:at + reg_size] = word.to_bytes(reg_size, "little")
    for (section, off, size, was), (_, _, _, value) in zip(other_values(sh0, old, w2dma), other_values(sh, new, w2dma)):
        put(sections[section][0] + off, size, was, value, "%s+%d" % (section, off))
    constant = sections["buffer.Constant.0.constant"][0]
    for conv, (name, block) in enumerate(zip(("wt1", "wt2"), blocks)):
        cin, cout, k = sh.c[conv], sh.c[conv + 1], sh.k[conv]
        if qs is not None:
            mult, bias = I.channel_records(qs[conv], cout)
        for o in range(cout):
            at = constant + block + 16 * o
            word, mark = struct.unpack_from("<II", data, at)
            if not old[name] <= word < old[name] + sh0.size[name] or mark != 0xFFFFFF:
                raise ValueError("conv %d weight record %d is not as expected: 0x%x 0x%x" % (conv + 1, o, word, mark))
            struct.pack_into("<I", data, at, word + new[name] - old[name])
            if qs is not None:
                data[at + 8:at + 16] = mult[o].tobytes() + bias[o].tobytes()
        if qs is not None and qs[conv].get("weights") is not None:
            weights = np.asarray(qs[conv]["weights"])
            if weights.shape != (cout, cin, k, k) or weights.dtype != np.int8:
                raise ValueError("weights %d must be int8 %s" % (conv + 1, (cout, cin, k, k)))
            raw = (np.ascontiguousarray(weights.transpose(0, 2, 3, 1)).view(np.uint8) ^ 0x80).tobytes()
            start = constant + block + 256 * (cout // 16)
            data[start:start + len(raw)] = raw
    put(headers["io.NetworkInput.0"] + 32, 8, sh0.size["inp"], sh.size["inp"], "input size")
    put(headers["io.NetworkOutput.0"] + 32, 8, sh0.size["o2"], sh.size["o2"], "output size")
    put(headers["buffer.CMX_NN.0"] + 32, 8, old["end"], new["end"], "on-chip size")
    put(sections["symtab.io.NetworkInput"][0] + 40, 8, sh0.size["inp"], sh.size["inp"], "input symbol size")
    put(sections["symtab.io.NetworkOutput"][0] + 40, 8, sh0.size["o2"], sh.size["o2"], "output symbol size")
    return bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template")
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("out")
    ap.add_argument("--strides", type=int, nargs=2, default=(1, 1), choices=[1, 2])
    for i in "12":
        ap.add_argument("--relu" + i, action="store_true")
        ap.add_argument("--quant" + i)
    ap.add_argument("--compiler-src", default=os.environ.get("NPU_COMPILER_SRC"))
    a = ap.parse_args()
    if bool(a.quant1) != bool(a.quant2):
        ap.error("give both --quant1 and --quant2, or neither")
    qs = [dict(np.load(a.quant1)), dict(np.load(a.quant2))] if a.quant1 else None
    blob = retarget(a.template, a.height, a.width, C.load_layouts(a.compiler_src), a.strides, qs, (a.relu1, a.relu2))
    open(a.out, "wb").write(blob)


if __name__ == "__main__":
    main()
