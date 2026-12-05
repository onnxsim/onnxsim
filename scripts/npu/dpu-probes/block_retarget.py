"""Retarget a compiled NPU 5 blob holding an int8 residual block with identity shortcut (three convs and the add) to a new
input height and width, weights, quantization parameters and biases without running the compiler.

Graph, as ResNet50's quantized identity blocks have it: uint8 x (zero point 0) -> Conv -> Conv -> Conv (each followed by
Quantize; Relu is the zero point 0 of the first two) -> Add(that, x) -> uint8 y (zero point 0, which is the block's Relu).

The template is a compiler-made blob of such a block with the same channel counts and kernels: a first task, three conv
tasks and the add task, each waiting for the one before; one DMA for the input, a second one that loads the input again for
the add after the first conv, one per weight block and one for the output. All are kept. Both the first task and the add read
one operand through the weight pointer.

The add's constants follow npu_compiler's EltwiseQuantizationApproximation (see add_constants()); its source was read, not
copied.

Scope: strides 1; channels multiple of 16; first conv input = block output channels; height x width a multiple of 16, and
widths that are multiples of 16 up to 48 (wider ones were not compared with the compiler); on-chip use up to
retarget_conv.MAX_END.
"""
import math
import struct

import chain_decode as C
import decode_dpu as D
import int8_retarget as I
import nchain_retarget as N
import numpy as np
import retarget_conv as T

INV, VAR = I.INV, I.VAR
CMX, HEAP, DMA = T.CMX, T.HEAP, T.DMA_BYTES


def approximate(target):
    """(mult, shift) with mult / 2**shift just below target and mult a 15-bit number."""
    mantissa, exponent = math.frexp(target)
    return int(math.floor(mantissa * 2**15)), 15 - exponent


def add_constants(a, b, y):
    """(multiplier of operand A, of operand B, fp32 bits of the output multiplier) for real scales a, b of the inputs and y of
    the output: the inputs are aligned to the finer of their two shifts if both multipliers still fit 16 bits, else to the
    coarser one."""
    (ma, sa), (mb, sb), (mo, so) = approximate(a), approximate(b), approximate(1.0 / y)
    fine, coarse = max(sa, sb), min(sa, sb)
    if fine + so <= 63 and ma <= 65535 >> (fine - sa) and mb <= 65535 >> (fine - sb):
        ma, mb, so = ma << (fine - sa), mb << (fine - sb), so + fine
    else:
        ma, mb, so = ma >> (sa - coarse), mb >> (sb - coarse), so + coarse
    return ma, mb, I.bits(mo / 2.0**so)


def check_shape(c, h, w):
    if any(x % 16 for x in c) or c[0] != c[3]:
        raise ValueError("channels must be multiples of 16 and the block's output channels its input channels")
    if h * w % 16 or (w % 16 == 0 and w > 48):
        raise ValueError("height x width must be a multiple of 16, and a width that is one at most 48")


def first_fit(size, busy):
    at = HEAP
    for a, n in sorted(busy):
        if a - at >= size:
            break
        at = max(at, a + n)
    return at


def place(c, k, h, w, after_conv1):
    """Addresses of "inp", "mid" (reordered input), "o0".."o2" (conv outputs), "b" (the input loaded again), "o3" (the
    block's output), "w0".."w2", and "end"; with their sizes. The second input load starts after the first task, so it may
    use the memory of "inp"; only if the template makes it wait for conv 1 (`after_conv1`) may it also use that of "mid",
    which conv 1 reads. It must miss everything conv 2 or conv 3 touches. The add may write over its first operand."""
    n = c[0] * h * w
    size = dict(inp=n, mid=n, o0=c[1] * h * w, o1=c[2] * h * w, o2=n, b=n, o3=n)
    best = None
    for b_first in (False, True):
        for in_place in (False, True):
            p = {"inp": HEAP, "mid": HEAP + n}
            span = lambda *names: [(p[x], size[x]) for x in names]  # noqa: E731
            if b_first:
                p["b"] = HEAP
                p["o0"] = first_fit(size["o0"], span("mid", "b"))
                p["o1"] = first_fit(size["o1"], span("o0", "b"))  # "mid" is dead once conv 1 is done
                p["o2"] = first_fit(size["o2"], span("o1", "b"))
            else:
                p["o0"] = first_fit(size["o0"], span("mid"))
                p["o1"] = first_fit(size["o1"], span("o0"))
                p["o2"] = first_fit(size["o2"], span("o1"))
                p["b"] = first_fit(size["b"], span("o0", "o1", "o2", *(() if after_conv1 else ("mid",))))
            p["o3"] = p["o2"] if in_place else first_fit(size["o3"], span("o2", "b"))
            top = max(p[x] + size[x] for x in p)
            for i in range(3):
                name = "w%d" % i
                p[name], size[name] = top, N.weight_bytes(c[i], c[i + 1], k[i])
                top += size[name]
            p["end"] = top
            # a separate output buffer as long as it fits: in place only when it does not
            key = (top > T.MAX_END, in_place, top)
            if best is None or key < best[0]:
                best = (key, p)
    return best[1], size


def dpu_values(c, k, h, w, p, post, add):
    """`post` is [(x_zp, y_zp, False)] per conv; `add` is (A zero point, multiplier a, multiplier b, output multiplier)."""
    out = {}
    x, z = (h, w) if w % 16 == 0 else (h * w // 16, 16)
    volume = c[0] * h * w
    out[(INV, 0)] = {"tensor_size0.tensor_size_x": x, "tensor_size1.tensor_size_z": z, "te_dim0.te_dim_z": z - 1,
                     "te_dim1.te_dim_x": x - 1, "odu_ac_base.ac_base": p["mid"] >> 4,
                     # the operand read through the weight pointer is also named by these (as in the add task)
                     "act_offset1.act_offset1": p["inp"], "act_offset2.act_offset2": p["inp"], "act_offset3.act_offset3": p["inp"],
                     "tensor_start.tensor_start": p["inp"] >> 4}
    out[(VAR, 0)] = {"workload_size0.workload_size_x": x, "workload_size1.workload_size_z": z, "te_end0.te_end_z": z - 1,
                     "te_end1.te_end_x": x - 1, "weight_size.weight_size": volume, "weight_num.weight_num": z,
                     "weight_start.weight_start": p["inp"] >> 4}
    source = "mid"
    for i in range(3):
        one = I.dpu_values(c[i], c[i + 1], k[i], h, w, 1, dict(inp=p["inp"], mid=p[source], out=p["o%d" % i], w=p["w%d" % i]))
        out[(INV, i + 1)] = dict(one[(INV, 1)], **I.post_values(*post[i])[(INV, 1)])
        if i < 2:  # "superdense" output (set by I.dpu_values from the width) only for the conv whose output the add reads
            out[(INV, i + 1)]["odu_cfg.mode"] = 0
        out[(VAR, i + 1)] = one[(VAR, len(I.first_task(h, w)[1]))]
        source = "o%d" % i
    out[(INV, 1)]["mpe_cfg.mpe_actbias"] = post[0][0]
    size = (h, c[0], w) if w % 16 == 0 else (w, h, c[0])  # (x, y, z): the flat buffer, so that z is a multiple of 16
    sx, sy, sz = size
    az, ea, eb, ppe = add
    a = p["o2"]
    out[(INV, 4)] = {
        "tensor_size0.tensor_size_x": sx, "tensor_size0.tensor_size_y": sy, "tensor_size1.tensor_size_z": sz,
        "te_dim0.te_dim_y": sy - 1, "te_dim0.te_dim_z": sz - 1, "te_dim1.te_dim_x": sx - 1,
        "act_offset1.act_offset1": a, "act_offset2.act_offset2": a, "act_offset3.act_offset3": a,
        "tensor_start.tensor_start": a >> 4, "odu_ac_base.ac_base": p["o3"] >> 4, "mpe_cfg.mpe_actbias": az,
        "elop_scale.elop_scale_a": ea, "elop_scale.elop_scale_b": eb, "ppe_fp_scale.ppe_fp_scale": ppe}
    out[(VAR, 4)] = {
        "workload_size0.workload_size_x": sx, "workload_size0.workload_size_y": sy, "workload_size1.workload_size_z": sz,
        "te_end0.te_end_y": sy - 1, "te_end0.te_end_z": sz - 1, "te_end1.te_end_x": sx - 1,
        "weight_size.weight_size": volume, "weight_num.weight_num": sz, "weight_start.weight_start": p["b"] >> 4}
    return out


def constants_of(qs, out_scale):
    """The add's (A zero point, multiplier a, multiplier b, output multiplier) from the block's quantization."""
    a = I.span(qs[2]["y_scale"], int(qs[2]["y_zp"]))
    b = I.span(qs[0]["x_scale"], 0)
    return (int(qs[2]["y_zp"]),) + add_constants(a, b, I.span(out_scale, 0))


def read_template(path, layouts):
    data = open(path, "rb").read()
    dec = C.decode(path, layouts)
    sections = D.elf_sections(data)
    inv = [dec[k] for k in sorted((k for k in dec if k[0] == INV + ".0.0"), key=lambda k: k[1])]
    var = [dec[k] for k in sorted((k for k in dec if k[0] == VAR + ".0.0"), key=lambda k: k[1])]
    if len(inv) != 5 or len(var) != 5:
        raise ValueError("template does not have the five tasks of an unsplit block")
    convs = inv[1:4]
    if any(not v["kernel_pad_cfg.wt_dense"] for v in convs):
        raise ValueError("template weights are stored compressed")
    c = [convs[0]["tensor_size1.tensor_size_z"]] + [v["te_dim0.te_dim_z"] + 1 for v in convs]
    k = [v["kernel_pad_cfg.kernel_x"] for v in convs]
    h, w = convs[0]["tensor_size0.tensor_size_y"], convs[0]["tensor_size0.tensor_size_x"]
    old = {"inp": var[0]["weight_start.weight_start"] << 4, "mid": inv[0]["odu_ac_base.ac_base"] << 4,
           "b": var[4]["weight_start.weight_start"] << 4, "o3": inv[4]["odu_ac_base.ac_base"] << 4}
    for i in range(3):
        old["o%d" % i] = convs[i]["odu_ac_base.ac_base"] << 4
        old["w%d" % i] = var[i + 1]["weight_start.weight_start"]

    def relocations(section, index):
        o, nbytes = sections["rela.%s.symtab" % section]
        entries = (struct.unpack_from("<QQq", data, o + 24 * j) for j in range(nbytes // 24))
        return [add for at, _, add in entries if at == index * DMA + 40]

    n_in = c[0] * h * w
    dmas, blocks = {}, []
    for what in ("inp", "b", "o3", "w0", "w1", "w2"):
        hits = []
        for (section, index), v in dec.items():
            if not section.startswith("task.dma."):
                continue
            length = v.get("dma_width_src.dma_width_src", v.get("dma_width.dma_width_src"))
            if what == "o3":
                ok = v.get("dma_src_addr.dma_src") == CMX + old[what] and length == n_in
            else:
                ok = v.get("dma_dst_addr.dma_dst") == CMX + old[what]
                if what.startswith("w"):
                    i = int(what[1])
                    ok = ok and length == N.weight_bytes(c[i], c[i + 1], k[i]) and len(relocations(section, index)) == 1 and (
                        v["dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower"]
                        & inv[i + 1]["barriers_wait_mask_lo_.barriers_wait_mask_lo_"])
                else:  # both loads of the input may target the same address: only the second one waits for a barrier
                    waits = v.get("dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower", 0)
                    ok = ok and length == n_in and bool(waits) == (what == "b")
            if ok:
                hits.append((section, index))
        if len(hits) != 1:
            raise ValueError("template does not have exactly one DMA for %s: %s" % (what, hits))
        dmas[what] = hits[0]
        if what.startswith("w"):
            blocks.append(relocations(*hits[0])[0])
    waits = dec[dmas["b"]]["dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower"]
    first_posts, conv1_posts = (inv[i]["barriers_post_mask_lo_.barriers_post_mask_lo_"] for i in (0, 1))
    if waits not in (first_posts, conv1_posts):
        raise ValueError("the second input load waits for something unknown: 0x%x" % waits)
    post = [(v["mpe_cfg.mpe_actbias"], v["ppe_cfg.ppe_g8_bias_c"], False) for v in convs]
    add = (inv[4]["mpe_cfg.mpe_actbias"], inv[4]["elop_scale.elop_scale_a"], inv[4]["elop_scale.elop_scale_b"],
           inv[4]["ppe_fp_scale.ppe_fp_scale"])
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    strings = struct.unpack_from("<Q", data, shoff + 64 * shstr + 24)[0]
    headers = {}
    for i in range(shnum):
        off = struct.unpack_from("<I", data, shoff + 64 * i)[0]
        headers[bytes(data[strings + off:data.index(b"\0", strings + off)]).decode(errors="replace")] = shoff + 64 * i
    old["end"] = struct.unpack_from("<Q", data, headers["buffer.CMX_NN.0"] + 32)[0]
    return data, sections, headers, (c, k, h, w), old, dmas, blocks, post, add, waits == conv1_posts


def retarget(path, h, w, layouts, qs=None, out_scale=None):
    """Return the blob bytes. `qs`: one quantization dict per conv (see int8_retarget.retarget), the first with x_zp 0, with
    `out_scale` the scale of the block's output; or None to keep the template's."""
    template, sections, headers, (c, k, h0, w0), old, dmas, blocks, post0, add0, after_conv1 = read_template(path, layouts)
    check_shape(c, h, w)
    check_shape(c, h0, w0)
    if qs is None:
        post, add = post0, add0
    else:
        if int(qs[0]["x_zp"]) != 0 or out_scale is None:
            raise ValueError("the block input's zero point must be 0, and the output scale given")
        for i in (1, 2):
            if (np.float32(qs[i]["x_scale"]), int(qs[i]["x_zp"])) != (np.float32(qs[i - 1]["y_scale"]), int(qs[i - 1]["y_zp"])):
                raise ValueError("conv %d's input quantization must be conv %d's output quantization" % (i + 1, i))
        post = [(int(q["x_zp"]), int(q["y_zp"]), False) for q in qs]
        add = constants_of(qs, out_scale)
    new, size = place(c, k, h, w, after_conv1)
    if new["end"] > T.MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    size0 = dict(size, inp=c[0] * h0 * w0, mid=c[0] * h0 * w0, o0=c[1] * h0 * w0, o1=c[2] * h0 * w0)
    size0.update(o2=size0["inp"], b=size0["inp"], o3=size0["inp"])
    data = bytearray(template)

    def put(at, nbytes, before, after, what):
        found = int.from_bytes(data[at:at + nbytes], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + nbytes] = after.to_bytes(nbytes, "little")

    before, after = dpu_values(c, k, h0, w0, old, post0, add0), dpu_values(c, k, h, w, new, post, add)
    for (prefix, entry), fields in after.items():
        start = sections[prefix + ".0.0"][0]
        entry_size, regs = layouts[dict(C.SECTIONS)[prefix]]
        for key, value in fields.items():
            reg, field = key.split(".")
            _, reg_off, reg_size, members = next(r for r in regs if r[0] == reg)
            width, pos = next((a, b) for f, a, b in members if f == field)
            at = start + entry * entry_size + reg_off
            word = int.from_bytes(data[at:at + reg_size], "little")
            have = (word >> pos) & ((1 << width) - 1)
            if have != before[(prefix, entry)][key]:
                raise ValueError("template does not follow the rule for %s %d %s: holds 0x%x, rule gives 0x%x" % (
                    prefix, entry, key, have, before[(prefix, entry)][key]))
            assert 0 <= value < 1 << width, key
            word = (word & ~(((1 << width) - 1) << pos)) | value << pos
            data[at:at + reg_size] = word.to_bytes(reg_size, "little")
        if prefix == INV and entry == 4:  # the fp and bf16 views of the two multipliers share their bits
            for reg, reg_off, reg_size, members in regs:
                for field, width, pos in members:
                    for operand, value in (("a", add[1]), ("b", add[2])):
                        if field in ("elop_scale_%s_fp" % operand, "elop_scale_%s_bfp" % operand):
                            at = start + entry * entry_size + reg_off
                            word = int.from_bytes(data[at:at + reg_size], "little")
                            assert (word >> pos) & ((1 << width) - 1) == value, field

    def dma(what, byte, was, now):
        section, index = dmas[what]
        put(sections[section][0] + index * DMA + byte, 8, was, now, "%s DMA +%d" % (what, byte))

    both = lambda v: v | v << 32  # noqa: E731
    for what in ("inp", "b"):
        dma(what, 24, both(size0["inp"]), both(size["inp"]))
        dma(what, 48, CMX + old[what], CMX + new[what])
    dma("o3", 24, both(size0["o3"]), both(size["o3"]))
    dma("o3", 40, CMX + old["o3"], CMX + new["o3"])
    for i in range(3):
        dma("w%d" % i, 48, CMX + old["w%d" % i], CMX + new["w%d" % i])
    chain = lambda hh, ww: [(c[i], c[i + 1], k[i], hh, ww, 1) for i in range(3)]  # noqa: E731
    for (section, off, nbytes, was), (_, _, _, now) in zip(N.metadata(chain(h0, w0), old, size0), N.metadata(chain(h, w), new, size)):
        put(sections[section][0] + off, nbytes, was, now, "%s+%d" % (section, off))
    constant = sections["buffer.Constant.0.constant"][0]
    for i in range(3):
        name, cin, cout, kk = "w%d" % i, c[i], c[i + 1], k[i]
        if qs is not None:
            mult, bias = I.channel_records(qs[i], cout)
        for o in range(cout):
            at = constant + blocks[i] + 16 * o
            word, mark = struct.unpack_from("<II", data, at)
            if not old[name] <= word < old[name] + size[name] or mark != 0xFFFFFF:
                raise ValueError("conv %d weight record %d is not as expected: 0x%x 0x%x" % (i + 1, o, word, mark))
            struct.pack_into("<I", data, at, word + new[name] - old[name])
            if qs is not None:
                data[at + 8:at + 16] = mult[o].tobytes() + bias[o].tobytes()
        if qs is not None and qs[i].get("weights") is not None:
            weights = np.asarray(qs[i]["weights"])
            if weights.shape != (cout, cin, kk, kk) or weights.dtype != np.int8:
                raise ValueError("weights %d must be int8 %s" % (i + 1, (cout, cin, kk, kk)))
            raw = (np.ascontiguousarray(weights.transpose(0, 2, 3, 1)).view(np.uint8) ^ 0x80).tobytes()
            start = constant + blocks[i] + 256 * (cout // 16)
            data[start:start + len(raw)] = raw
    put(headers["io.NetworkInput.0"] + 32, 8, size0["inp"], size["inp"], "input size")
    put(headers["io.NetworkOutput.0"] + 32, 8, size0["o3"], size["o3"], "output size")
    put(headers["buffer.CMX_NN.0"] + 32, 8, old["end"], new["end"], "on-chip size")
    put(sections["symtab.io.NetworkInput"][0] + 40, 8, size0["inp"], size["inp"], "input symbol size")
    put(sections["symtab.io.NetworkOutput"][0] + 40, 8, size0["o3"], size["o3"], "output symbol size")
    return bytes(data)
