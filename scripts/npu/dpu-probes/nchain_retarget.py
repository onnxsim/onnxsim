"""Retarget a compiled NPU 5 blob holding a chain of N int8 (QDQ) convs to a new input height and width, strides, weights,
quantization parameters, biases and Relus without running the compiler.

Graph: uint8 x -> N times (Conv with int8 per-channel weights and optional int32 bias -> [Relu] -> uint8) -> y.

The template is a compiler-made blob for a chain of the same channel counts and kernels: an element-wise first task, then one
DPU task per conv, each waiting for the one before, one DMA for the input, one for the output and one per weight block. Its
tasks, barriers and work items are kept. Our placement needs no barrier edge the template may lack: every weight block has
memory of its own, and only activations share memory, along the order the tasks already have (see place()). The template's
own, tighter placement may rely on edges that ours merely does not need.

Scope: odd square kernels, padding k // 2, stride 1 or 2 dividing the height and width, channels multiple of 16, heights and
widths such that int8_retarget.first_task() accepts every conv's input, a template whose first task has as many parts as the
target's, on-chip use up to retarget_conv.MAX_END.

Usage:
  from nchain_retarget import retarget
  blob = retarget(template_path, height, width, layouts, strides, quants, relus)
Needs a checkout of Intel's npu_compiler for the register names (see decode_dpu.py).
"""
import struct

import chain_decode as C
import decode_dpu as D
import int8_retarget as I
import numpy as np
import retarget_conv as T

INV, VAR = I.INV, I.VAR
CMX, HEAP, DMA = T.CMX, T.HEAP, T.DMA_BYTES


def weight_bytes(cin, cout, k):
    return cout * (-(-cin * k * k // 16) * 16) + 256 * (cout // 16)


def shapes(c, k, h, w, strides):
    """[(cin, cout, k, h, w, stride)] per conv."""
    out = []
    for i, s in enumerate(strides):
        if h % s or w % s:
            raise ValueError("each stride must divide its input's height and width")
        out.append((c[i], c[i + 1], k[i], h, w, s))
        h, w = h // s, w // s
    if any(x % 16 for x in c):
        raise ValueError("channels must be multiples of 16")
    return out


def place(convs):
    """Addresses: "inp" (the graph input), "mid" (its reordered copy), "o<i>" per conv output, "w<i>" per weight block,
    "end". An activation only has to miss the one buffer its writer reads: conv i runs after everything before it, and
    reads only the buffer before its own output. Weights lie above all activations, since their loads are not ordered
    against the activations' lifetimes by anything we rely on."""
    cin, _, _, h, w, _ = convs[0]
    n_in = cin * h * w
    p, size = {"inp": HEAP, "mid": HEAP + n_in}, {"inp": n_in, "mid": n_in}
    top, source = HEAP + 2 * n_in, "mid"
    for i, (_, cout, _, hi, wi, s) in enumerate(convs):
        name = "o%d" % i
        size[name] = cout * (hi // s) * (wi // s)
        a, b = p[source], p[source] + size[source]
        p[name] = HEAP if HEAP + size[name] <= a else b
        top = max(top, p[name] + size[name])
        source = name
    for i, (ci, co, k, _, _, _) in enumerate(convs):
        name = "w%d" % i
        p[name], size[name] = top, weight_bytes(ci, co, k)
        top += size[name]
    p["end"] = top
    return p, size


def dpu_values(convs, p, post):
    """`post` is [(x_zp, y_zp, relu)] per conv."""
    out, source = {}, "mid"
    first_parts = None
    for i, (cin, cout, k, h, w, s) in enumerate(convs):
        one = I.dpu_values(cin, cout, k, h, w, s, dict(inp=p["inp"], mid=p[source], out=p["o%d" % i], w=p["w%d" % i]))
        parts = len(I.first_task(h, w)[1])
        values = I.post_values(*post[i])
        if i == 0:
            first_parts = parts
            out[(INV, 0)] = dict(one[(INV, 0)], **values[(INV, 0)])
            for j in range(parts):
                out[(VAR, j)] = one[(VAR, j)]
        out[(INV, i + 1)] = dict(one[(INV, 1)], **values[(INV, 1)])
        if i + 1 < len(convs):
            out[(INV, i + 1)]["odu_cfg.mode"] = 0  # the compiler uses the "superdense" output only for the chain's output
        out[(VAR, first_parts + i)] = one[(VAR, parts)]
        source = "o%d" % i
    return out


def metadata(convs, p, size):
    """The graph-shape metadata, as for a single conv with the chain's end channels and total stride, one byte per element."""
    cin, _, _, h, w, _ = convs[0]
    total = int(np.prod([c[5] for c in convs]))
    bits = {b + off for b in T.META_IN + T.META_OUT for off in (0, 8, 16)}
    values = T.other_values(cin, convs[-1][1], h, w, total, dict.fromkeys(("in_bytes", "out_bytes", "inp", "out", "w"), 0))
    return [(sec, off, n, v // 2 if off in bits else v) for sec, off, n, v in values if sec == "MetadataSection"]


def read_template(path, layouts):
    data = open(path, "rb").read()
    dec = C.decode(path, layouts)
    sections = D.elf_sections(data)
    inv = [dec[key] for key in sorted((k for k in dec if k[0] == INV + ".0.0"), key=lambda k: k[1])]
    var = [dec[key] for key in sorted((k for k in dec if k[0] == VAR + ".0.0"), key=lambda k: k[1])]
    n = len(inv) - 1
    parts = len(var) - n
    if n < 1 or parts < 1:
        raise ValueError("template does not have an element-wise task and one task per conv")
    convs_inv = inv[1:]
    if any(v["odu_cfg.dtype"] != I.DTYPE_U8 or not v["kernel_pad_cfg.wt_dense"] for v in convs_inv):
        raise ValueError("template convs do not all have uint8 outputs and uncompressed weights")
    c = [convs_inv[0]["tensor_size1.tensor_size_z"]] + [v["te_dim0.te_dim_z"] + 1 for v in convs_inv]
    if any(v["tensor_size1.tensor_size_z"] != c[i] for i, v in enumerate(convs_inv)):
        raise ValueError("template tasks are not a chain")
    k = [v["kernel_pad_cfg.kernel_x"] for v in convs_inv]
    strides = [v["tensor_mode.stride"] + 1 for v in convs_inv]
    h, w = convs_inv[0]["tensor_size0.tensor_size_y"], convs_inv[0]["tensor_size0.tensor_size_x"]
    old = {"inp": inv[0]["act_offset0.act_offset0"], "mid": inv[0]["odu_ac_base.ac_base"] << 4}
    for i, v in enumerate(convs_inv):
        old["o%d" % i] = v["odu_ac_base.ac_base"] << 4
        old["w%d" % i] = var[parts + i]["weight_start.weight_start"]
    # find each buffer's DMA. The compiler reuses addresses, so a DMA must also match in length; a weight DMA has a
    # relocated source (the constant buffer), the input DMA does not, and conv i waits for a barrier its weight DMA posts
    def relocations(section, index):
        o, nbytes = sections["rela.%s.symtab" % section]
        entries = (struct.unpack_from("<QQq", data, o + 24 * j) for j in range(nbytes // 24))
        return [add for at, _, add in entries if at == index * DMA + 40]

    def length(v):
        return v["dma_width.dma_width_src"] if "dma_width.dma_width_src" in v else v["dma_width_src.dma_width_src"]

    cin_n = [(c[i], c[i + 1], k[i]) for i in range(n)]
    n_in, n_out = c[0] * h * w, c[n] * (h // int(np.prod(strides))) * (w // int(np.prod(strides)))
    dmas, blocks = {}, []
    for what in ["input", "output"] + ["w%d" % i for i in range(n)]:
        hits = []
        for (section, index), v in dec.items():
            if not section.startswith("task.dma."):
                continue
            source, target = v.get("dma_src_addr.dma_src"), v.get("dma_dst_addr.dma_dst")
            if what == "input":
                ok = target == CMX + old["inp"] and length(v) == n_in and not relocations(section, index)
            elif what == "output":
                ok = source == CMX + old["o%d" % (n - 1)] and length(v) == n_out
            else:
                i = int(what[1:])
                posts = v["dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower"]
                ok = (target == CMX + old[what] and length(v) == weight_bytes(*cin_n[i]) and len(relocations(section, index)) == 1
                      and posts & inv[i + 1]["barriers_wait_mask_lo_.barriers_wait_mask_lo_"])
            if ok:
                hits.append((section, index))
        if len(hits) != 1:
            raise ValueError("template does not have exactly one DMA for %s: %s" % (what, hits))
        dmas[what] = hits[0]
        if what.startswith("w"):
            blocks.append(relocations(*hits[0])[0])
    post = [(v["mpe_cfg.mpe_actbias"], v["ppe_cfg.ppe_g8_bias_c"], v["ppe_fp_prelu.ppe_fp_prelu"] == I.RELU_PRELU)
            for v in convs_inv]
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum, shstr = struct.unpack_from("<HH", data, 0x3C)
    strings = struct.unpack_from("<Q", data, shoff + 64 * shstr + 24)[0]
    headers = {}
    for i in range(shnum):
        off = struct.unpack_from("<I", data, shoff + 64 * i)[0]
        headers[bytes(data[strings + off:data.index(b"\0", strings + off)]).decode(errors="replace")] = shoff + 64 * i
    old["end"] = struct.unpack_from("<Q", data, headers["buffer.CMX_NN.0"] + 32)[0]
    return data, sections, headers, (c, k, h, w, strides), old, dmas, blocks, post, parts


def retarget(path, h, w, layouts, strides=None, qs=None, relu=None):
    """Return the blob bytes. `strides`, `relu`: one per conv (default 1, none). `qs`: one quantization dict per conv (see
    int8_retarget.retarget), or None to keep the template's weights, scales, zero points and biases."""
    template, sections, headers, (c, k, h0, w0, strides0), old, dmas, blocks, post0, parts = read_template(path, layouts)
    n = len(k)
    strides, relu = list(strides or [1] * n), list(relu or [False] * n)
    before_convs, convs = shapes(c, k, h0, w0, strides0), shapes(c, k, h, w, strides)
    if len(I.first_task(h, w)[1]) != parts or len(I.first_task(h0, w0)[1]) != parts:
        raise ValueError("size needs a first task with as many parts as the template's (%d)" % parts)
    if qs is None:
        post = [(post0[i][0], post0[i][1], bool(relu[i])) for i in range(n)]
    else:
        for i in range(1, n):
            if (np.float32(qs[i]["x_scale"]), int(qs[i]["x_zp"])) != (np.float32(qs[i - 1]["y_scale"]), int(qs[i - 1]["y_zp"])):
                raise ValueError("conv %d's input quantization must be conv %d's output quantization" % (i + 1, i))
        post = [(int(qs[i]["x_zp"]), int(qs[i]["y_zp"]), bool(relu[i])) for i in range(n)]
    new, size = place(convs)
    if new["end"] > T.MAX_END:
        raise ValueError("needs on-chip memory up to 0x%x, past the largest size checked" % new["end"])
    _, size0 = place(before_convs)
    data = bytearray(template)

    def put(at, nbytes, before, after, what):
        found = int.from_bytes(data[at:at + nbytes], "little")
        if found != before:
            raise ValueError("template does not follow the rule for %s: holds 0x%x, rule gives 0x%x" % (what, found, before))
        data[at:at + nbytes] = after.to_bytes(nbytes, "little")

    before, after = dpu_values(before_convs, old, post0), dpu_values(convs, new, post)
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

    def dma(what, byte, was, now):
        section, index = dmas[what]
        put(sections[section][0] + index * DMA + byte, 8, was, now, "%s DMA +%d" % (what, byte))

    last, both = "o%d" % (n - 1), lambda v: v | v << 32
    dma("input", 24, both(size0["inp"]), both(size["inp"]))
    dma("input", 48, CMX + old["inp"], CMX + new["inp"])
    dma("output", 24, both(size0[last]), both(size[last]))
    dma("output", 40, CMX + old[last], CMX + new[last])
    for i in range(n):
        dma("w%d" % i, 48, CMX + old["w%d" % i], CMX + new["w%d" % i])
    for (section, off, nbytes, was), (_, _, _, now) in zip(metadata(before_convs, old, size0), metadata(convs, new, size)):
        put(sections[section][0] + off, nbytes, was, now, "%s+%d" % (section, off))
    constant = sections["buffer.Constant.0.constant"][0]
    for i, (cin, cout, kk, _, _, _) in enumerate(convs):
        name = "w%d" % i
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
    put(headers["io.NetworkOutput.0"] + 32, 8, size0[last], size[last], "output size")
    put(headers["buffer.CMX_NN.0"] + 32, 8, old["end"], new["end"], "on-chip size")
    put(sections["symtab.io.NetworkInput"][0] + 40, 8, size0["inp"], size["inp"], "input symbol size")
    put(sections["symtab.io.NetworkOutput"][0] + 40, 8, size0[last], size[last], "output symbol size")
    return bytes(data)
