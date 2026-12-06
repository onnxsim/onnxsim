"""DPU descriptors and weight blocks of an int8 residual block with a convolution shortcut (ResNet50's downsample blocks),
for blob_sched.py.

Graph: uint8 x (zero point 0) -> Conv 1x1 -> Conv 3x3 (stride s) -> Conv 1x1, and x -> Conv 1x1 (stride s), the shortcut;
Add(the two, each quantized) -> uint8 y (zero point 0). The Relus of the first two convs are their zero point 0.

The template is a compiler-made blob of such a block at stride 2 that it did not split: six tasks in a chain, the first a
copy of the input into the layout the convs read, then the shortcut, the three convs and the add. Every field rewritten here
is first computed for the template's own shape and quantization and must equal what the template holds; from a stride 2
template either stride can be built. Against an identity block's add, the new thing is a second operand with a zero point.
"""
import struct

import block_retarget as R
import chain_decode as C
import decode_dpu as D
import int8_retarget as I
import nchain_retarget as N
import numpy as np
import retarget_conv as T

INV, VAR = R.INV, R.VAR
INV_BYTES, VAR_BYTES = 352, 224
TASKS = 6
KERNELS = (1, 3, 1)
# the weight blocks: the shortcut's, then the three convs'. Their tasks are 1 to 4, their on-chip addresses p[name]
WEIGHTS = ("ws", "w0", "w1", "w2")
OUTPUTS = ("sh", "o0", "o1", "o2")


def convs(c, h, w, s):
    """(cin, cout, kernel, input height, input width, stride, input buffer) of tasks 1 to 4."""
    return [(c[0], c[3], 1, h, w, s, "mid"), (c[0], c[1], 1, h, w, 1, "mid"), (c[1], c[2], 3, h, w, s, "o0"),
            (c[2], c[3], 1, h // s, w // s, 1, "o1")]


def check_shape(c, h, w, s):
    if any(x % 16 for x in c):
        raise ValueError("channels must be multiples of 16")
    if s not in (1, 2) or h % s or w % s:
        raise ValueError("stride must be 1 or 2 and divide height and width")
    if h * w % 16 or (w % 16 == 0 and w > 48):
        raise ValueError("height x width must be a multiple of 16, and a width that is one at most 48")


def quantization(qs, short, out_scale):
    """(zero points per conv task as (input, output), the add's constants) from the quantization of the three convs, of the
    shortcut and of the block's output."""
    post = [(int(q["x_zp"]), int(q["y_zp"])) for q in [short] + list(qs)]
    a, b = I.span(qs[2]["y_scale"], int(qs[2]["y_zp"])), I.span(short["y_scale"], int(short["y_zp"]))
    add = (int(qs[2]["y_zp"]), int(short["y_zp"])) + R.add_constants(a, b, I.span(out_scale, 0))
    return post, add


def values(c, h, w, s, p, post, add):
    """{(section, task): {"register.field": value}} of the six tasks, the third conv and the add in the layout the convs use
    (as for a block that another one follows)."""
    ho, wo = h // s, w // s
    out = {}
    x, z = (h, w) if w % 16 == 0 else (h * w // 16, 16)
    out[(INV, 0)] = {"tensor_size0.tensor_size_x": x, "tensor_size1.tensor_size_z": z, "te_dim0.te_dim_z": z - 1,
                     "te_dim1.te_dim_x": x - 1, "odu_ac_base.ac_base": p["mid"] >> 4,
                     "act_offset1.act_offset1": p["inp"], "act_offset2.act_offset2": p["inp"],
                     "act_offset3.act_offset3": p["inp"], "tensor_start.tensor_start": p["inp"] >> 4}
    out[(VAR, 0)] = {"workload_size0.workload_size_x": x, "workload_size1.workload_size_z": z, "te_end0.te_end_z": z - 1,
                     "te_end1.te_end_x": x - 1, "weight_size.weight_size": c[0] * h * w, "weight_num.weight_num": z,
                     "weight_start.weight_start": p["inp"] >> 4}
    for i, (cin, cout, k, hh, ww, stride, source) in enumerate(convs(c, h, w, s)):
        place = dict(inp=p["mid"], mid=p[source], out=p[OUTPUTS[i]], w=p[WEIGHTS[i]])
        one = I.dpu_values(cin, cout, k, hh, ww, stride, place)
        out[(INV, i + 1)] = dict(one[(INV, 1)], **I.post_values(post[i][0], post[i][1], False)[(INV, 1)])
        out[(INV, i + 1)].update({"odu_cfg.mode": 0, "odu_cfg.permutation": 0})
        out[(VAR, i + 1)] = one[(VAR, len(I.first_task(hh, ww)[1]))]
    az, bz, ea, eb, ppe = add
    a = p["o2"]
    out[(INV, 5)] = {
        "tensor_size0.tensor_size_x": wo, "tensor_size0.tensor_size_y": ho, "tensor_size1.tensor_size_z": c[3],
        "te_dim0.te_dim_y": ho - 1, "te_dim0.te_dim_z": c[3] - 1, "te_dim1.te_dim_x": wo - 1,
        "act_offset1.act_offset1": a, "act_offset2.act_offset2": a, "act_offset3.act_offset3": a,
        "tensor_start.tensor_start": a >> 4, "odu_ac_base.ac_base": p["o3"] >> 4, "odu_cfg.mode": 0,
        "odu_cfg.permutation": 0, "mpe_cfg.mpe_actbias": az, "mpe_cfg.mpe_wtbias": bz, "elop_scale.elop_scale_a": ea,
        "elop_scale.elop_scale_b": eb, "ppe_fp_scale.ppe_fp_scale": ppe}
    out[(VAR, 5)] = {
        "workload_size0.workload_size_x": wo, "workload_size0.workload_size_y": ho, "workload_size1.workload_size_z": c[3],
        "te_end0.te_end_y": ho - 1, "te_end0.te_end_z": c[3] - 1, "te_end1.te_end_x": wo - 1,
        "weight_size.weight_size": c[3] * ho * wo, "weight_num.weight_num": c[3], "weight_start.weight_start": p["sh"] >> 4}
    return out


def last_values(w, s, out):
    """Change `values()` for the block whose output is the network's: the add writes the output layout."""
    out[(INV, 5)].update({"odu_cfg.mode": int(w // s % 16 != 0), "odu_cfg.permutation": 5})


class Template:
    def __init__(self, path, layouts):
        data = open(path, "rb").read()
        dec = C.decode(path, layouts)
        sections = D.elf_sections(data)
        inv = [dec[k] for k in sorted((k for k in dec if k[0] == INV + ".0.0"), key=lambda k: k[1])]
        var = [dec[k] for k in sorted((k for k in dec if k[0] == VAR + ".0.0"), key=lambda k: k[1])]
        if len(inv) != TASKS or len(var) != TASKS:
            raise ValueError("template does not have the six tasks of an unsplit block with a convolution shortcut")
        if any(not v["kernel_pad_cfg.wt_dense"] for v in inv[1:5]):
            raise ValueError("template weights are stored compressed")
        c = [inv[2]["tensor_size1.tensor_size_z"]] + [inv[i]["te_dim0.te_dim_z"] + 1 for i in (2, 3, 4)]
        s = inv[1]["tensor_mode.stride"] + 1
        h, w = inv[2]["tensor_size0.tensor_size_y"], inv[2]["tensor_size0.tensor_size_x"]
        if s != 2 or inv[1]["te_dim0.te_dim_z"] + 1 != c[3] or [inv[i]["kernel_pad_cfg.kernel_x"] for i in range(1, 5)] != [
                1, 1, 3, 1]:
            raise ValueError("template is not a shortcut conv and a 1-3-1 chain at stride 2")
        self.c, self.shape = c, (h, w, s)
        old = {"inp": var[0]["weight_start.weight_start"] << 4, "mid": inv[0]["odu_ac_base.ac_base"] << 4,
               "o3": inv[5]["odu_ac_base.ac_base"] << 4}
        for i in range(4):
            old[OUTPUTS[i]] = inv[i + 1]["odu_ac_base.ac_base"] << 4
            old[WEIGHTS[i]] = var[i + 1]["weight_start.weight_start"]
        self.old = old
        post = [(inv[i]["mpe_cfg.mpe_actbias"], inv[i]["ppe_cfg.ppe_g8_bias_c"]) for i in range(1, 5)]
        a = inv[5]
        add = (a["mpe_cfg.mpe_actbias"], a["mpe_cfg.mpe_wtbias"], a["elop_scale.elop_scale_a"], a["elop_scale.elop_scale_b"],
               a["ppe_fp_scale.ppe_fp_scale"])
        check_shape(c, h, w, s)
        rule = values(c, h, w, s, old, post, add)
        last_values(w, s, rule)
        for (section, task), fields in rule.items():
            have = (inv if section == INV else var)[task]
            for key, value in fields.items():
                if have[key] != value:
                    raise ValueError("template does not follow the rule for %s %d %s: holds 0x%x, rule gives 0x%x" % (
                        section, task, key, have[key], value))
        self.inv = data[slice(*_span(sections[INV + ".0.0"]))]
        self.var = data[slice(*_span(sections[VAR + ".0.0"]))]
        shapes = [(cin, cout, k) for cin, cout, k, *_ in convs(c, h, w, s)]
        self.blocks = weight_sources(data, dec, sections, [(old[name], N.weight_bytes(*shape), inv[i + 1]) for i, (name, shape)
                                                           in enumerate(zip(WEIGHTS, shapes))])

    def weight_blocks(self, qs, short, p):
        """The four weight blocks for the given quantization and weights, their channel records pointing at p."""
        h, w, s = self.shape
        return [fill_weights(self.blocks[i], q, cout, cin, self.old[WEIGHTS[i]], p[WEIGHTS[i]])
                for i, (q, (cin, cout, *_)) in enumerate(zip([short] + list(qs), convs(self.c, h, w, s)))]


def weight_sources(data, dec, sections, wanted):
    """The bytes of each weight block of a compiled blob, given as (on-chip address, size, invariant of the task reading
    it): the relocated source of the transfer to that address."""
    constant, _ = sections["buffer.Constant.0.constant"]
    out = []
    for addr, size, reader in wanted:
        found = [(section, index, v) for (section, index), v in dec.items()
                 if section.startswith("task.dma.") and v.get("dma_dst_addr.dma_dst") == T.CMX + addr
                 and v.get("dma_width_src.dma_width_src", v.get("dma_width.dma_width_src")) == size]
        if len(found) > 1:
            # the weights of two convs can have one size and, one after the other, one address: keep the transfer that
            # posts a barrier this conv waits for (a transfer may also post nothing, and then there is only the one)
            waited = reader["barriers_wait_mask_lo_.barriers_wait_mask_lo_"]
            found = [x for x in found if x[2].get("dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower", 0) & waited]
        hits = []
        for section, index, _ in found:
            o, nbytes = sections["rela.%s.symtab" % section]
            entries = (struct.unpack_from("<QQq", data, o + 24 * j) for j in range(nbytes // 24))
            hits += [addend for at, _, addend in entries if at == index * T.DMA_BYTES + 40]
        if len(hits) != 1:
            raise ValueError("template does not have exactly one transfer of the weights at 0x%x: %s" % (addr, hits))
        out.append(data[constant + hits[0]:constant + hits[0] + size])
    return out


def fill_weights(block, q, cout, cin, old, new):
    """A template's weight block with the channel records of `q` pointing at `new` and its weights; `old` is the address the
    template's records point at."""
    block = bytearray(block)
    mult, bias = I.channel_records(q, cout)
    for o in range(cout):
        word, mark = struct.unpack_from("<II", block, 16 * o)
        if not old <= word < old + len(block) or mark != 0xFFFFFF:
            raise ValueError("weight record %d is not as expected: 0x%x 0x%x" % (o, word, mark))
        struct.pack_into("<I", block, 16 * o, word - old + new)
        block[16 * o + 8:16 * o + 16] = mult[o].tobytes() + bias[o].tobytes()
    weights = np.asarray(q["weights"])
    k = weights.shape[-1]
    if weights.shape != (cout, cin, k, k) or weights.dtype != np.int8:
        raise ValueError("weights must be int8 %s, got %s %s" % ((cout, cin, k, k), weights.shape, weights.dtype))
    raw = (np.ascontiguousarray(weights.transpose(0, 2, 3, 1)).view(np.uint8) ^ 0x80).tobytes()
    block[256 * (cout // 16):256 * (cout // 16) + len(raw)] = raw
    return block


def _span(section):
    return section[0], section[0] + section[1]
