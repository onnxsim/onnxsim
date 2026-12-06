"""DPU descriptors and weight blocks of an int8 transformer MLP block with its residual, for blob_sched.py.

Graph, on tokens [1, S, H] (uint8, any zero point): MatMul [H, F] + bias -> Quantize -> MatMul [F, H] + bias -> Quantize
-> Add(that, the block input) -> uint8 y (any zero point). No activation between the two (GELU is a SHAVE kernel in the
compiler's blob; a Relu would be a zero point, as in the conv blocks).

Tokens are already in the layout the DPU's convs use (channels innermost), so the compiler's blob has no copy task: each
linear layer is one 1x1 conv task over a view of x = 4, y = S / 4 positions, then the add, all three in a chain. The add views
the [S, H] buffer either as that same (4, S / 4, H) or flat as (x, y, 16) with x the largest divisor of S * H / 16 not above
its square root; which one the compiler picks is read off compiled blobs (add_view()), not derived from its source. Either view adds the
same elements.

The template is a compiler-made blob of one such block, of the same H and F, at any S that is a multiple of 4. Every field
rewritten is first computed for the template's own S, placement and quantization and must equal what the template holds.
"""
import math

import block_retarget as R
import chain_decode as C
import decode_dpu as D
import down_block as W
import int8_retarget as I
import nchain_retarget as N
import retarget_conv as T

INV, VAR = R.INV, R.VAR
TASKS = 3
WEIGHTS = ("w0", "w1")


def check_shape(S, H, F):
    if H % 16 or F % 16:
        raise ValueError("hidden and MLP sizes must be multiples of 16")
    if S % 4:
        raise ValueError("the number of tokens must be a multiple of 4")


def add_view(S, H):
    """(x, y, z) the compiler's add uses: the linear layers' view when S >= H and S is a multiple of 16, else flat. Read
    off compiled blobs at 50 (S, H) pairs; all agree."""
    if S >= H and S % 16 == 0:
        return 4, S // 4, H
    n = S * H // 16
    x = max(d for d in range(1, math.isqrt(n) + 1) if n % d == 0)
    return x, n // x, 16


def quantization(qs, out_scale, out_zp):
    """(zero points per linear layer as (input, output), the add's constants and output zero point)."""
    post = [(int(q["x_zp"]), int(q["y_zp"])) for q in qs]
    a = I.span(qs[1]["y_scale"], int(qs[1]["y_zp"]))
    b = I.span(qs[0]["x_scale"], int(qs[0]["x_zp"]))
    add = (int(qs[1]["y_zp"]), int(qs[0]["x_zp"])) + R.add_constants(a, b, I.span(out_scale, out_zp)) + (out_zp,)
    return post, add


def values(S, H, F, p, post, add):
    """{(section, task): {"register.field": value}} of the three tasks. `p` holds on-chip addresses of "in", "o0", "o1",
    "b" (the add's second operand), "o3", "w0" and "w1"."""
    out = {}
    for i, (cin, cout, source) in enumerate(((H, F, "in"), (F, H, "o0"))):
        place = dict(inp=p[source], mid=p[source], out=p["o%d" % i], w=p[WEIGHTS[i]])
        one = T.dpu_values(cin, cout, 1, S // 4, 4, 1, place)
        out[(INV, i)] = dict(one[(INV, 1)], **I.post_values(post[i][0], post[i][1], False)[(INV, 1)])
        out[(INV, i)].update({"odu_cfg.mode": 0, "odu_cfg.permutation": 0})
        out[(VAR, i)] = one[(VAR, 1)]
    az, bz, ea, eb, ppe, yz = add
    sx, sy, sz = add_view(S, H)
    a = p["o1"]
    tail = I.post_values(az, yz, False)[(INV, 1)]
    out[(INV, 2)] = {
        "tensor_size0.tensor_size_x": sx, "tensor_size0.tensor_size_y": sy, "tensor_size1.tensor_size_z": sz,
        "te_dim0.te_dim_y": sy - 1, "te_dim0.te_dim_z": sz - 1, "te_dim1.te_dim_x": sx - 1,
        "act_offset1.act_offset1": a, "act_offset2.act_offset2": a, "act_offset3.act_offset3": a,
        "tensor_start.tensor_start": a >> 4, "odu_ac_base.ac_base": p["o3"] >> 4, "odu_cfg.mode": 0,
        "odu_cfg.permutation": 0, "mpe_cfg.mpe_actbias": az, "mpe_cfg.mpe_wtbias": bz, "elop_scale.elop_scale_a": ea,
        "elop_scale.elop_scale_b": eb, "ppe_fp_scale.ppe_fp_scale": ppe, "ppe_cfg.ppe_g8_bias_c": yz,
        "ppe_scale_lclamp.ppe_fp_scale_lclamp": tail["ppe_scale_lclamp.ppe_fp_scale_lclamp"],
        "ppe_scale_hclamp.ppe_fp_scale_hclamp": tail["ppe_scale_hclamp.ppe_fp_scale_hclamp"]}
    out[(VAR, 2)] = {
        "workload_size0.workload_size_x": sx, "workload_size0.workload_size_y": sy, "workload_size1.workload_size_z": sz,
        "te_end0.te_end_y": sy - 1, "te_end0.te_end_z": sz - 1, "te_end1.te_end_x": sx - 1,
        "weight_size.weight_size": S * H, "weight_num.weight_num": sz, "weight_start.weight_start": p["b"] >> 4}
    return out


class Template:
    def __init__(self, path, layouts):
        data = open(path, "rb").read()
        dec = C.decode(path, layouts)
        sections = D.elf_sections(data)
        inv = [dec[k] for k in sorted((k for k in dec if k[0] == INV + ".0.0"), key=lambda k: k[1])]
        var = [dec[k] for k in sorted((k for k in dec if k[0] == VAR + ".0.0"), key=lambda k: k[1])]
        if len(inv) != TASKS or len(var) != TASKS:
            raise ValueError("template does not have the three tasks of an unsplit MLP block")
        if any(not v["kernel_pad_cfg.wt_dense"] or v["kernel_pad_cfg.kernel_x"] != 1 for v in inv[:2]):
            raise ValueError("template linear layers are not 1x1 with uncompressed weights")
        H, F = inv[0]["tensor_size1.tensor_size_z"], inv[0]["te_dim0.te_dim_z"] + 1
        x, y = inv[0]["tensor_size0.tensor_size_x"], inv[0]["tensor_size0.tensor_size_y"]
        if x != 4 or inv[1]["te_dim0.te_dim_z"] + 1 != H:
            raise ValueError("template is not an MLP block on a view of 4 x S / 4 tokens")
        S = 4 * y
        check_shape(S, H, F)
        self.S, self.H, self.F = S, H, F
        old = {"in": inv[0]["act_offset0.act_offset0"], "o0": inv[0]["odu_ac_base.ac_base"] << 4,
               "o1": inv[1]["odu_ac_base.ac_base"] << 4, "o3": inv[2]["odu_ac_base.ac_base"] << 4,
               "b": var[2]["weight_start.weight_start"] << 4, "w0": var[0]["weight_start.weight_start"],
               "w1": var[1]["weight_start.weight_start"]}
        self.old = old
        post = [(inv[i]["mpe_cfg.mpe_actbias"], inv[i]["ppe_cfg.ppe_g8_bias_c"]) for i in range(2)]
        a = inv[2]
        add = (a["mpe_cfg.mpe_actbias"], a["mpe_cfg.mpe_wtbias"], a["elop_scale.elop_scale_a"], a["elop_scale.elop_scale_b"],
               a["ppe_fp_scale.ppe_fp_scale"], a["ppe_cfg.ppe_g8_bias_c"])
        for (section, task), fields in values(S, H, F, old, post, add).items():
            have = (inv if section == INV else var)[task]
            for key, value in fields.items():
                if have[key] != value:
                    raise ValueError("template does not follow the rule for %s %d %s: holds 0x%x, rule gives 0x%x" % (
                        section, task, key, have[key], value))
        start, size = sections[INV + ".0.0"]
        self.inv = data[start:start + size]
        start, size = sections[VAR + ".0.0"]
        self.var = data[start:start + size]
        self.blocks = W.weight_sources(data, dec, sections, [(old["w0"], N.weight_bytes(H, F, 1), inv[0]),
                                                             (old["w1"], N.weight_bytes(F, H, 1), inv[1])])

    def weight_blocks(self, qs, p):
        return [W.fill_weights(self.blocks[i], q, cout, cin, self.old[WEIGHTS[i]], p[WEIGHTS[i]])
                for i, (q, cin, cout) in enumerate(((qs[0], self.H, self.F), (qs[1], self.F, self.H)))]
