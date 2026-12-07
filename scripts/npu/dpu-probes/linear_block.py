"""DPU descriptors and weight blocks of an int8 linear layer on a few tokens whose weights do not fit on chip, for
blob_sched.linear().

Graph: uint8 x [1, S, K] (any zero point) -> MatMul [K, N] (int8, per output channel) + bias -> uint8 y [1, S, N].

The compiler streams such a layer (compiled blobs of 1 to 32 tokens, K 512 to 3072, N up to 10240): one 1x1 conv task per
chunk of c output channels, all reading the same input, the chunk's weights double-buffered on chip (chunk i's load waits
for task i - 2), each chunk's output written straight to its columns of the network output by its own transfer (rows of c
bytes, a stride of N). c is the largest multiple of 16 dividing N whose weight block stays under CHUNK_BYTES (fitted to
those blobs; chunk()). The view is x = min(4, S / 4) (1 below 4 tokens), y = S / x, z = K.

The template is a compiler-made blob of the layer with N = c, which is one task: its descriptors give the conv task, its
transfers the bit patterns of the loads and the output. Every field rewritten is first computed for the template's own
shape and quantization and must equal what the template holds.
"""
import struct

import numpy as np

import block_retarget as R
import chain_decode as C
import decode_dpu as D
import down_block as W
import int8_retarget as I
import nchain_retarget as N
import retarget_conv as T

INV, VAR = R.INV, R.VAR
INV_BYTES, VAR_BYTES = 352, 224
CHUNK_BYTES = 620000  # a chunk's weight block: 589 KB was taken, 659 KB was not


def view(S):
    """(x, y) the linear task sees S tokens as."""
    if S < 4:
        return 1, S
    x = min(4, S // 4)
    if S % x:
        raise ValueError("%d tokens: no view" % S)
    return x, S // x


def block_bytes(K, c, int4=False):
    """A chunk's weight block: 16-byte records, then the weights (int4: two a byte)."""
    return 16 * c + K * c // 2 if int4 else N.weight_bytes(K, c, 1)


def chunk(K, N_, int4=False):
    """Output channels per task. int4 blocks are half the size, so their chunks are about twice the int8 ones (the
    compiler's own one-chunk int4 templates: 320 x 2560 and 320 x 3072, 497 KB, one task; 640 x 2560, 829 KB, two)."""
    fits = [c for c in range(16, N_ + 1, 16) if N_ % c == 0 and block_bytes(K, c, int4) <= CHUNK_BYTES]
    if not fits:
        raise ValueError("no chunk of %d output channels fits" % N_)
    return max(fits)


def check_shape(S, K, N_):
    if K % 16 or N_ % 16:
        raise ValueError("input and output sizes must be multiples of 16")
    view(S)


def values(S, K, c, p, post):
    """{(section, 0): fields} of a chunk's task. `p` holds on-chip addresses of "in", "out" and "w"; `post` the input and
    output zero points of a uint8 layer, or None for fp16 activations (whose output fields the template keeps)."""
    x, y = view(S)
    one = T.dpu_values(K, c, 1, y, x, 1, dict(inp=p["in"], mid=p["in"], out=p["out"], w=p["w"]))
    inv = dict(one[(INV, 1)], **(I.post_values(post[0], post[1], False)[(INV, 1)] if post is not None else {}))
    inv.update({"odu_cfg.mode": 0, "odu_cfg.permutation": 0})
    return {(INV, 0): inv, (VAR, 0): one[(VAR, 1)]}


def weight_pieces(data, dec, sections, addr, size):
    """The bytes of the weight block at on-chip `addr`: a template of one chunk loads it in pieces, one per DMA list."""
    constant, _ = sections["buffer.Constant.0.constant"]
    pieces = []
    for (section, index), v in dec.items():
        dst = v.get("dma_dst_addr.dma_dst", 0) - T.CMX
        if section.startswith("task.dma.") and addr <= dst < addr + size:
            o, nbytes = sections["rela.%s.symtab" % section]
            entries = (struct.unpack_from("<QQq", data, o + 24 * j) for j in range(nbytes // 24))
            source = [addend for at, _, addend in entries if at == index * T.DMA_BYTES + 40]
            pieces.append((dst, v.get("dma_width_src.dma_width_src", v.get("dma_width.dma_width_src")), source))
    pieces.sort()
    at, block = addr, bytearray()
    for dst, length, source in pieces:
        if dst != at or len(source) != 1:
            raise ValueError("the template's weight transfers do not cover 0x%x..0x%x in order: %s" % (addr, addr + size, pieces))
        block += data[constant + source[0]:constant + source[0] + length]
        at += length
    if at != addr + size:
        raise ValueError("the template's weight transfers cover 0x%x of 0x%x bytes" % (at - addr, size))
    return bytes(block)


class Template:
    def __init__(self, path, layouts):
        data = open(path, "rb").read()
        dec = C.decode(path, layouts)
        sections = D.elf_sections(data)
        inv = [dec[k] for k in sorted((k for k in dec if k[0] == INV + ".0.0"), key=lambda k: k[1])]
        var = [dec[k] for k in sorted((k for k in dec if k[0] == VAR + ".0.0"), key=lambda k: k[1])]
        # the compiler may split even a template of one chunk into equal tasks (2048 -> 256 into two of 128): take the first
        if len(inv) != len(var) or len({v["te_dim0.te_dim_z"] for v in inv}) != 1:
            raise ValueError("template is not a linear layer in equal tasks")
        t = inv[0]
        if not t["kernel_pad_cfg.wt_dense"] or t["kernel_pad_cfg.kernel_x"] != 1:
            raise ValueError("template is not 1x1 with uncompressed weights")
        self.K, self.c = t["tensor_size1.tensor_size_z"], t["te_dim0.te_dim_z"] + 1
        self.N = self.c * len(inv)  # the template graph's output size
        self.S = t["tensor_size0.tensor_size_x"] * t["tensor_size0.tensor_size_y"]
        check_shape(self.S, self.K, self.c)
        self.old = {"in": t["act_offset0.act_offset0"], "out": t["odu_ac_base.ac_base"] << 4,
                    "w": var[0]["weight_start.weight_start"]}
        # fp16 activations and output (odu dtype 4) with int8 weights, as the compiler builds PLaMo's layers: no zero
        # points, the weight records' multiplier is the weight scale, and the weights are stored as they are (uint8
        # layers store them offset by 0x80)
        self.fp16 = t["odu_cfg.dtype"] == 4
        self.e = 2 if self.fp16 else 1  # bytes an activation
        post = None if self.fp16 else (t["mpe_cfg.mpe_actbias"], t["ppe_cfg.ppe_g8_bias_c"])
        for (section, _), fields in values(self.S, self.K, self.c, self.old, post).items():
            have = inv[0] if section == INV else var[0]
            for key, value in fields.items():
                if have[key] != value:
                    raise ValueError("template does not follow the rule for %s %s: holds 0x%x, rule gives 0x%x" % (
                        section, key, have[key], value))
        start, _ = sections[INV + ".0.0"]
        self.inv = data[start:start + INV_BYTES]  # the first task
        start, _ = sections[VAR + ".0.0"]
        self.var = data[start:start + VAR_BYTES]
        # int4 weights (the compiler's DequantizeLinear of an INT4 initializer, per column): a palette (wt_plt_cfg 3) of
        # the 16 fp16 values 0, 1 .. 7, -8 .. -1 in the task's own fields, the weights 4-bit indices into it, two a byte
        self.int4 = t["kernel_pad_cfg.wt_plt_cfg"] == 3
        self.wbytes = block_bytes(self.K, self.c, self.int4)
        self.block = weight_pieces(data, dec, sections, self.old["w"], self.wbytes)
        # the transfers, by what they move: the input load (from the graph's input), a weight load (to the task's
        # weights) and the output (to the graph's output); in a blob of the DPU task alone the input follows the DPU FIFO
        # write, the weights head list 1.0 and the output ends list 0.1
        def io(table, at):
            for name in ("task.dma.0.0", "task.dma.1.0", "task.dma.0.1", "task.dma.1.1"):
                o = sections.get("rela.%s.%s" % (name, table))
                if o:
                    for j in range(o[1] // 24):
                        r = struct.unpack_from("<Q", data, o[0] + 24 * j)[0]
                        if r % T.DMA_BYTES == at:
                            return name, r // T.DMA_BYTES
            raise ValueError("the template has no transfer of the graph's %s" % table)
        weights = sorted(k for k, v in dec.items() if k[0].startswith("task.dma.")
                         and v.get("dma_dst_addr.dma_dst", 0) - T.CMX == self.old["w"])
        self.dmas = {"inp": io("symtab.io.NetworkInput", 40), "const": weights[0], "output": io("symtab.io.NetworkOutput", 48)}

    def weight_block(self, q, lo, hi, at):
        """The weight block of output channels lo..hi of `q` (weights [N, K, 1, 1]), its records pointing at `at`."""
        part = dict(q, weights=q["weights"][lo:hi], w_scale=q["w_scale"][lo:hi],
                    bias=None if q.get("bias") is None else q["bias"][lo:hi])
        if not self.fp16:
            return W.fill_weights(self.block, part, hi - lo, self.K, self.old["w"], at)
        block, cout, old = bytearray(self.block), hi - lo, self.old["w"]
        bias = np.zeros(cout, np.float32) if part["bias"] is None else np.asarray(part["bias"], np.float32)
        for o in range(cout):
            word = struct.unpack_from("<I", block, 16 * o)[0]
            if not old <= word < old + len(block):
                raise ValueError("weight record %d does not point into its block: 0x%x" % (o, word))
            struct.pack_into("<I", block, 16 * o, word - old + at)
            block[16 * o + 8:16 * o + 16] = np.float32(part["w_scale"][o]).tobytes() + bias[o].tobytes()
        codes = np.ascontiguousarray(np.asarray(part["weights"]).reshape(cout, self.K)).astype(np.int8)
        if self.int4:
            if codes.min() < -8 or codes.max() > 7:
                raise ValueError("int4 weights must lie in -8 .. 7")
            flat = codes.reshape(-1)
            raw = ((flat[0::2] & 15) | ((flat[1::2] & 15) << 4)).astype(np.uint8).tobytes()  # the first in the low half
        else:
            raw = codes.tobytes()
        block[256 * (cout // 16):256 * (cout // 16) + len(raw)] = raw
        return bytes(block)


# K split: a layer of more than MAX_K inputs (PLaMo 3's down projection, 10240 -> 2560), which the compiler cuts
# along K (probed: 8192 whole; 8704, 9216, 10240, 12288 in two; 20480 in three). Read from its blobs of [4, 10240] x [10240, c] (c = 80, 160, 2560): each chunk of c
# output channels is two 1x1 conv tasks, one per half of K, whose outputs are fp16 partial sums (odu dtype 4, no output
# quantization) written into a partial tensor of all N channels (te_dim_z = N - 1, the chunk at its offset); one
# elementwise task then adds the two partial tensors and quantizes to uint8 (ppe_fp_scale 1 / y, bias y_zp). The input is
# loaded as two half tensors [S, K / 2], one after the other. In the partial tasks' weight records the multiplier is
# x_scale * w_scale and the bias (in accumulator units, as fp32) is on the second half only; the 8.3 compiler rounds about
# one in eight of them one ulp otherwise (as for a conv before an Add, see RESEARCH.md).
HALVES = 2


MAX_K = 8192  # the most input channels the compiler gives one task: 8192 stays whole, 8704 to 16384 go in two parts


def split_chunk(K, N_):
    """Output channels per task when the compiler cuts K in two (K over MAX_K), or None when it does not."""
    if K <= MAX_K:
        return None
    if K > HALVES * MAX_K or K % (16 * HALVES):
        raise ValueError("K = %d: only a cut in two halves of at most %d (multiples of 16) is done" % (K, MAX_K))
    fits = [c for c in range(16, N_ + 1, 16) if N_ % c == 0 and N.weight_bytes(K // HALVES, c, 1) <= CHUNK_BYTES]
    if not fits:
        raise ValueError("no chunk of %d output channels fits even with K split in two" % N_)
    return max(fits)


def partial_records(q, lo, hi, last):
    """(multiplier, bias) fp32 per channel of a partial-sum task: x_scale * w_scale, and the bias on the last half."""
    mult = np.float32(float(np.float32(q["x_scale"])) * np.asarray(q["w_scale"][lo:hi], np.float32).astype(np.float64))
    bias = np.zeros(hi - lo, np.float32)
    if last and q.get("bias") is not None:
        bias = np.asarray(q["bias"][lo:hi]).astype(np.float32)
    return mult, bias


VIEW_KEYS = {INV: ("tensor_size0.tensor_size_x", "tensor_size0.tensor_size_y", "te_dim0.te_dim_y", "te_dim1.te_dim_x"),
             VAR: ("te_end0.te_end_y", "te_end1.te_end_x", "workload_size0.workload_size_x", "workload_size0.workload_size_y")}


def view_values(S):
    """{section: fields} of the token view (x, y) of S tokens, as retarget_conv gives a 1x1 task of that size."""
    x, y = view(S)
    one = T.dpu_values(16, 16, 1, y, x, 1, dict(inp=0, mid=0, out=0, w=0))
    return {sec: {k: one[(sec, 1)][k] for k in keys} for sec, keys in VIEW_KEYS.items()}


def add_values(S, N_, p, y_scale, y_zp):
    """{(section, 0): fields} of the elementwise task adding the partial tensors p["p0"] and p["p1"] into p["out"]."""
    zp = int(y_zp)
    hi, lo = np.float32(255 - zp), np.float32(-zp)
    as_bits = lambda f: int(np.float32(f).view(np.uint32))  # noqa: E731
    inv = {"act_offset1.act_offset1": p["p1"], "act_offset2.act_offset2": p["p1"], "act_offset3.act_offset3": p["p1"],
           "tensor_start.tensor_start": p["p1"] >> 4, "odu_ac_base.ac_base": p["out"] >> 4,
           "te_dim0.te_dim_z": N_ - 1, "tensor_size1.tensor_size_z": N_,
           "ppe_cfg.ppe_g8_bias_c": zp, "ppe_fp_scale.ppe_fp_scale": as_bits(1.0 / I.span(y_scale, zp)),
           "ppe_scale_hclamp.ppe_fp_scale_hclamp": as_bits(hi), "ppe_scale_hclamp.ppe_int_scale_hclamp": as_bits(hi),
           "ppe_scale_lclamp.ppe_fp_scale_lclamp": as_bits(lo), "ppe_scale_lclamp.ppe_int_scale_lclamp": as_bits(lo)}
    var = {"te_end0.te_end_z": N_ - 1, "weight_num.weight_num": N_, "weight_size.weight_size": S * N_,
           "weight_start.weight_start": p["p0"] >> 4, "workload_size1.workload_size_z": N_}
    v = view_values(S)
    return {(INV, 0): dict(inv, **v[INV]), (VAR, 0): dict(var, **v[VAR])}


def partial_values(S, N_, p, x_zp):
    """{(section, 0): fields} of a partial-sum task reading p["in"], writing at p["out"] in a partial tensor of N channels."""
    inv = {"act_offset0.act_offset0": p["in"], "act_offset1.act_offset1": p["in"], "act_offset2.act_offset2": p["in"],
           "act_offset3.act_offset3": p["in"], "odu_ac_base.ac_base": p["out"] >> 4, "te_dim0.te_dim_z": N_ - 1,
           "mpe_cfg.mpe_actbias": int(x_zp)}
    v = view_values(S)
    return {(INV, 0): dict(inv, **v[INV]), (VAR, 0): dict({"weight_start.weight_start": p["w"]}, **v[VAR])}


class SplitTemplate:
    """A compiler blob of [S, K] x [K, c] cut along K: tasks half 0, half 1, add."""

    def __init__(self, path, layouts):
        data = open(path, "rb").read()
        dec = C.decode(path, layouts)
        sections = D.elf_sections(data)
        inv = [dec[k] for k in sorted((k for k in dec if k[0] == INV + ".0.0"), key=lambda k: k[1])]
        var = [dec[k] for k in sorted((k for k in dec if k[0] == VAR + ".0.0"), key=lambda k: k[1])]
        if len(inv) != HALVES + 1 or [t["elops_wload.elop_wload"] for t in inv] != [0] * HALVES + [1]:
            raise ValueError("template is not two partial tasks and an add")
        t = inv[0]
        self.Kh, self.c = t["tensor_size1.tensor_size_z"], t["te_dim0.te_dim_z"] + 1
        self.K = HALVES * self.Kh
        self.S = t["tensor_size0.tensor_size_x"] * t["tensor_size0.tensor_size_y"]
        self.old = {"in": [x["act_offset0.act_offset0"] for x in inv[:HALVES]],
                    "out": [x["odu_ac_base.ac_base"] << 4 for x in inv[:HALVES]],
                    "w": [v["weight_start.weight_start"] for v in var[:HALVES]],
                    "p1": inv[HALVES]["tensor_start.tensor_start"] << 4, "p0": var[HALVES]["weight_start.weight_start"] << 4,
                    "add_out": inv[HALVES]["odu_ac_base.ac_base"] << 4}
        # each partial task writes its chunk at the start of its own partial tensor in the template
        for h in range(HALVES):
            have = {**inv[h], **var[h]}
            want = partial_values(self.S, self.c, {"in": self.old["in"][h], "out": self.old["out"][h], "w": self.old["w"][h]},
                                  t["mpe_cfg.mpe_actbias"])
            for fields in want.values():
                for key, value in fields.items():
                    if have[key] != value:
                        raise ValueError("partial task %d does not follow the rule for %s: 0x%x, rule 0x%x" % (h, key, have[key], value))
        if self.old["out"] != [self.old["p0"], self.old["p1"]]:
            raise ValueError("the add does not read the partial tasks' outputs")
        a = inv[HALVES]
        y_zp = a["ppe_cfg.ppe_g8_bias_c"]
        self.add_ok = a, var[HALVES], y_zp
        starts = [sections[s][0] for s in (INV + ".0.0", VAR + ".0.0")]
        self.inv = [data[starts[0] + INV_BYTES * i:starts[0] + INV_BYTES * (i + 1)] for i in range(HALVES + 1)]
        self.var = [data[starts[1] + VAR_BYTES * i:starts[1] + VAR_BYTES * (i + 1)] for i in range(HALVES + 1)]
        size = N.weight_bytes(self.Kh, self.c, 1)
        self.blocks = [weight_pieces(data, dec, sections, w, size) for w in self.old["w"]]
        # transfers: after the DPU FIFO write, one input load per half; the weights head list 1.0; the output ends list 0.1
        doorbell = next(k for k in sorted(dec) if k[0] == "task.dma.0.0" and dec[k]["dma_dst_addr.dma_dst"] == 0x2F000000)
        self.dmas = {"inp%d" % h: ("task.dma.0.0", doorbell[1] + 1 + h) for h in range(HALVES)}
        self.dmas.update({"const": ("task.dma.1.0", 0), "output": ("task.dma.0.1", 0)})
        self.in_rows = [dec[self.dmas["inp%d" % h]] for h in range(HALVES)]

    def check_add(self, y_scale):
        """The template's add follows add_values() for its own shape (y_scale is the template's)."""
        a, v, y_zp = self.add_ok
        want = add_values(self.S, self.c, {"p0": self.old["p0"], "p1": self.old["p1"], "out": self.old["add_out"]}, y_scale, y_zp)
        have = {**a, **v}
        return ["%s 0x%x!=0x%x" % (k, have[k], val) for fields in want.values() for k, val in fields.items() if have[k] != val]

    def weight_block(self, q, half, lo, hi, at):
        """The partial task's weight block of output channels lo..hi over K half `half`, records pointing at `at`."""
        block = bytearray(self.blocks[half])
        cout = hi - lo
        if cout != self.c:
            raise ValueError("chunks must be the template's %d channels" % self.c)
        old = self.old["w"][half]
        mult, bias = partial_records(q, lo, hi, half == HALVES - 1)
        for o in range(cout):
            word = struct.unpack_from("<I", block, 16 * o)[0]
            if not old <= word < old + len(block):
                raise ValueError("weight record %d does not point into its block: 0x%x" % (o, word))
            struct.pack_into("<I", block, 16 * o, word - old + at)  # the next word (the template's) is kept
            block[16 * o + 8:16 * o + 16] = mult[o].tobytes() + bias[o].tobytes()
        w = np.asarray(q["weights"][lo:hi, half * self.Kh:(half + 1) * self.Kh]).reshape(cout, self.Kh)
        raw = (np.ascontiguousarray(w).astype(np.int8).view(np.uint8) ^ 0x80).tobytes()
        block[256 * (cout // 16):256 * (cout // 16) + len(raw)] = raw
        return bytes(block)
