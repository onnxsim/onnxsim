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


def chunk(K, N_):
    """Output channels per task."""
    fits = [c for c in range(16, N_ + 1, 16) if N_ % c == 0 and N.weight_bytes(K, c, 1) <= CHUNK_BYTES]
    if not fits:
        raise ValueError("no chunk of %d output channels fits" % N_)
    return max(fits)


def check_shape(S, K, N_):
    if K % 16 or N_ % 16:
        raise ValueError("input and output sizes must be multiples of 16")
    view(S)


def values(S, K, c, p, post):
    """{(section, 0): fields} of a chunk's task. `p` holds on-chip addresses of "in", "out" and "w"."""
    x, y = view(S)
    one = T.dpu_values(K, c, 1, y, x, 1, dict(inp=p["in"], mid=p["in"], out=p["out"], w=p["w"]))
    inv = dict(one[(INV, 1)], **I.post_values(post[0], post[1], False)[(INV, 1)])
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
        post = (t["mpe_cfg.mpe_actbias"], t["ppe_cfg.ppe_g8_bias_c"])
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
        self.block = weight_pieces(data, dec, sections, self.old["w"], N.weight_bytes(self.K, self.c, 1))
        # the transfers: the input load follows the DPU FIFO write, the weights head list 1.0, the output ends list 0.1
        self.dmas = {"inp": ("task.dma.0.0", 5), "const": ("task.dma.1.0", 0)}
        out = [k for k in dec if k[0] == "task.dma.0.1"]
        self.dmas["output"] = ("task.dma.0.1", max(i for _, i in out))

    def weight_block(self, q, lo, hi, at):
        """The weight block of output channels lo..hi of `q` (weights [N, K, 1, 1]), its records pointing at `at`."""
        part = dict(q, weights=q["weights"][lo:hi], w_scale=q["w_scale"][lo:hi],
                    bias=None if q.get("bias") is None else q["bias"][lo:hi])
        return W.fill_weights(self.block, part, hi - lo, self.K, self.old["w"], at)
