"""Fuse block-quantized int4 ``DequantizeLinear`` + ``MatMul`` into ``com.microsoft::MatMulNBits``, keeping the codes.

``quantize_weight_only_matmul_nbits`` and ``quark_matmul_nbits`` quantize a float weight. This pass is for a model whose
weights are already int4: an exporter (or another quantizer) wrote them as opset 21's ``INT4``/``UINT4`` initializers behind a
blocked ``DequantizeLinear``. It repacks the same codes, scales and zero points into the single op a code generator or ONNX
Runtime consumes, so the fused graph computes with exactly the weights the original dequantizes to. Nothing is re-quantized.

Matched, in the main graph (control-flow subgraphs are left alone):

- ``Y = MatMul(A, DequantizeLinear(W, s[, z], axis=0, block_size=B))`` with ``W`` a constant ``[K, N]`` initializer;
- ``Y = MatMul(A, Transpose(DequantizeLinear(W, s[, z], axis=1, block_size=B), perm=[1, 0]))`` with ``W`` ``[N, K]``,
  which is ``MatMulNBits``' own definition (dequantize, transpose, matmul).

``W`` and ``z`` are ``INT4`` or ``UINT4``, ``s`` a constant ``[ceil(K / B), N]`` (``[N, ceil(K / B)]`` for the transposed
form) of the activation's float type, and ``B`` a power of two of at least 16 (``MatMulNBits``' constraint). Anything else
is left as it is. ``A`` may have any rank; ``MatMulNBits`` multiplies its last dimension like ``MatMul``.

Emitted, as ``MatMulNBits(A, <W>_nbits, <W>_nbits_scales[, <W>_nbits_zp], K, N, bits=4, block_size=B)``:

- codes ``uint8 [N, ceil(K / B), B / 2]``: column ``n``'s ``K`` values along the blocks, even ``k`` in the low nibble. An
  ``INT4`` code ``q`` becomes ``q + 8`` and its zero point ``z + 8``, so ``(q - z) * s`` is unchanged. The ragged last
  block is padded with its zero point (it dequantizes to 0; ``MatMulNBits`` ignores the padding anyway);
- scales ``[N * ceil(K / B)]``, column major (``s.T`` flattened);
- zero points ``uint8 [N * ceil(ceil(K / B) / 2)]``, two blocks per byte with the even block in the low nibble. Omitted
  when every zero point is 8, ``MatMulNBits``' default (an ``INT4`` weight without zero points).

A weight shared by several ``MatMul`` nodes is packed once. The ``DequantizeLinear`` / ``Transpose`` nodes and the
initializers they leave unused are removed. ``com.microsoft`` opset 1 is added to the model's imports when missing.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnxsim._onnx_compat import INT4, UINT4

__all__ = ["fuse_dequantize_matmul_nbits", "pack_matmul_nbits", "unpack_matmul_nbits"]

_INT4_TYPES = (
    INT4,
    UINT4,
)  # onnxsim._onnx_compat's: an older onnx has no TensorProto.INT4
_FLOAT_TYPES = (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16)


def _attr(node: onnx.NodeProto, name: str, default):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def pack_matmul_nbits(
    codes_nk: np.ndarray, zp_nb: np.ndarray, block: int
) -> tuple[np.ndarray, np.ndarray]:
    """``codes_nk`` ``[N, K]`` and ``zp_nb`` ``[N, ceil(K / block)]``, both unsigned 4-bit values in ``[0, 15]``: the
    ``MatMulNBits`` codes ``uint8 [N, blocks, block / 2]`` and packed zero points ``uint8 [N * ceil(blocks / 2)]``."""
    n, k = codes_nk.shape
    nb = -(-k // block)
    padded = np.repeat(
        zp_nb.astype(np.uint8), block, axis=1
    )  # the padding of the last block is its zero point
    padded[:, :k] = codes_nk
    blocks = padded.reshape(n, nb, block // 2, 2)
    q = (blocks[..., 0] | (blocks[..., 1] << 4)).astype(np.uint8)
    zp = np.full((n, 2 * (-(-nb // 2))), 8, np.uint8)
    zp[:, :nb] = zp_nb
    zpp = (zp[:, 0::2] | (zp[:, 1::2] << 4)).astype(np.uint8).reshape(-1)
    return q, zpp


def unpack_matmul_nbits(
    q: np.ndarray, scales: np.ndarray, zp: np.ndarray | None, k: int
) -> np.ndarray:
    """The ``[K, N]`` float32 weight ``MatMulNBits(q, scales, zp)`` multiplies by (its documented semantics)."""
    n, nb, half = q.shape
    block = 2 * half
    codes = np.stack([q & 15, q >> 4], axis=-1).reshape(n, nb * block).astype(np.int32)
    if zp is None:
        z = np.full((n, nb), 8, np.int32)
    else:
        zz = zp.reshape(n, -1)
        z = (
            np.stack([zz & 15, zz >> 4], axis=-1)
            .reshape(n, -1)[:, :nb]
            .astype(np.int32)
        )
    s = np.asarray(scales, np.float32).reshape(n, nb)
    w = (codes - np.repeat(z, block, axis=1)).astype(np.float32) * np.repeat(
        s, block, axis=1
    )
    return w[:, :k].T


def fuse_dequantize_matmul_nbits(model: onnx.ModelProto) -> onnx.ModelProto:
    """A copy of ``model`` with each matched int4 ``DequantizeLinear`` + ``MatMul`` replaced by ``MatMulNBits`` (see the
    module docstring for what matches and what is emitted)."""
    model = onnx.ModelProto.FromString(model.SerializeToString())
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    producer = {o: n for n in g.node for o in n.output}

    def const(name: str) -> onnx.TensorProto | None:
        return inits.get(name)

    def weight(name: str):
        """(W [K, N] and zp [nb, N] as unsigned 4-bit values, scales [nb, N], block, W's name, key) for a matched weight."""
        t = producer.get(name)
        transposed = False
        if (
            t is not None
            and t.op_type == "Transpose"
            and list(_attr(t, "perm", [])) == [1, 0]
        ):
            transposed, t = True, producer.get(t.input[0])
        if (
            t is None
            or t.op_type != "DequantizeLinear"
            or t.domain not in ("", "ai.onnx")
        ):
            return None
        w, s = const(t.input[0]), const(t.input[1])
        z = const(t.input[2]) if len(t.input) > 2 and t.input[2] else None
        if w is None or s is None or (len(t.input) > 2 and t.input[2] and z is None):
            return None
        if (
            w.data_type not in _INT4_TYPES
            or s.data_type not in _FLOAT_TYPES
            or len(w.dims) != 2
            or len(s.dims) != 2
        ):
            return None
        if z is not None and z.data_type != w.data_type:
            return None
        block = int(_attr(t, "block_size", 0))
        axis = int(_attr(t, "axis", 1))
        axis = axis + 2 if axis < 0 else axis
        if block < 16 or block & (block - 1) or axis != (1 if transposed else 0):
            return None
        wv = numpy_helper.to_array(w).astype(np.int32)
        sv = numpy_helper.to_array(s)
        zv = (
            numpy_helper.to_array(z).astype(np.int32)
            if z is not None
            else np.zeros(sv.shape, np.int32)
        )
        if transposed:  # [N, K] blocked along K -> [K, N] blocked along rows
            wv, sv, zv = wv.T, sv.T, zv.T
        k, n = wv.shape
        nb = -(-k // block)
        if sv.shape != (nb, n) or zv.shape != (nb, n):
            return None
        if w.data_type == INT4:
            wv, zv = wv + 8, zv + 8
        return wv, zv, sv, block, t.input[0], (t.output[0], transposed)

    packed: dict = {}
    used_ms = False
    new_nodes: list[onnx.NodeProto] = []
    for node in g.node:
        m = (
            weight(node.input[1])
            if node.op_type == "MatMul" and node.domain in ("", "ai.onnx")
            else None
        )
        if m is None:
            new_nodes.append(node)
            continue
        wv, zv, sv, block, wname, key = m
        k, n = wv.shape
        if key not in packed:
            base = f"{wname}_nbits"
            q, zpp = pack_matmul_nbits(
                wv.T.astype(np.uint8), zv.T.astype(np.uint8), block
            )
            names = [f"{base}", f"{base}_scales"]
            g.initializer.append(numpy_helper.from_array(q, names[0]))
            sc = numpy_helper.from_array(
                np.ascontiguousarray(sv.T).reshape(-1), names[1]
            )
            g.initializer.append(sc)
            if (zv != 8).any():
                names.append(f"{base}_zp")
                g.initializer.append(numpy_helper.from_array(zpp, names[2]))
            packed[key] = names
        new_nodes.append(
            helper.make_node(
                "MatMulNBits",
                [node.input[0], *packed[key]],
                list(node.output),
                name=node.name or None,
                domain="com.microsoft",
                K=k,
                N=n,
                bits=4,
                block_size=block,
            )
        )
        used_ms = True
    if not used_ms:
        return model
    del g.node[:]
    g.node.extend(new_nodes)

    # drop the DequantizeLinear / Transpose nodes and the initializers nothing reads any more
    while True:
        read = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        for n in g.node:
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    read |= {i for sn in a.g.node for i in sn.input}
                elif a.type == onnx.AttributeProto.GRAPHS:
                    read |= {i for sg in a.graphs for sn in sg.node for i in sn.input}
        dead = [
            n
            for n in g.node
            if n.op_type in ("DequantizeLinear", "Transpose")
            and not any(o in read for o in n.output)
        ]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    read = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    keep = [t for t in g.initializer if t.name in read]
    if len(keep) != len(g.initializer):
        del g.initializer[:]
        g.initializer.extend(keep)
    defined = (
        {t.name for t in g.initializer}
        | {o for n in g.node for o in n.output}
        | {i.name for i in g.input}
    )
    vi = [v for v in g.value_info if v.name in defined]
    del g.value_info[:]
    g.value_info.extend(vi)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return model
