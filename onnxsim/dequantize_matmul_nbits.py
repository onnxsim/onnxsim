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

from onnxsim.passes import run_model_pass

__all__ = ["fuse_dequantize_matmul_nbits", "pack_matmul_nbits", "unpack_matmul_nbits"]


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
    module docstring for what matches and what is emitted).

    Implemented in C++ (``FuseDequantizeMatMulNBits`` in ``onnxsim/ported_passes.cpp``) and registered as the
    ``fuse_dequantize_matmul_nbits`` pass, so the C, Rust and WebAssembly bindings reach the same code through
    ``run_pass``. :func:`pack_matmul_nbits` / :func:`unpack_matmul_nbits` above document (and test) the layout it emits."""
    return run_model_pass("fuse_dequantize_matmul_nbits", model)[0]
