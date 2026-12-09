"""Hadamard rotation matrices, matching AMD Quark's R1 rotation matrix.

Quark builds the Quarot R1 matrix from ``scipy.linalg.hadamard`` (the Sylvester
construction) when the hidden size is a power of two, and otherwise from a
table of known Hadamard matrices of order 12, 20, 28, 36, 40, 52, 60, 108, 140,
156 and 172 (the "Sloane" library): for a size ``n = K * 2**j`` it takes the
*largest* tabulated ``K`` that divides ``n`` with a power-of-two quotient, and
the rotation is ``kron(H_K, H_{2**j}) / sqrt(n)``. Any other size has no
Hadamard matrix there, and Quark raises ``Could not find an Hadamard matrix for
the size n=...``.

The tabulated matrices are specific +-1 matrices (Paley / Williamson / Sloane
constructions, each with its own row/column ordering and signs), so matching
Quark bit-for-bit needs those exact matrices. They live in onnxsim's C++ core
(``onnxsim/ported_quark_rotation.cpp``, bit-packed tables checked against
Quark's own matrices), together with the size selection, the Kronecker
product and the normalization, registered as the ``hadamard_rotation`` pass
so the C, Rust and WebAssembly bindings reach them through ``run_pass``; the
functions here delegate to it.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from onnx import numpy_helper

from onnxsim.passes import run_model_pass

# Tried largest first, like Quark (which picks the first match in this order).
KNOWN_SIZES: Tuple[int, ...] = (172, 156, 140, 108, 60, 52, 40, 36, 28, 20, 12)


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _hadamard(n: int, part: str, **options) -> Tuple[Optional[np.ndarray], int]:
    """Run the ``hadamard_rotation`` pass: ``(matrix or None, K)``."""
    model, info = run_model_pass("hadamard_rotation", n=int(n), part=part, **options)
    inits = model.graph.initializer
    return (np.array(numpy_helper.to_array(inits[0])) if inits else None), info["k"]


def sylvester_hadamard(n: int) -> np.ndarray:
    """The Sylvester Hadamard matrix of power-of-two order ``n`` (+-1, float64)."""
    if not is_pow2(n):
        raise ValueError(f"sylvester_hadamard needs a power of two, got {n}")
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


@lru_cache(maxsize=None)
def _order(n: int) -> int:
    """K for size ``n`` (1 for a power of two); raises like Quark."""
    return _hadamard(n, "none")[1]


@lru_cache(maxsize=None)
def _tabulated(k: int) -> np.ndarray:
    h = _hadamard(k, "factor")[0]
    assert h is not None
    h.setflags(write=False)
    return h


def hadamard_factor(n: int) -> Tuple[np.ndarray, int]:
    """``(H_K, K)`` for size ``n``: ``K == 1`` and the Sylvester matrix for a
    power of two, else the tabulated matrix of the largest ``K`` dividing ``n``
    with a power-of-two quotient. Raises like Quark when there is none."""
    k = _order(n)
    if k == 1:
        return sylvester_hadamard(n), 1
    return _tabulated(k), k


def supports(n: int) -> bool:
    """Whether Quark (and so :func:`hadamard_matrix`) supports size ``n``."""
    try:
        _order(n)
    except ValueError:
        return False
    return True


def hadamard_matrix(n: int) -> np.ndarray:
    """The un-normalized +-1 Hadamard matrix ``kron(H_K, H_{n/K})`` of Quark."""
    return _hadamard(n, "matrix")[0]


def _sqrt64(n: int) -> float:
    """``sqrt(n)`` in float64 as Quark computes it, ``torch.tensor(n).sqrt()``.

    torch's float64 ``sqrt`` is not always correctly rounded (it is 1 ulp off
    for e.g. n = 2, 8, 19, 32, 76, 128, 312, 512, ...), so bit-identical
    matrices need torch's value: it is used when torch is already imported (it
    is whenever Quark is), else numpy's correctly rounded one (which differs by
    at most 1 ulp of float64 for those sizes).
    """
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            return float(torch.tensor(n, dtype=torch.float64).sqrt())
        except Exception:  # pragma: no cover - broken torch install
            pass
    return float(np.sqrt(float(n)))


def _sqrt32(n: int) -> float:
    """``torch.tensor(n).sqrt()`` in torch's default float32, as a float."""
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            return float(torch.tensor(n).sqrt())
        except Exception:  # pragma: no cover - broken torch install
            pass
    return float(np.sqrt(np.float32(n)))


def _rotation_options(n: int, signs: Optional[np.ndarray] = None) -> dict:
    """The ``sqrt_n`` / ``sqrt_n_f32`` / ``signs`` options of the
    ``hadamard_rotation`` and ``quark_rotate_model`` passes for size ``n``:
    the square roots Quark (torch) normalizes by, and ``signs`` as a list
    (non-finite values become 0, which the pass rejects like any non-+-1)."""
    opts: dict = {}
    if int(n) >= 1:
        opts["sqrt_n"] = _sqrt64(int(n))
        opts["sqrt_n_f32"] = _sqrt32(int(n))
    if signs is not None:
        s = np.asarray(signs, dtype=np.float64).reshape(-1)
        opts["signs"] = np.where(np.isfinite(s), s, 0.0).tolist()
    return opts


def hadamard_rotation(n: int, signs: Optional[np.ndarray] = None) -> np.ndarray:
    """Quark's R1 matrix as float64: the normalized Hadamard matrix, optionally
    with its rows multiplied by a +-1 vector ``signs`` (Quark's "random
    Hadamard", ``diag(signs) @ H``).

    The two cases normalize the way Quark does, so the results are
    bit-identical to Quark's: multiplying by ``1 / sqrt(n)`` in float64 without
    ``signs``, and dividing by ``sqrt(n)`` *in float32* with them (Quark's
    random Hadamard divides by a float32 tensor, so that matrix is orthogonal
    only to ~1e-7). See :func:`_sqrt64` for the role torch plays.
    """
    return _hadamard(n, "rotation", **_rotation_options(n, signs))[0]


__all__ = [
    "KNOWN_SIZES",
    "hadamard_factor",
    "hadamard_matrix",
    "hadamard_rotation",
    "is_pow2",
    "supports",
    "sylvester_hadamard",
]
