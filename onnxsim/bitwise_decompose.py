"""Rewrite integer ``BitwiseXor`` into ``And``/``Or``/``Sub``.

Why this exists
---------------
The Instant-NGP hash grid that nerfstudio-style NeRF encoders are built around
computes its space hash with ``torch.bitwise_xor``, which torch's dynamo
exporter lowers to ONNX ``BitwiseXor`` (opset 18). That is fine for
onnxruntime, but it has no kernel on several of the backends a NeRF graph would
otherwise be deployable to:

* **Qualcomm QNN HTP** -- the path every model in ``scripts/android/`` runs on
  -- has no known kernel for it and, as far as this repo is concerned, has never
  been probed. This is the backend the rewrite exists for.
* **TFLite** does have a ``BITWISE_XOR`` builtin (code 160), but only as a
  *builtin*, so it is unavailable to the int8/uint8 delegate graphs this repo
  builds. It has no integer ``BitwiseAnd``/``BitwiseOr`` either -- only the
  bool-only ``LOGICAL_AND``/``LOGICAL_OR`` -- so the rewrite also needs those
  two added to ``tflite_export`` to be usable there.
* **Core ML** cannot be helped by this at all: its MIL has no bitwise op of any
  kind (checked against ``SSAOpRegistry.core_ops``: no ``bitwise_and``,
  ``bitwise_or``, ``bitwise_xor`` or ``bitwise_not``). Rewriting ``BitwiseXor``
  into ``BitwiseOr``/``BitwiseAnd`` would only move the failure to the next
  unsupported op, so Core ML is deliberately *not* wired up to call this. An
  exact integer XOR needs some bitwise primitive; there is no arithmetic-only
  identity, because ``a - b - 2*min(a,b)`` and friends are wrong wherever the
  borrows interact.

The rewrite uses the standard exact identity

    a ^ b == (a | b) - (a & b)

because ``a | b >= a & b`` bitwise (every bit of the AND is also set in the OR),
so the subtraction never borrows across a bit and cannot wrap: the result is
exactly the XOR for every integer width, unsigned or signed, with no
intermediate overflow. The all-ones / all-zeros corners are covered in
``tests/test_bitwise_xor_decompose.py``.

The rewrite is implemented in C++ (``DecomposeBitwiseXor`` in
``onnxsim/ported_passes.cpp``) and registered as the ``decompose_bitwise_xor``
pass, so the C, Rust and WebAssembly bindings reach the same code through
``run_pass``; this module is its Python entry point.

This is a *legalisation* rewrite for a target that needs it, so it is not a
default ``simplify()`` pass. It is exposed as a function for a caller targeting
such a backend to apply explicitly, alongside :mod:`onnxsim.einsum_decompose`
and :mod:`onnxsim.gridsample_plan`, which are applied by the exporters
themselves.
"""

from __future__ import annotations

import onnx

from onnxsim.passes import run_model_pass

__all__ = ["decompose_bitwise_xor"]


def decompose_bitwise_xor(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return ``model`` with integer ``BitwiseXor`` rewritten to And/Or/Sub.

    Only the two-operand form with a single output is rewritten. ``BitwiseXor``
    with an optional third ``direction`` attribute is left alone: that attribute
    selects bitwise vs logical behaviour, and ONNX defines it for the bool case
    only, so a non-default value must not be silently reinterpreted. A node is
    rewritten only when both operands are known to be integer-typed (from the
    graph's declared values, initializers, or a type-preserving producer such
    as ``Neg``/``Identity``/another ``BitwiseXor``); each new intermediate gets
    a value info copied from the operand it is computed from.

    The input is never mutated. A model with no rewritable node is returned
    unchanged and by identity.
    """
    if not any(
        node.op_type == "BitwiseXor" and node.domain in ("", "ai.onnx")
        for node in model.graph.node
    ):
        return model
    out, info = run_model_pass("decompose_bitwise_xor", model)
    return out if info["changed"] else model
