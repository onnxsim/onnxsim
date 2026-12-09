"""Drop-by-Drop (Babaoglu, Chen, Khisti, University of Toronto, 2026,
"Drop-by-Drop: Multi-Bitwidth Quantization for LLMs Using Additive
Codebooks", https://arxiv.org/abs/2606.12876).

:mod:`onnxsim.aqlm` already ports the additive/residual codebook idea this
module builds on: represent each group of a weight row as the *sum* of
``M`` lookups, one from each of ``M`` codebooks fit greedily to the
residual left over by the previous stages --
``ŵ_group = C_1[i_1] + C_2[i_2] + ... + C_M[i_M]``. That module (and every
other single-artifact codebook scheme in onnxsim --
:mod:`onnxsim.kmeans_quantization`, :mod:`onnxsim.lo_bcq`,
:mod:`onnxsim.gptvq`) produces exactly *one* fixed-bit-width artifact per
call: getting a different bit-width means re-running the whole
quantization from scratch on different settings. AQLM's own ``M``
codebooks are fit (independently of this module's own choice) to
together minimize the *final*, full-``M``-term reconstruction error --
nothing about the fitting objective favours any particular prefix of
those ``M`` terms being independently good on its own, it just happens to
be a side effect of greedy residual fitting that a prefix is *usable* (if
software chooses to stop early) and *no worse* than not stopping early.

Drop-by-Drop's own distinguishing contribution is a **successive
refinement ("Matryoshka") structure**: quantize once into ``K`` additive
codebook terms, but fit and order them so that using only the *first*
``k <= K`` terms (simply dropping the remaining ``K - k``, no
re-quantization, no separate run) is *itself* the deployment artifact for
bit-width ``k`` -- one quantization pass yields ``K`` usable
bit-widths simultaneously, each a valid, complete, well-formed
reconstruction of the same weight, rather than one bit-width per run.
Restated precisely: **AQLM's own terms are fit to together minimize
reconstruction error at one fixed ``K``; this module's own terms are fit
so that every prefix of them is independently a good reconstruction on
its own, not just the full set.**

The plain greedy-residual order (fit codebook 1 to ``W``, fit codebook 2
to the residual ``W - C_1[i_1]``, and so on) already gives the *weak*
form of this property for free, entirely mechanically: since every stage
targets exactly the error the previous stages left over, each additive
prefix's reconstruction error is monotonically non-increasing in the
number of terms included (this module's own tests check that directly,
the same way :mod:`onnxsim.aqlm`'s tests do). What AQLM's own fitting
does *not* do is bias *which* residual gets corrected first towards what
matters most for a short prefix -- an unweighted greedy fit spends its
first (and therefore most bit-width-constrained) codebook equally across
every group, whether or not that group's own weights are large enough to
matter for the layer's output. This module's own simplification of the
paper's information-theoretic ("Gaussian weights, successive refinement")
framing: fix, once, a per-group importance weight from each group's own
RMS magnitude in the *original* (unquantized) weight, and use that same
fixed weighting in *every* stage's k-means fit (a weighted generalization
of Lloyd's algorithm -- weighted mean for the centroid update, ordinary
nearest-centroid assignment). Every stage, not just the first, therefore
spends its limited codebook capacity preferentially on the
higher-magnitude (higher-impact) groups, so a short prefix -- the ``k=1``
or ``k=2`` case in particular, where a plain unweighted fit would spread
its accuracy thinnest -- is a *better* reconstruction than the unweighted
scheme's own same-length prefix would be, not merely a *valid* one. This
is a pragmatic, directly verifiable approximation of the paper's own
theory, not a reproduction of its calibrated optimizer -- consistent with
:mod:`onnxsim.aqlm`'s own choice of classical greedy residual k-means
over AQLM's bespoke beam search.

Reconstruction, and the "usable at any prefix" property, is made
concrete in the emitted graph itself: each stage's codes/codebook are
separate initializers (exactly :mod:`onnxsim.aqlm`'s own layout), and the
dequantization is a running ``Add`` chain whose *intermediate* sums are
named, real graph values -- ``{prefix}_partial1 = stage_0``,
``{prefix}_partial2 = partial1 + stage_1``, ..., up to
``{prefix}_partial{K}``, the last of which is what the emitted graph
actually feeds into the original MatMul/Gemm by default (the
full-``K``-term, highest-fidelity option). :func:`select_drop_by_drop_prefix`
then rewires that same graph to instead feed ``partial{k}`` for any
``1 <= k <= K``, in place, with no re-quantization -- turning "any prefix
is a usable, complete reconstruction" from a claim about the fitting
algorithm into an operation this module's own tests exercise directly.

Both functions run in C++ (``onnxsim/ported_partition.cpp``, registry passes
``quantize_weight_only_drop_by_drop`` and ``select_drop_by_drop_prefix``), so
they are reachable from every binding. The C++ seeding reproduces
``numpy.random.default_rng(seed)`` and numpy's summation order, so the emitted
codebooks and codes are bit-identical to the former numpy implementation.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import onnx

from onnxsim.passes import run_model_pass

_PREFIX_SUFFIX = "_dbd"


def quantize_weight_only_drop_by_drop(
    model: Union[str, onnx.ModelProto],
    group_dim: int = 8,
    num_codebooks: int = 4,
    codebook_size: int = 256,
    num_iterations: int = 10,
    seed: int = 0,
) -> onnx.ModelProto:
    """Quantizes every MatMul/vanilla-Gemm layer with a constant 2-D
    float32 weight (whose reduction dimension ``K`` is evenly divisible by
    ``group_dim``) into Drop-by-Drop's own successive-refinement additive
    codebook scheme -- see this module's own docstring for the technique
    and how it differs from :func:`onnxsim.aqlm.quantize_weight_only_aqlm`.
    Needs no calibration data: every codebook, and the per-group
    importance weighting used to fit it, comes directly from the weight
    tensor's own values.

    :param model: the original (unquantized) onnx ModelProto or file path
    :param group_dim: elements per group (each ``group_dim``-element chunk
            of a row gets its own set of ``num_codebooks`` indices, one
            per codebook)
    :param num_codebooks: number of additive codebook stages ``K`` --
            unlike :mod:`onnxsim.aqlm`, every prefix length
            ``1 <= k <= K`` is independently a usable deployment
            bit-width (see :func:`select_drop_by_drop_prefix`), so this
            is naturally larger than AQLM's own typical 1-2
    :param codebook_size: entries per codebook (2^8 = 256 is a typical
            choice, matching one byte per stored index)
    :param num_iterations: weighted-Lloyd's-algorithm iterations refining
            each stage's codebook
    :param seed: seed for the k-means centroid initialization (a fresh
            ``numpy.random.Generator`` is derived per matched layer, in
            graph node order, so results are deterministic and
            reproducible for a given model and seed)
    :returns: ``model`` with every matched layer's weight replaced by a
            running ``Add`` chain of ``K`` ``Gather`` lookups (one per
            codebook stage), reshaped back to the weight's own shape and
            feeding the original MatMul/Gemm node; the chain's own
            intermediate sums are named ``{weight_name}_dbd_partial1`` ..
            ``{weight_name}_dbd_partial{K}`` (the last is what the graph
            actually uses) so :func:`select_drop_by_drop_prefix` can
            later retarget any layer to any shorter prefix in place.
            Layers with a non-constant, non-2-D, or non-group-divisible
            weight are left untouched.
    """
    if seed is None:
        # default_rng(None): fresh OS entropy, so any seed will do.
        seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    return run_model_pass(
        "quantize_weight_only_drop_by_drop",
        model,
        group_dim=int(group_dim),
        num_codebooks=int(num_codebooks),
        codebook_size=int(codebook_size),
        num_iterations=int(num_iterations),
        seed=int(seed),
    )[0]


def select_drop_by_drop_prefix(model: onnx.ModelProto, k: int) -> onnx.ModelProto:
    """Retargets every Drop-by-Drop-quantized layer in ``model`` to use
    only its own first ``k`` additive codebook terms, in place, with no
    re-quantization -- the concrete, exercisable form of this module's own
    "usable at any prefix length" property (see this module's docstring).

    Finds each layer's own ``Reshape`` node (named
    ``{weight_name}_dbd_reshape_node`` by
    :func:`quantize_weight_only_drop_by_drop`) and rewires its first input
    from that layer's own full-``K``-term sum to its own
    ``{weight_name}_dbd_partial{k}`` sum instead -- the exact same named
    intermediate value the full-precision graph already computed on the
    way to its own final sum, just consumed ``K - k`` ``Add`` nodes
    earlier in the chain. Nodes computing dropped stages become dead code
    (left in place; a follow-up :func:`onnx.utils.extract_model`-style
    cleanup or shape-inference pass can remove them, exactly as for any
    other ONNX graph edit that leaves unreachable nodes behind).

    :param model: a model previously returned by
            :func:`quantize_weight_only_drop_by_drop`
    :param k: how many additive terms to keep, ``1 <= k <= K`` for
            whatever ``K`` (``num_codebooks``) each individual layer was
            quantized with
    :raises ValueError: if ``k < 1``, or if ``k`` exceeds some quantized
            layer's own number of stages
    :returns: a new ``ModelProto`` with every Drop-by-Drop layer's
            dequantization truncated to its first ``k`` terms; a model
            with no Drop-by-Drop layers is returned unchanged
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return run_model_pass("select_drop_by_drop_prefix", model, k=int(k))[0]
