"""Model-agnostic PyTorch -> ONNX export on the dynamo (``torch.export``) exporter.

:func:`export_torch_model` exports *any* ``nn.Module`` -- unmodified, with no
monkeypatching of ``torch`` -- and adds what a plain ``torch.onnx.export`` lacks
for spectrogram / attention models:

``torch.stft`` / ``torch.istft``
    The dynamo exporter already turns ``torch.stft`` into the native ONNX
    ``STFT`` op, but its decomposition of ``torch.istft`` produces a graph that
    onnxruntime rejects. ``aten.istft`` survives as a single node in the exported
    program, so a registered translation (:func:`_istft_translation`) replaces it
    with onnxsim's ``ai.onnxsim::ISTFT`` op, whose function body is embedded in
    the model (:func:`attach_istft_function`) so every runtime can execute it.

``scaled_dot_product_attention``
    At opset >= 23 the exporter emits the native ``Attention`` op, which a runtime
    may execute with a fused kernel -- but onnxruntime's CPU kernel (and any
    decomposed fallback) still materialises the full ``[B, H, Lq, Lk]`` scores.
    A registered translation (:func:`_make_sdpa_translation`) splits a non-causal
    call along the query axis so no node's scores exceed
    ``attention_max_score_elements``; softmax is per query row, so the result is
    identical. Unsupported calls (mask, dropout, GQA, causal, non-4-D) fall back to
    torch's own translation.

Large intermediate activations
    :func:`chunk_module_batches` evaluates named sub-modules in slices along one
    dimension (an MLP's ``4 x dim`` hidden layer, a ``3 x dim`` QKV projection, ...)
    so each one's widest tensor stays under ``max_activation_elements``. This
    changes the model's *structure*, so it is a wrapper around module ``forward``
    rather than a registered op, and is only applied for the duration of the export.

Chunks are chained with a data dependency (:func:`sequence_after`) so a runtime
evaluates them one at a time; onnxruntime otherwise schedules independent chunks
breadth-first and keeps all of them alive.

The translations are registered through torch's *private* exporter registry
(``torch.onnx._internal.exporter``): the public ``custom_translation_table``
hard-codes ``is_complex=False``, so a translation for ``aten.istft`` -- whose input
is always complex -- can never be selected through it. A clear error is raised if
that private API is missing or has changed.

Needs the optional ``torch`` (>= 2.9 for the dynamo exporter) and ``onnxscript``
packages; imported lazily.
"""

import contextlib
import warnings
from typing import Callable, Iterable, Mapping, Optional, Sequence, Union

_ISTFT_DOMAIN = "ai.onnxsim"
DEFAULT_MAX_ACTIVATION_ELEMENTS = 1 << 25  # 32M floats = 128 MB
DEFAULT_MAX_SCORE_ELEMENTS = 1 << 25  # 32M floats = 128 MB of attention scores
MIN_OPSET = 18
# Upper bound given to every named dynamic dim. torch 2.10's export asserts on an unbounded
# dim through stft's shape arithmetic; 2**24 samples is ~6 min of 44.1 kHz audio.
_MAX_DYNAMIC_SIZE = 1 << 24


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "onnxsim.export_torch needs PyTorch (`pip install torch`)"
        ) from e
    return torch


# ---------------------------------------------------------------------------
# Registered translations (dynamo exporter)
# ---------------------------------------------------------------------------


def _ensure_istft_schema() -> None:
    """Register ``ai.onnxsim::ISTFT`` with the *Python* ``onnx`` package so
    onnxscript can resolve the op by name. The C++ schema in onnxsim's bundled
    onnx (``contrib_schemas.cpp``) lives in a separate registry."""
    import onnx.defs
    from onnx.defs import OpSchema

    if onnx.defs.has("ISTFT", _ISTFT_DOMAIN):
        return
    attr = OpSchema.Attribute
    optional = OpSchema.FormalParameterOption.Optional
    onnx.defs.register_schema(
        OpSchema(
            "ISTFT",
            _ISTFT_DOMAIN,
            1,
            doc="Inverse short-time Fourier transform on the real-pair layout.",
            inputs=[
                OpSchema.FormalParameter("spec", "T"),
                OpSchema.FormalParameter("window", "T", param_option=optional),
            ],
            outputs=[OpSchema.FormalParameter("output", "T")],
            type_constraints=[("T", ["tensor(float)"], "float32 tensors")],
            attributes=[
                attr("n_fft", OpSchema.AttrType.INT, "FFT size.", required=True),
                attr("hop_length", OpSchema.AttrType.INT, "Hop.", required=True),
                attr("normalized", OpSchema.AttrType.INT, "", required=False),
                attr("center", OpSchema.AttrType.INT, "", required=False),
            ],
        )
    )


def _static(*dims) -> bool:
    return all(isinstance(d, int) for d in dims)


def _istft_translation(
    self,
    n_fft,
    hop_length=None,
    win_length=None,
    window=None,
    center=True,
    normalized=False,
    onesided=None,
    length=None,
    return_complex=False,
):
    """``aten.istft`` -> one ``ai.onnxsim::ISTFT`` node. ``self`` arrives in the
    real-pair form ``[N, F, T, 2]`` (or ``[F, T, 2]``) torchlib uses for complex
    tensors; a window is always passed so the embedded function has one body."""
    import numpy as np
    import onnxscript
    from onnxscript import opset18 as op

    if return_complex:
        raise NotImplementedError("istft(return_complex=True) is not supported")
    _ensure_istft_schema()
    isim = onnxscript.values.Opset(_ISTFT_DOMAIN, 1)

    hop = n_fft // 4 if hop_length is None else hop_length
    wl = n_fft if win_length is None else win_length
    if wl > n_fft:
        raise ValueError(f"win_length ({wl}) must be <= n_fft ({n_fft})")
    left = (n_fft - wl) // 2
    right = n_fft - wl - left
    if window is None:
        ones = np.pad(np.ones(wl, np.float32), (left, right))
        window = op.Constant(value_floats=ones.tolist())
    elif wl < n_fft:
        window = op.Pad(window, op.Constant(value_ints=[left, right]))

    # Shapes are only known on the *incoming* tensors; ops built here carry none.
    unbatched = len(self.shape) == 3
    n_frames = self.shape[-3]  # [.., F, T, 2] -> T
    if unbatched:
        self = op.Unsqueeze(self, op.Constant(value_ints=[0]))
    y = isim.ISTFT(
        self,
        window,
        n_fft=int(n_fft),
        hop_length=int(hop),
        normalized=int(bool(normalized)),
        center=int(bool(center)),
    )
    if unbatched:
        y = op.Squeeze(y, op.Constant(value_ints=[0]))
    if length is not None:
        if not _static(n_frames):
            raise NotImplementedError("istft(length=...) needs a static frame count")
        full = n_fft + hop * (n_frames - 1)
        produced = full - 2 * (n_fft // 2) if center else full
        if length > produced:
            raise NotImplementedError(
                f"istft(length={length}) longer than the {produced} samples the transform yields"
            )
        y = op.Slice(
            y,
            op.Constant(value_ints=[0]),
            op.Constant(value_ints=[int(length)]),
            op.Constant(value_ints=[-1]),
        )
    return y


def _sequence_after_onnx(op, x, prev, rank):
    """ONNX counterpart of :func:`sequence_after`: ``x + isnan(prev[0])``.
    ``rank`` is passed in because ops built in a translation carry no shape."""
    flat = op.Reshape(prev, op.Constant(value_ints=[-1]))
    first = op.Slice(
        flat,
        op.Constant(value_ints=[0]),
        op.Constant(value_ints=[1]),
        op.Constant(value_ints=[0]),
    )
    dep = op.CastLike(op.IsNaN(first), x)
    return op.Add(x, op.Reshape(dep, op.Constant(value_ints=[1] * rank)))


def _make_sdpa_translation(fallback: Optional[Callable], max_score_elements, serialize):
    """A translation of ``aten.scaled_dot_product_attention`` that emits the
    opset-23 ``Attention`` op, splitting big non-causal calls along the query
    axis. Anything it does not handle goes to ``fallback`` (torch's own)."""

    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        from onnxscript import opset18 as op
        from onnxscript import opset23

        simple = (
            attn_mask is None
            and not dropout_p
            and not enable_gqa
            and len(query.shape) == 4
            and len(key.shape) == 4
            and len(value.shape) == 4
        )
        if not simple:
            if fallback is None:
                raise NotImplementedError(
                    "unsupported scaled_dot_product_attention call"
                )
            return fallback(
                query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
            )
        attrs = {"is_causal": int(bool(is_causal))}
        if scale is not None:
            attrs["scale"] = float(scale)
        batch, heads, lq = query.shape[0], query.shape[1], query.shape[2]
        lk = key.shape[2]
        if (
            max_score_elements is None
            or is_causal
            or not _static(batch, heads, lq, lk)
            or batch * heads * lq * lk <= max_score_elements
            or lq < 2
        ):
            y, _, _, _ = opset23.Attention(query, key, value, **attrs)
            return y
        chunk = max(1, int(max_score_elements // max(1, batch * heads * lk)))
        outs = []
        for start in range(0, lq, chunk):
            piece = op.Slice(
                query,
                op.Constant(value_ints=[start]),
                op.Constant(value_ints=[min(start + chunk, lq)]),
                op.Constant(value_ints=[2]),
            )
            if serialize and outs:
                piece = _sequence_after_onnx(op, piece, outs[-1], len(query.shape))
            y, _, _, _ = opset23.Attention(piece, key, value, **attrs)
            outs.append(y)
        return op.Concat(*outs, axis=2)

    return sdpa


def _build_registry(opset_version, attention_max_score_elements, serialize_chunks):
    """torchlib's registry plus onnxsim's two translations. Private torch API."""
    torch = _torch()
    try:
        from torch.onnx._internal.exporter import _registration
    except ImportError as e:  # pragma: no cover - depends on the torch version
        raise ImportError(
            "export_torch_model needs torch's dynamo ONNX exporter "
            "(torch >= 2.9); its private registry API was not found"
        ) from e
    registry = _registration.ONNXRegistry().from_torchlib(opset_version=opset_version)
    # aten.istft always has a complex input, so it must be flagged is_complex or
    # the dispatcher never considers it.
    registry.register_op(
        torch.ops.aten.istft.default, _istft_translation, is_complex=True
    )
    if opset_version >= 23:
        target = torch.ops.aten.scaled_dot_product_attention.default
        stock = registry.get_decomps(target)
        fallback = stock[0].onnx_function if stock else None
        registry.register_op(
            target,
            _make_sdpa_translation(
                fallback, attention_max_score_elements, serialize_chunks
            ),
            is_complex=False,
        )
    return registry


def attach_istft_function(model):
    """Embed the ``ai.onnxsim::ISTFT`` function body in ``model`` (a
    ``ModelProto``) when any node uses the op, so every runtime can execute it
    without a native kernel. The function's default-domain opset follows the
    model's, as ONNX requires. Idempotent; returns ``model``."""
    from onnx import helper

    from onnxsim import istft_function as _f

    if not any(
        n.op_type == "ISTFT" and n.domain == _f.DOMAIN for n in model.graph.node
    ):
        return model
    if not any(o.domain == _f.DOMAIN for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid(_f.DOMAIN, 1))
    if not any(fn.name == "ISTFT" and fn.domain == _f.DOMAIN for fn in model.functions):
        default = next(
            (o for o in model.opset_import if o.domain in ("", "ai.onnx")), None
        )
        model_opset = default.version if default is not None else _f.OPSET
        fn_opset = max(_f.OPSET, model_opset)
        if default is not None and model_opset < fn_opset:
            # ONNX requires a function's default-domain opset to equal the model's,
            # and runtimes (onnxruntime) reject the inlined body otherwise: its
            # ScatterElements uses the opset-16 `reduction` attribute. Raise the model.
            default.version = fn_opset
        model.functions.append(_f.istft_function(has_window=True, opset=fn_opset))
    return model


# ---------------------------------------------------------------------------
# Bounding intermediate activations
# ---------------------------------------------------------------------------


def sequence_after(x, prev):
    """``x`` with a data dependency on ``prev`` (``x + isnan(prev[0])``).

    ONNX has no control-dependency edge and a runtime is free to schedule
    independent branches breadth-first -- onnxruntime runs the first stage of
    *every* chunk of a chunked block before any chunk's second stage, so all
    chunks' intermediates are alive together and chunking bounds nothing. Making
    chunk ``i+1``'s input depend on chunk ``i``'s output forces them to run one
    after another, so each chunk's intermediates are freed before the next starts.

    The added term is ``isnan`` of one element: exactly 0 for any non-NaN
    ``prev`` (a NaN ``prev`` already poisons the result), and -- unlike
    ``0 * prev[0]``, which simplifiers fold away, silently dropping the edge --
    not provably constant, so it survives onnxsim.
    """
    if prev is None:
        return x
    dep = _torch().isnan(prev.reshape(-1)[:1])
    return x + dep.reshape((1,) * x.dim()).to(x.dtype)


ModuleSelector = Union[type, str, Callable]


def _selected(module, name, selectors) -> bool:
    for sel in selectors:
        if isinstance(sel, str):
            if type(module).__name__ == sel or name == sel:
                return True
        elif isinstance(sel, type):
            if isinstance(module, sel):
                return True
        elif callable(sel) and sel(module):
            return True
    return False


def position_wise(module) -> bool:
    """True for a feed-forward ``nn.Sequential`` made only of ``Linear`` and
    element-wise activations -- every row is independent, so it can always be
    chunked. Handy as a selector: ``chunk_modules=[position_wise]``."""
    nn = _torch().nn
    ok = (
        nn.Linear,
        nn.GELU,
        nn.ReLU,
        nn.SiLU,
        nn.Tanh,
        nn.Sigmoid,
        nn.Dropout,
        nn.Identity,
    )
    return (
        isinstance(module, nn.Sequential)
        and any(isinstance(c, nn.Linear) for c in module)
        and all(isinstance(c, ok) for c in module)
    )


@contextlib.contextmanager
def chunk_module_batches(
    model,
    selectors: Iterable[ModuleSelector],
    max_elements: Optional[int] = DEFAULT_MAX_ACTIVATION_ELEMENTS,
    serialize: bool = True,
):
    """Evaluate every sub-module of ``model`` matched by ``selectors`` in slices
    along one dimension of its first argument, so its widest ``Linear`` output
    never exceeds ``max_elements`` (``None`` disables the slicing). Yields the
    list of wrapped module names.

    A selector is a class, a class / module name, or a predicate; give
    ``(selector, dim)`` to choose the slicing dimension: an int (default ``0``),
    or ``"auto"`` for the largest non-feature dimension. Slicing is exact only
    along a dimension whose items are independent -- ``0`` for an attention block
    over a later axis, ``"auto"`` for position-wise modules (an MLP whose batch
    dimension is 1 still has big token dimensions to slice). Other positional
    tensors whose size along that dimension equals the first argument's are sliced
    alongside it (e.g. a skip connection paired row-for-row with ``x``). Nested
    matches are not wrapped twice (the outermost one wins).

    ``serialize=True`` (default) chains the slices with :func:`sequence_after`
    so a runtime evaluates them one at a time; without it a breadth-first
    scheduler may keep every slice's intermediates alive together, which defeats
    the point of chunking.
    """
    torch = _torch()
    nn = torch.nn
    specs = []
    for sel in selectors:
        if (
            isinstance(sel, tuple)
            and len(sel) == 2
            and (isinstance(sel[1], int) or sel[1] == "auto")
        ):
            specs.append(sel)
        else:
            specs.append((sel, 0))
    wrapped = []

    warned: set = set()

    def make(orig, width, dim_spec, name):
        def forward(x, *args, **kwargs):
            if max_elements is None or not isinstance(x, torch.Tensor) or x.dim() < 2:
                return orig(x, *args, **kwargs)
            if not all(isinstance(size, int) for size in x.shape):
                # A dynamic dimension (torch.export SymInt): the chunk count has to be
                # known at export time, and branching on a symbolic size would silently
                # pin it to the example value. Run the module whole instead.
                if name not in warned:
                    warned.add(name)
                    warnings.warn(
                        f"chunk_module_batches: {name!r} sees a dynamic shape "
                        f"{tuple(x.shape)} and is NOT chunked (chunking needs static "
                        "sizes); use batch_loop=True for a dynamic batch with bounded memory",
                        stacklevel=2,
                    )
                return orig(x, *args, **kwargs)
            if dim_spec == "auto":
                dim = max(range(x.dim() - 1), key=lambda d: x.shape[d])
            else:
                dim = dim_spec % x.dim()
            n = x.shape[dim]
            if n < 2 or dim == x.dim() - 1:
                return orig(x, *args, **kwargs)
            per_item = max(1, x.numel() // n // max(1, x.shape[-1])) * width
            chunk = max(1, max_elements // per_item)
            if n <= chunk:
                return orig(x, *args, **kwargs)
            outs = []
            for i in range(0, n, chunk):
                size = min(chunk, n - i)
                piece = x.narrow(dim, i, size)
                if serialize and outs:
                    piece = sequence_after(piece, outs[-1])
                # Other positional tensors with the same extent along `dim` (a skip
                # connection paired row-for-row with x) are sliced alongside it.
                rest = tuple(
                    a.narrow(dim, i, size)
                    if isinstance(a, torch.Tensor)
                    and a.dim() > dim
                    and a.shape[dim] == n
                    else a
                    for a in args
                )
                outs.append(orig(piece, *rest, **kwargs))
            return torch.cat(outs, dim=dim)

        return forward

    claimed: list = []
    for name, module in model.named_modules():
        if any(name == c or name.startswith(c + ".") for c in claimed):
            continue
        dim_spec = next(
            (d for sel, d in specs if name and _selected(module, name, (sel,))), None
        )
        if name and dim_spec is not None:
            width = max(
                (m.out_features for m in module.modules() if isinstance(m, nn.Linear)),
                default=1,
            )
            module.forward = make(module.forward, width, dim_spec, name)
            wrapped.append((name, module))
            claimed.append(name)
    try:
        yield [n for n, _ in wrapped]
    finally:
        for _, module in wrapped:
            module.__dict__.pop("forward", None)


# ---------------------------------------------------------------------------
# One-call export
# ---------------------------------------------------------------------------


def _dynamic_shapes_from_axes(dynamic_axes, input_names, n_inputs):
    """torch.export ``dynamic_shapes`` from the ONNX-style ``{input_name: {axis: name}}``.
    One named ``Dim`` per name, so inputs that share a name are tied to the same size.
    Whether the dims actually stayed dynamic is checked after the export
    (:func:`_name_dynamic_dims`): torch.export may quietly specialize them."""
    from torch.export import Dim

    unknown = set(dynamic_axes) - set(input_names)
    if unknown:
        raise ValueError(
            f"dynamic_axes names unknown inputs {sorted(unknown)}; inputs are {list(input_names)}"
        )
    dims: dict = {}
    specs = []
    for i in range(n_inputs):
        axes = dynamic_axes.get(input_names[i], {}) if i < len(input_names) else {}
        specs.append(
            {
                int(a): dims.setdefault(n, Dim(n, min=2, max=_MAX_DYNAMIC_SIZE))
                for a, n in axes.items()
            }
            or None
        )
    return tuple(specs)


def _name_dynamic_dims(proto, dynamic_axes) -> None:
    """Check that every requested dynamic axis really is dynamic in the exported graph,
    then give the graph's symbolic dimensions the names from ``dynamic_axes`` (torch.export
    leaves them as ``s27`` style symbols).

    torch.export does not always refuse a dimension the model constrains: a plain
    ``assert x.shape[-1] == 64``, or code that branches on the size, makes it quietly
    *specialize* the dimension to the example value, and the graph then rejects every
    other size. Say so instead."""
    rename = {}
    fixed = []
    for vi in proto.graph.input:
        for axis, name in dynamic_axes.get(vi.name, {}).items():
            dim = vi.type.tensor_type.shape.dim[int(axis)]
            if dim.dim_param:
                rename[dim.dim_param] = name
            else:
                fixed.append(
                    f"axis {int(axis)} of input {vi.name!r} ('{name}', fixed to {dim.dim_value})"
                )
    if fixed:
        raise ValueError(
            "dynamic_axes could not be honoured: the model fixes "
            + "; ".join(fixed)
            + ". Something in the model (an assert, a constant built from the size, "
            "size-dependent control flow) pins it; make that code shape-agnostic, or drop "
            "the axis from dynamic_axes. (torch.export always specializes a dimension whose "
            "example size is 0 or 1: give an example with size >= 2 along every dynamic axis.)"
        )
    for vi in (
        list(proto.graph.input)
        + list(proto.graph.output)
        + list(proto.graph.value_info)
    ):
        for dim in vi.type.tensor_type.shape.dim:
            if dim.dim_param in rename:
                dim.dim_param = rename[dim.dim_param]


def _run_core_export(_core, model, args, *, opset_version, optimize=True, **kwargs):
    """Call torch's private ``_core.export`` across torch versions: newer ones take
    ``opset_version`` and ``optimize``; older ones (e.g. 2.10) do not, and leave the
    opset conversion and the optimizer pass to the public wrapper -- so do them here."""
    import inspect

    params = inspect.signature(_core.export).parameters
    extra = {}
    if "opset_version" in params:
        extra["opset_version"] = opset_version
    if "optimize" in params:
        extra["optimize"] = optimize
    program = _core.export(model, args, None, **kwargs, **extra)
    if "opset_version" not in params:
        from torch.onnx._internal._lazy_import import onnxscript_apis

        program.model = onnxscript_apis.convert_version(program.model, opset_version)
    if "optimize" not in params and optimize:
        program.optimize()
    return program


def export_torch_model(
    model,
    example_inputs: Sequence,
    output_path: str,
    *,
    input_names: Sequence[str] = ("input",),
    output_names: Sequence[str] = ("output",),
    dynamic_axes: Optional[Mapping[str, Mapping[int, str]]] = None,
    dynamic_shapes=None,
    opset_version: int = 23,
    attention_max_score_elements: Optional[int] = DEFAULT_MAX_SCORE_ELEMENTS,
    chunk_modules: Optional[Iterable[ModuleSelector]] = None,
    max_activation_elements: Optional[int] = DEFAULT_MAX_ACTIVATION_ELEMENTS,
    serialize_chunks: bool = True,
    batch_loop: bool = False,
    optimize: bool = True,
    simplify: bool = True,
    simplifier: Optional[Callable] = None,
    simplify_kwargs: Optional[dict] = None,
):
    """Export ``model(*example_inputs)`` to ``output_path`` as ONNX with the
    dynamo exporter. See the module docstring for what is handled beyond a
    plain ``torch.onnx.export``.

    ``dynamic_axes`` is the ONNX-style ``{input_name: {axis: dim_name}}`` (inputs
    sharing a name share a size; the names appear as the graph's ``dim_param``s).
    ``dynamic_shapes`` is torch.export's own spec, for full control; give one or the
    other. If the model fixes a requested dimension (a length assert, constants built
    from it, size-dependent control flow) torch.export quietly pins it to the example
    size; that is detected after the export and raises ``ValueError``.
    Module chunking needs static sizes: a module that sees a dynamic dimension is run
    whole (with a warning) -- use ``batch_loop=True`` for a dynamic batch with
    bounded memory.

    ``opset_version`` defaults to 23 (the first with the ``Attention`` op); below
    23 attention stays decomposed and is not chunked.

    ``batch_loop=True`` exports at batch size 1 (each example input is cut to its
    first sample) and then wraps the graph in an ONNX ``Loop`` over the batch axis
    (:func:`onnxsim.wrap_in_batch_loop`): the result accepts any batch size and
    runs one sample at a time, so peak memory is that of a single sample instead
    of growing with the batch.

    ``optimize`` is torch's own post-export graph optimizer (onnxscript rewrite
    rules). Its pattern matching is roughly quadratic in graph size, so on a very
    large graph -- e.g. DeFormer's real 4 s segment, tens of thousands of nodes
    once chunked -- it dominates the export time (hours); pass ``optimize=False``
    there and let ``simplify`` do the optimizing.

    ``simplify=True`` then runs onnxsim on the result
    (``simplifier(model_proto) -> (model_proto, ok)`` overrides the default
    :func:`onnxsim.simplify`). Returns ``output_path``.
    """
    import onnx

    torch = _torch()
    if opset_version < MIN_OPSET:
        raise ValueError(f"opset_version must be >= {MIN_OPSET} (got {opset_version})")
    model = model.eval()
    example_inputs = tuple(example_inputs)
    if batch_loop:
        example_inputs = tuple(
            x[:1] if isinstance(x, torch.Tensor) and x.dim() > 0 else x
            for x in example_inputs
        )

    try:
        from torch.onnx._internal.exporter import _core
    except ImportError as e:  # pragma: no cover - depends on the torch version
        raise ImportError(
            "export_torch_model needs torch's dynamo ONNX exporter (torch >= 2.9)"
        ) from e
    if dynamic_axes and dynamic_shapes is not None:
        raise ValueError("give either dynamic_axes or dynamic_shapes, not both")
    if dynamic_axes:
        if batch_loop and any(
            0 in {int(a) for a in axes} for axes in dynamic_axes.values()
        ):
            raise ValueError(
                "batch_loop=True already makes axis 0 dynamic; remove axis 0 from dynamic_axes"
            )
        dynamic_shapes = _dynamic_shapes_from_axes(
            dynamic_axes, list(input_names), len(example_inputs)
        )
    registry = _build_registry(
        opset_version, attention_max_score_elements, serialize_chunks
    )

    with contextlib.ExitStack() as stack:
        if chunk_modules:
            stack.enter_context(
                chunk_module_batches(
                    model, chunk_modules, max_activation_elements, serialize_chunks
                )
            )
        stack.enter_context(torch.no_grad())
        program = _run_core_export(
            _core,
            model,
            example_inputs,
            registry=registry,
            dynamic_shapes=dynamic_shapes,
            input_names=list(input_names),
            output_names=list(output_names),
            opset_version=opset_version,
            optimize=optimize,
        )

    proto = attach_istft_function(program.model_proto)
    if dynamic_axes:
        _name_dynamic_dims(proto, dynamic_axes)
    _save(proto, output_path)

    if simplify:
        if simplifier is None:
            from onnxsim.onnx_simplifier import simplify as _simplify

            def simplifier(m):
                return _simplify(m, **(simplify_kwargs or {}))

        simplified, ok = simplifier(onnx.load(output_path))
        if not ok:
            raise RuntimeError("onnxsim could not validate the simplified model")
        _save(simplified, output_path)
    if batch_loop:
        from onnxsim.batch_loop import wrap_in_batch_loop

        _save(wrap_in_batch_loop(onnx.load(output_path)), output_path)
    return output_path


def _save(proto, path: str) -> None:
    """``onnx.save``, spilling weights to a sidecar file past the 2 GB limit."""
    import os

    import onnx

    if proto.ByteSize() >= (1 << 31) - (1 << 24):
        onnx.save(
            proto,
            path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=os.path.basename(path) + ".data",
        )
    else:
        onnx.save(proto, path)
