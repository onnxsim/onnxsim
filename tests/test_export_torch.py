"""Tests for ``onnxsim.export_torch`` -- the model-agnostic dynamo export
(native STFT + registered ``aten.istft`` / SDPA translations, opset-23
``Attention`` with bounded scores, chunked modules).

Every numeric claim is checked against PyTorch's own implementation and, for
exported graphs, against onnxruntime. Tiny random models only.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxscript")

from onnxsim import export_torch as et  # noqa: E402

COMPLEX_TYPES = {onnx.TensorProto.COMPLEX64, onnx.TensorProto.COMPLEX128}


def _export(model, x, path, **kwargs):
    kwargs.setdefault("input_names", ["x"])
    kwargs.setdefault("output_names", ["y"])
    kwargs.setdefault("simplify", False)
    et.export_torch_model(model, (x,), str(path), **kwargs)
    return onnx.load(str(path))


def _run(path, x):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]


def _ops(proto):
    return [n.op_type for n in proto.graph.node]


# --- stft / istft ---------------------------------------------------------


class _SpecModel(torch.nn.Module):
    """stft -> learned complex mask (a real conv over the (re, im) pair) ->
    istft, written with ordinary complex torch."""

    def __init__(
        self,
        n_fft=64,
        hop=16,
        win_length=None,
        window="hann",
        center=True,
        length=None,
        normalized=True,
    ):
        super().__init__()
        self.n_fft, self.hop, self.win_length = n_fft, hop, win_length
        self.center, self.length, self.normalized = center, length, normalized
        wl = win_length or n_fft
        self.register_buffer(
            "window", torch.hann_window(wl) if window == "hann" else torch.ones(wl)
        )
        self.conv = torch.nn.Conv2d(2, 2, 1)

    def forward(self, x):
        z = torch.stft(
            x,
            self.n_fft,
            self.hop,
            self.win_length,
            self.window,
            center=self.center,
            normalized=self.normalized,
            return_complex=True,
        )
        pair = torch.view_as_real(z).permute(0, 3, 1, 2)  # [B, 2, F, T]
        pair = self.conv(pair).permute(0, 2, 3, 1).contiguous()
        z2 = torch.view_as_complex(pair)
        z2 = z2 * z.conj() + z.abs() * 0.0  # exercise complex ops
        return torch.istft(
            z2,
            self.n_fft,
            self.hop,
            self.win_length,
            self.window,
            center=self.center,
            normalized=self.normalized,
            length=self.length,
        )


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"window": "ones"},
        {"win_length": 48},
        {"hop": 32},
        {"n_fft": 32, "hop": 8},
        {"normalized": False},
        {"length": 380},
        {"center": False, "window": "ones"},
    ],
    ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()) or "default",
)
def test_stft_model_exports_with_native_stft_and_istft_op(kw, tmp_path):
    torch.manual_seed(2)
    model = _SpecModel(**kw).eval()
    x = torch.randn(2, 400)
    with torch.no_grad():
        want = model(x).numpy()  # native complex path
    path = tmp_path / "m.onnx"
    proto = _export(model, x, path)

    ops = _ops(proto)
    assert ops.count("STFT") == 1  # torch's own translation: no DFT basis constant
    assert ops.count("ISTFT") == 1  # ours, for aten.istft
    assert [f.name for f in proto.functions] == ["ISTFT"]
    assert not any(
        v.type.tensor_type.elem_type in COMPLEX_TYPES
        for v in list(proto.graph.value_info) + list(proto.graph.output)
    )
    np.testing.assert_allclose(_run(path, x), want, atol=2e-4, rtol=2e-4)


def test_istft_without_a_window_and_unbatched_input(tmp_path):
    class M(torch.nn.Module):
        def forward(self, x):
            z = torch.stft(
                x, 64, 16, window=torch.ones(64), return_complex=True
            )  # [F, T] for a 1-D x
            return torch.istft(z, 64, 16)  # window=None -> rectangular

    torch.manual_seed(3)
    x = torch.randn(400)
    with torch.no_grad():
        want = M()(x).numpy()
    path = tmp_path / "m.onnx"
    _export(M(), x, path)
    np.testing.assert_allclose(_run(path, x), want, atol=2e-4, rtol=2e-4)


def test_istft_length_longer_than_the_transform_is_rejected(tmp_path):
    class M(torch.nn.Module):
        def forward(self, x):
            z = torch.stft(x, 64, 16, window=torch.ones(64), return_complex=True)
            return torch.istft(z, 64, 16, window=torch.ones(64), length=2000)

    # Either our translation rejects it ("longer than ...") or, on some torch
    # versions, torch.export itself fails first; the export must not succeed.
    with pytest.raises(Exception, match="longer than|torch.export"):
        _export(M(), torch.randn(2, 400), tmp_path / "m.onnx")


def test_attach_istft_function_is_idempotent_and_follows_the_model_opset(tmp_path):
    proto = _export(_SpecModel().eval(), torch.randn(2, 400), tmp_path / "m.onnx")
    again = et.attach_istft_function(proto)
    assert [f.name for f in again.functions] == ["ISTFT"]
    model_opset = [o.version for o in proto.opset_import if o.domain == ""][0]
    fn_opset = [o.version for o in proto.functions[0].opset_import if o.domain == ""][0]
    assert fn_opset == model_opset == 23
    # a model without the op is returned untouched
    plain = onnx.parser.parse_model(
        '<ir_version: 8, opset_import: ["" : 17]> g (float[2] X) => (float[2] Y) { Y = Neg(X) }'
    )
    assert not et.attach_istft_function(plain).functions


def test_attach_istft_function_raises_an_older_model_to_the_function_opset():
    """A model below opset 18 that uses ISTFT gets its default opset raised to 18.

    The function is written against 18; the inlined body needs it too (ScatterElements'
    `reduction` attribute is opset 16+), and ONNX requires the two to match.
    """
    model = onnx.parser.parse_model(
        """<ir_version: 8, opset_import: ["" : 13, "ai.onnxsim" : 1]>
        g (float[1,5,6,2] spec, float[8] window) => (float[1,20] y)
        {
          y = ai.onnxsim.ISTFT<n_fft=8, hop_length=4, normalized=0, center=1>(spec, window)
        }"""
    )
    et.attach_istft_function(model)
    assert {o.domain: o.version for o in model.opset_import}[""] == 18
    fn_opset = {o.domain: o.version for o in model.functions[0].opset_import}[""]
    assert fn_opset == 18
    onnx.checker.check_model(model, full_check=True)


# --- scaled_dot_product_attention ----------------------------------------


class _Attn(torch.nn.Module):
    def __init__(self, causal=False, masked=False):
        super().__init__()
        self.qkv = torch.nn.Linear(16, 48)
        self.causal, self.masked = causal, masked

    def forward(self, x):
        b, seq, _ = x.shape
        q, k, v = self.qkv(x).view(b, seq, 3, 4, 4).permute(2, 0, 3, 1, 4)
        mask = torch.zeros(seq, seq) if self.masked else None
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=self.causal
        )


def test_sdpa_is_the_native_attention_op(tmp_path):
    torch.manual_seed(0)
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = model(x).numpy()
    proto = _export(model, x, tmp_path / "a.onnx")
    assert _ops(proto).count("Attention") == 1 and "Softmax" not in _ops(proto)
    assert [o.version for o in proto.opset_import if o.domain == ""] == [23]
    np.testing.assert_allclose(_run(tmp_path / "a.onnx", x), want, atol=1e-5, rtol=1e-5)


def test_large_scores_are_split_along_the_query_axis_and_identical(tmp_path):
    torch.manual_seed(1)
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = model(x).numpy()
    # scores = 2*4*12*12 = 1152; budget 400 -> chunk = 400 // (2*4*12) = 4 rows
    proto = _export(model, x, tmp_path / "c.onnx", attention_max_score_elements=400)
    assert _ops(proto).count("Attention") == 3
    assert _ops(proto).count("IsNaN") == 2  # chunks chained, not breadth-first
    np.testing.assert_allclose(_run(tmp_path / "c.onnx", x), want, atol=1e-5, rtol=1e-5)
    # None disables the split; serialize_chunks=False drops the ordering edges.
    one = _export(model, x, tmp_path / "n.onnx", attention_max_score_elements=None)
    assert _ops(one).count("Attention") == 1
    free = _export(
        model,
        x,
        tmp_path / "f.onnx",
        attention_max_score_elements=400,
        serialize_chunks=False,
    )
    assert _ops(free).count("Attention") == 3 and "IsNaN" not in _ops(free)


def test_causal_and_masked_calls_are_never_split_and_stay_correct(tmp_path):
    torch.manual_seed(2)
    for tag, model in (("causal", _Attn(causal=True)), ("masked", _Attn(masked=True))):
        model.eval()
        x = torch.randn(2, 12, 16)
        with torch.no_grad():
            want = model(x).numpy()
        proto = _export(
            model, x, tmp_path / f"{tag}.onnx", attention_max_score_elements=400
        )
        assert _ops(proto).count("Attention") == 1, tag
        np.testing.assert_allclose(
            _run(tmp_path / f"{tag}.onnx", x), want, atol=1e-5, rtol=1e-5
        )


def test_below_opset_23_attention_stays_decomposed(tmp_path):
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    proto = _export(model, x, tmp_path / "a.onnx", opset_version=20)
    assert "Attention" not in _ops(proto) and "Softmax" in _ops(proto)
    with pytest.raises(ValueError, match="opset_version"):
        _export(model, x, tmp_path / "b.onnx", opset_version=17)


# --- chunk_module_batches -------------------------------------------------


class _FF(torch.nn.Sequential):
    def __init__(self, d=8):
        super().__init__(
            torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d)
        )


class _Block(torch.nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d)
        self.ff = _FF(d)

    def forward(self, x):
        return x + self.ff(self.norm(x))


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = _Block(), _Block()

    def forward(self, x):
        return self.b(self.a(x))


def test_chunking_is_exact_and_bounded_and_restored():
    torch.manual_seed(5)
    net = _Net().eval()
    x = torch.randn(20, 6, 8)
    with torch.no_grad():
        want = net(x)
    # per-item hidden = 6 rows * 32 width = 192; budget 700 -> chunk of 3 items
    with et.chunk_module_batches(net, ["_Block"], max_elements=700) as names:
        assert names == ["a", "b"]  # outermost matches; inner _FF not re-wrapped
        seen = []
        net.a.ff.forward = lambda t, f=net.a.ff.forward: (
            seen.append(t.shape[0]),
            f(t),
        )[1]
        with torch.no_grad():
            got = net(x)
        assert max(seen) == 3 and len(seen) == 7  # 20 items in chunks of 3
        del net.a.ff.forward
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
    assert "forward" not in net.a.__dict__ and "forward" not in net.b.__dict__


def test_position_wise_selector_and_no_chunk_when_small():
    net = _Net().eval()
    with et.chunk_module_batches(net, [et.position_wise], max_elements=10**9) as names:
        assert names == ["a.ff", "b.ff"]
        x = torch.randn(4, 3, 8)
        with torch.no_grad():
            assert torch.allclose(net(x), _Net.forward(net, x))


def test_auto_dim_chunks_a_position_wise_module_with_a_unit_batch():
    """An MLP whose leading dim is 1 (DeFormer's bottleneck: [1, K, Fr, T, C])
    must still be chunked -- along its largest token axis."""
    torch.manual_seed(8)
    net = _Net().eval()
    x = torch.randn(1, 3, 40, 8)
    with torch.no_grad():
        want = net(x)
    seen = []
    with et.chunk_module_batches(net, [("_Block", "auto")], max_elements=700):
        net.a.ff.forward = lambda t, f=net.a.ff.forward: (
            seen.append(tuple(t.shape)),
            f(t),
        )[1]
        with torch.no_grad():
            got = net(x)
        del net.a.ff.forward
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
    assert all(s[0] == 1 and s[1] == 3 and s[2] < 40 for s in seen)
    # dim 0 (the default) cannot split a unit batch: the full tensor is seen
    seen.clear()
    with et.chunk_module_batches(net, ["_Block"], max_elements=700):
        net.a.ff.forward = lambda t, f=net.a.ff.forward: (
            seen.append(tuple(t.shape)),
            f(t),
        )[1]
        with torch.no_grad():
            net(x)
        del net.a.ff.forward
    assert seen[0][2] == 40


def test_chunked_export_matches_and_keeps_its_ordering_edges(tmp_path):
    torch.manual_seed(6)
    net = _Net().eval()
    x = torch.randn(20, 6, 8)
    with torch.no_grad():
        want = net(x).numpy()
    plain = _export(net, x, tmp_path / "plain.onnx")
    kw = {"chunk_modules": ["_Block"], "max_activation_elements": 700}
    on = _export(net, x, tmp_path / "on.onnx", **kw)
    off = _export(net, x, tmp_path / "off.onnx", serialize_chunks=False, **kw)
    assert len(on.graph.node) > len(plain.graph.node)
    assert _ops(on).count("IsNaN") > 0 and _ops(off).count("IsNaN") == 0
    for name in ("plain", "on", "off"):
        np.testing.assert_allclose(
            _run(tmp_path / f"{name}.onnx", x), want, atol=1e-5, rtol=1e-5
        )


def test_optimize_false_skips_torchs_graph_optimizer_but_stays_correct(tmp_path):
    torch.manual_seed(9)
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    with torch.no_grad():
        want = model(x).numpy()
    on = _export(model, x, tmp_path / "on.onnx")
    off = _export(model, x, tmp_path / "off.onnx", optimize=False)
    assert len(off.graph.node) >= len(on.graph.node)  # nothing folded or rewritten
    np.testing.assert_allclose(
        _run(tmp_path / "off.onnx", x), want, atol=1e-5, rtol=1e-5
    )


class _Fuse(torch.nn.Module):
    """forward(x, skip): rows of x and skip are paired (a skip connection)."""

    def __init__(self, d=8):
        super().__init__()
        self.proj = torch.nn.Linear(2 * d, 4 * d)
        self.out = torch.nn.Linear(4 * d, d)

    def forward(self, x, skip, scale=1.0):
        return self.out(torch.relu(self.proj(torch.cat([x, skip], dim=-1)))) * scale


def test_paired_tensor_args_are_sliced_together():
    torch.manual_seed(11)
    net, shared = _Fuse().eval(), torch.randn(5, 8)  # shared: leading extent != n
    x, skip = torch.randn(12, 6, 8), torch.randn(12, 6, 8)
    with torch.no_grad():
        want = net(x, skip, scale=2.0)
    seen = []
    orig = net.forward
    net.forward = lambda a, b, scale=1.0: (
        seen.append((a.shape[0], b.shape[0])),
        orig(a, b, scale),
    )[1]
    # per-item 6 rows * 32 width = 192; budget 400 -> chunk of 2 items
    with et.chunk_module_batches(_Holder(net), [("net", 0)], max_elements=400):
        with torch.no_grad():
            got = _Holder(net)(x, skip)
    net.forward = orig
    assert seen and all(a == b for a, b in seen) and max(a for a, _ in seen) == 2
    torch.testing.assert_close(got, net(x, skip, scale=2.0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)
    assert shared.shape[0] == 5  # unused: a non-matching tensor would be passed whole


class _Holder(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, skip):
        return self.net(x, skip, scale=2.0)


# --- dynamic axes ---------------------------------------------------------


def _dims(proto, name):
    vi = next(
        v for v in list(proto.graph.input) + list(proto.graph.output) if v.name == name
    )
    return [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]


def test_dynamic_batch_and_time_on_the_stft_istft_model(tmp_path):
    torch.manual_seed(12)
    model = _SpecModel().eval()
    proto = _export(
        model,
        torch.randn(2, 400),
        tmp_path / "m.onnx",
        dynamic_axes={"x": {0: "batch", 1: "time"}},
    )
    assert _dims(proto, "x") == ["batch", "time"]  # named, not s27-style symbols
    assert _dims(proto, "y")[0] == "batch"
    for shape in ((1, 400), (5, 656), (3, 1000)):
        x = torch.randn(*shape)
        with torch.no_grad():
            want = model(x).numpy()
        np.testing.assert_allclose(
            _run(tmp_path / "m.onnx", x), want, atol=2e-4, rtol=2e-4
        )


def test_dynamic_batch_and_sequence_on_attention(tmp_path):
    torch.manual_seed(13)
    model = _Attn().eval()
    proto = _export(
        model,
        torch.randn(2, 12, 16),
        tmp_path / "a.onnx",
        dynamic_axes={"x": {0: "batch", 1: "seq"}},
    )
    assert (
        _dims(proto, "x") == ["batch", "seq", 16]
        and _ops(proto).count("Attention") == 1
    )
    for shape in ((1, 12, 16), (4, 20, 16)):
        x = torch.randn(*shape)
        with torch.no_grad():
            want = model(x).numpy()
        np.testing.assert_allclose(
            _run(tmp_path / "a.onnx", x), want, atol=1e-5, rtol=1e-5
        )


def test_chunking_skips_dynamic_dims_with_a_warning_and_keeps_them_dynamic(tmp_path):
    """Without this the chunk loop would pin the batch to the example size (the export
    'succeeds', then the graph rejects any other batch)."""
    torch.manual_seed(14)
    net = _Net().eval()
    with pytest.warns(UserWarning, match="NOT chunked"):
        proto = _export(
            net,
            torch.randn(20, 6, 8),
            tmp_path / "n.onnx",
            dynamic_axes={"x": {0: "batch"}},
            chunk_modules=["_Block"],
            max_activation_elements=700,
        )
    assert _dims(proto, "x") == ["batch", 6, 8] and "IsNaN" not in _ops(proto)
    for batch in (20, 9):
        x = torch.randn(batch, 6, 8)
        with torch.no_grad():
            want = net(x).numpy()
        np.testing.assert_allclose(
            _run(tmp_path / "n.onnx", x), want, atol=1e-5, rtol=1e-5
        )


def test_a_model_that_pins_a_dimension_is_reported_not_silently_specialized(tmp_path):
    class Fixed(torch.nn.Module):
        def forward(self, x):
            assert x.shape[-1] == 64, "length is part of the architecture"
            return x * 2

    with pytest.raises(ValueError, match="fixes axis 1 of input .x. .*fixed to 64"):
        _export(
            Fixed(),
            torch.randn(2, 64),
            tmp_path / "f.onnx",
            dynamic_axes={"x": {1: "time"}},
        )


def test_dynamic_axes_argument_validation(tmp_path):
    model, x = _Attn().eval(), torch.randn(2, 12, 16)
    with pytest.raises(ValueError, match="unknown inputs"):
        _export(model, x, tmp_path / "a.onnx", dynamic_axes={"nope": {0: "b"}})
    with pytest.raises(ValueError, match="either dynamic_axes or dynamic_shapes"):
        _export(
            model,
            x,
            tmp_path / "b.onnx",
            dynamic_axes={"x": {0: "b"}},
            dynamic_shapes=({0: torch.export.Dim("b")},),
        )
    with pytest.raises(
        ValueError, match="batch_loop=True already makes axis 0 dynamic"
    ):
        _export(
            model, x, tmp_path / "c.onnx", dynamic_axes={"x": {0: "b"}}, batch_loop=True
        )
