"""GPTQ for PLaMo 3's int4 layer matrices, group-wise (one fp32 scale per group of G input columns and output channel).

The output is what plamo3_onnx.build_block(qsource=...) and export_chunks.py --qdir read: per layer <i>.npz with
<key>_q (int8 codes [out, in], -8..7) and <key>_s (fp32 scales [in / G, out]) for key in qkv, o, gu, d.

  plamo3_gptq.py CHECKPOINT OUT_DIR [--ncal 8192] [--group 128 | 0 for one scale per output channel] [--text FILE ...]
      [--ids IDS.npy] [--device cuda]

--device cuda runs the layer forward, the Hessians and GPTQ in torch (float64 for GPTQ, as the numpy path) with 4 CPU
threads; the numpy path uses every core. --ids gives the calibration token ids already tokenized (--save-ids writes them),
for a Python without the tokenizer's dependencies.

Calibration inputs are the fp32 reference's activations on the given text files (tokenized with the model's tokenizer:
tokenizer.jsonl + tokenization_plamo.py from the checkpoint directory), in independent 256-token chunks. Each layer is
quantized on its own fp32 inputs (not sequentially on quantized activations).
"""

import argparse
import importlib.util
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plamo3_reference as R  # noqa: E402

MATS = {
    "qkv": "mixer.qkv_proj.weight",
    "o": "mixer.o_proj.weight",
    "gu": "mlp.gate_up_proj.weight",
    "d": "mlp.down_proj.weight",
}


def layer_capture(m, i, h):
    """Plamo3Reference.layer with the inputs of the four matmuls returned. Returns (out, {key: input [T, in]})."""
    cap = {}
    p = f"model.layers.layers.{i}."
    full = (i + 1) % m.pattern == 0
    T = h.shape[0]
    res = h
    x = m.rms(h, m.w(p + "pre_mixer_norm.weight"), 1.0)
    cap["qkv"] = x
    qkv = x @ m.w(p + "mixer.qkv_proj.weight").T
    q_dim, k_dim = m.nh * m.hd, m.nkv * m.hd
    q = qkv[:, :q_dim].reshape(T, m.nh, m.hd).transpose(1, 0, 2)
    k = qkv[:, q_dim : q_dim + k_dim].reshape(T, m.nkv, m.hd).transpose(1, 0, 2)
    v = qkv[:, q_dim + k_dim :].reshape(T, m.nkv, m.hd).transpose(1, 0, 2)
    q = m.rms(q, m.w(p + "mixer.q_norm.weight"), 1.0)
    k = m.rms(k, m.w(p + "mixer.k_norm.weight"), 1.0)
    pos = np.arange(T)
    q = m.rope(q, pos, full)
    k = m.rope(k, pos, full)
    g = m.nh // m.nkv
    k = np.repeat(k, g, axis=0)
    v = np.repeat(v, g, axis=0)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(m.hd)
    s = s + np.triu(np.full((T, T), -np.inf, np.float32), 1)[None]
    s = s - s.max(-1, keepdims=True)
    pr = np.exp(s)
    pr = pr / pr.sum(-1, keepdims=True)
    att = (pr @ v).transpose(1, 0, 2).reshape(T, q_dim)
    cap["o"] = att
    o = att @ m.w(p + "mixer.o_proj.weight").T
    o = m.rms(o, m.w(p + "post_mixer_norm.weight"), 0.2)
    h = res + o
    res = h
    x = m.rms(h, m.w(p + "pre_mlp_norm.weight"), 1.0)
    cap["gu"] = x
    gu = x @ m.w(p + "mlp.gate_up_proj.weight").T
    a = gu[:, : m.I] / (1 + np.exp(-gu[:, : m.I])) * gu[:, m.I :]
    cap["d"] = a
    mo = a @ m.w(p + "mlp.down_proj.weight").T
    mo = m.rms(mo, m.w(p + "post_mlp_norm.weight"), 0.2**1.5)
    return res + mo, cap


def layer_capture_torch(m, i, h, dev):
    """layer_capture in torch on `dev`: h [T, H] float32 tensor. Returns (out, {key: input [T, in]}), tensors."""
    import torch

    def w(name):
        return torch.from_numpy(m.w(name)).to(dev)

    def rms(x, gain, offset):
        v = (x.double() ** 2).mean(-1, keepdim=True)
        return (x * (1.0 / torch.sqrt(v + R.EPS)) * (offset + gain)).float()

    def rope(x, full):
        inv = m.inv_full if full else m.inv_local
        conc = m.conc if full else 1.0
        freqs = np.outer(np.arange(x.shape[1], dtype=np.float64), inv)
        emb = np.concatenate([freqs, freqs], axis=-1)
        cos = torch.from_numpy((np.cos(emb) * conc).astype(np.float32)).to(dev)
        sin = torch.from_numpy((np.sin(emb) * conc).astype(np.float32)).to(dev)
        half = x.shape[-1] // 2
        rot = torch.cat([-x[..., half:], x[..., :half]], -1)
        return x * cos[None] + rot * sin[None]

    cap = {}
    p = f"model.layers.layers.{i}."
    full = (i + 1) % m.pattern == 0
    T = h.shape[0]
    res = h
    x = rms(h, w(p + "pre_mixer_norm.weight"), 1.0)
    cap["qkv"] = x
    qkv = x @ w(p + "mixer.qkv_proj.weight").T
    q_dim, k_dim = m.nh * m.hd, m.nkv * m.hd
    q = qkv[:, :q_dim].reshape(T, m.nh, m.hd).transpose(0, 1)
    k = qkv[:, q_dim : q_dim + k_dim].reshape(T, m.nkv, m.hd).transpose(0, 1)
    v = qkv[:, q_dim + k_dim :].reshape(T, m.nkv, m.hd).transpose(0, 1)
    q = rope(rms(q, w(p + "mixer.q_norm.weight"), 1.0), full)
    k = rope(rms(k, w(p + "mixer.k_norm.weight"), 1.0), full)
    g = m.nh // m.nkv
    k = k.repeat_interleave(g, 0)
    v = v.repeat_interleave(g, 0)
    sc = q @ k.transpose(1, 2) / np.sqrt(m.hd)
    sc = sc + torch.triu(torch.full((T, T), float("-inf"), device=dev), 1)[None]
    att = torch.softmax(sc, -1) @ v
    att = att.transpose(0, 1).reshape(T, q_dim)
    cap["o"] = att
    o = rms(att @ w(p + "mixer.o_proj.weight").T, w(p + "post_mixer_norm.weight"), 0.2)
    h = res + o
    res = h
    x = rms(h, w(p + "pre_mlp_norm.weight"), 1.0)
    cap["gu"] = x
    gu = x @ w(p + "mlp.gate_up_proj.weight").T
    a = torch.nn.functional.silu(gu[:, : m.I]) * gu[:, m.I :]
    cap["d"] = a
    mo = rms(
        a @ w(p + "mlp.down_proj.weight").T, w(p + "post_mlp_norm.weight"), 0.2**1.5
    )
    return res + mo, cap


def gptq_int4_group_torch(W, H, G, dev, damp=0.01):
    """gptq_int4_group in torch float64 on `dev`; the same steps."""
    import torch

    W = torch.as_tensor(W, dtype=torch.float64, device=dev).clone()
    out, cols = W.shape
    assert cols % G == 0
    H = torch.as_tensor(H, dtype=torch.float64, device=dev).clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += (
        damp
        * torch.mean(torch.diag(H))
        * torch.eye(cols, dtype=torch.float64, device=dev)
    )
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )
    Q = torch.zeros_like(W)
    scales = torch.zeros((cols // G, out), dtype=torch.float64, device=dev)
    for g0 in range(0, cols, G):
        g1 = g0 + G
        s = W[:, g0:g1].abs().amax(dim=1) / 7.0
        s[s == 0] = 1.0
        scales[g0 // G] = s
        W1 = W[:, g0:g1]
        Err = torch.zeros((out, G), dtype=torch.float64, device=dev)
        Hi = Hinv[g0:g1, g0:g1]
        for b0 in range(0, G, LAZY):
            b1 = min(b0 + LAZY, G)
            for i in range(b0, b1):
                w = W1[:, i]
                q = torch.clamp(torch.round(w / s), -8, 7) * s
                Q[:, g0 + i] = q
                err = (w - q) / Hi[i, i]
                Err[:, i] = err
                W1[:, i:b1] -= err[:, None] * Hi[i, i:b1][None, :]
            W1[:, b1:] -= Err[:, b0:b1] @ Hi[b0:b1, b1:]
        W[:, g1:] -= Err @ Hinv[g0:g1, g1:]
    codes = torch.clamp(
        torch.round(Q.reshape(out, cols // G, G) / scales.T[:, :, None]), -8, 7
    ).reshape(out, cols)
    return codes.to(torch.int8).cpu().numpy(), scales.float().cpu().numpy()


LAZY = 128


def gptq_int4_group(W, H, G=128, damp=0.01):
    """W [out, in] (reference layout), H [in, in] = sum of X^T X over the inputs. Returns (codes [out, in] int8,
    scales [in / G, out] fp32). A group's scale is set at the group's start from the weights the earlier groups' error
    has already been propagated into (GPTQ's group-wise variant)."""
    W = W.astype(np.float64).copy()
    out, cols = W.shape
    assert cols % G == 0
    H = H.astype(np.float64).copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H[np.diag_indices(cols)] += damp * np.mean(np.diag(H))
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T
    Q = np.zeros_like(W)
    scales = np.zeros((cols // G, out), np.float64)
    for g0 in range(0, cols, G):
        g1 = g0 + G
        s = np.abs(W[:, g0:g1]).max(axis=1) / 7.0
        s[s == 0] = 1.0
        scales[g0 // G] = s
        W1 = W[:, g0:g1]
        Err = np.zeros((out, G))
        Hi = Hinv[g0:g1, g0:g1]
        # lazy updates in blocks of LAZY columns (as in the GPTQ paper): the same arithmetic, a block's error reaching the
        # group's later columns in one product; a group of at most LAZY columns is one block
        for b0 in range(0, G, LAZY):
            b1 = min(b0 + LAZY, G)
            for i in range(b0, b1):
                w = W1[:, i]
                q = np.clip(np.round(w / s), -8, 7) * s
                Q[:, g0 + i] = q
                err = (w - q) / Hi[i, i]
                Err[:, i] = err
                W1[:, i:b1] -= err[:, None] * Hi[i, i:b1][None, :]
            W1[:, b1:] -= Err[:, b0:b1] @ Hi[b0:b1, b1:]
        W[:, g1:] -= Err @ Hinv[g0:g1, g1:]
    codes = np.zeros((out, cols), np.int8)
    for g0 in range(0, cols, G):
        codes[:, g0 : g0 + G] = np.clip(
            np.round(Q[:, g0 : g0 + G] / scales[g0 // G][:, None]), -8, 7
        )
    return codes, scales.astype(np.float32)


def rtn_int4_group(W, G=128):
    out, cols = W.shape
    Wg = W.reshape(out, cols // G, G)
    s = np.abs(Wg).max(axis=2) / 7.0
    s[s == 0] = 1.0
    codes = (
        np.clip(np.round(Wg / s[:, :, None]), -8, 7).astype(np.int8).reshape(out, cols)
    )
    return codes, s.T.astype(np.float32)


def dequant_group(codes, scales, G=128):
    out, cols = codes.shape
    s = scales.T
    return (
        codes.astype(np.float32).reshape(out, cols // G, G) * s[:, :, None]
    ).reshape(out, cols)


def load_tokenizer(checkpoint):
    spec = importlib.util.spec_from_file_location(
        "tp", os.path.join(checkpoint, "tokenization_plamo.py")
    )
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    return tp.Plamo3Tokenizer(vocab_file=os.path.join(checkpoint, "tokenizer.jsonl"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--ncal", type=int, default=8192)
    ap.add_argument(
        "--group", type=int, default=128, help="0: one scale per output channel"
    )
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument(
        "--text", action="append", default=[], help="calibration text file (repeatable)"
    )
    ap.add_argument("--layers", default="0-23")
    ap.add_argument("--ids", help="calibration token ids (.npy) instead of --text")
    ap.add_argument(
        "--save-ids", help="write the calibration token ids (.npy) and stop"
    )
    ap.add_argument(
        "--device", default="cpu", help="cpu (numpy) or a torch device such as cuda"
    )
    ap.add_argument(
        "--head",
        action="store_true",
        help="also quantize lm_head (one scale per output row) from the final normed hidden states; "
        "--layers 24-23 runs the layers without quantizing them",
    )
    ap.add_argument(
        "--head-rows", type=int, default=16384, help="lm_head rows per GPTQ pass"
    )
    a = ap.parse_args()
    if a.ids:
        ids = np.load(a.ids)
    else:
        if not a.text:
            ap.error("give at least one --text calibration file, or --ids")
        tok = load_tokenizer(a.checkpoint)
        ids = []
        for f in a.text:
            with open(f, encoding="utf-8") as fh:
                ids += tok.encode(fh.read(), add_special_tokens=False)
            if len(ids) >= a.ncal:
                break
    ids = np.array(ids[: a.ncal], np.int64)
    if a.save_ids:
        np.save(a.save_ids, ids)
        return 0
    torch_dev = None if a.device == "cpu" else a.device
    if torch_dev:
        import torch

        torch.set_num_threads(4)
    chunks = [ids[i : i + a.chunk] for i in range(0, len(ids) - a.chunk + 1, a.chunk)]
    m = R.Plamo3Reference.from_checkpoint(a.checkpoint)
    emb = m.w("model.embed_tokens.weight")
    hs = [emb[c].astype(np.float32) for c in chunks]
    if torch_dev:
        hs = [torch.from_numpy(h).to(torch_dev) for h in hs]
    lo, hi = (int(x) for x in a.layers.split("-"))
    os.makedirs(a.out, exist_ok=True)
    for li in range(m.L):
        if li > hi:
            break
        t = time.time()
        H, outs = {}, []
        for h in hs:
            out, cap = (
                layer_capture_torch(m, li, h, torch_dev)
                if torch_dev
                else layer_capture(m, li, h)
            )
            outs.append(out)
            if li < lo:
                continue
            for k, x in cap.items():
                x64 = x.double() if torch_dev else x.astype(np.float64)
                H[k] = H.get(k, 0) + x64.T @ x64
        hs = outs
        m._cache.clear()  # one layer's float32 weights at a time
        if li < lo:
            continue
        res = {}
        for k, wname in MATS.items():
            W = m.w(f"model.layers.layers.{li}.{wname}")
            # --group 0: one scale per output channel over all inputs (per column of the [in, out] matrix)
            G = a.group or W.shape[1]
            if torch_dev:
                codes, s = gptq_int4_group_torch(W, H[k], G, torch_dev)
            else:
                codes, s = gptq_int4_group(W, H[k], G=G)
            res[k + "_q"], res[k + "_s"] = codes, s
        H = None
        np.savez(os.path.join(a.out, f"{li:02d}.npz"), **res)
        m._cache.clear()
        print(f"layer {li} in {time.time() - t:.1f}s", flush=True)
    if a.head:
        quantize_head(m, hs, a, torch_dev)
    return 0


def quantize_head(m, hs, a, torch_dev):
    """GPTQ of lm_head [vocab, H] on the final norm's outputs, rows in passes of --head-rows (each output row is
    quantized independently given H). Writes head.npz: q [vocab, H] codes and s [1, vocab]."""
    t = time.time()
    gain = m.w("model.norm.weight")
    H = 0
    for h in hs:
        x = h.cpu().numpy() if torch_dev else h
        x = R.Plamo3Reference.rms(x, gain, 1.0).astype(np.float64)
        H = H + x.T @ x
    W = m.w("lm_head.weight")
    qs, ss = [], []
    for r0 in range(0, W.shape[0], a.head_rows):
        Wr = W[r0 : r0 + a.head_rows]
        if torch_dev:
            q, sc = gptq_int4_group_torch(Wr, H, Wr.shape[1], torch_dev)
        else:
            q, sc = gptq_int4_group(Wr, H, G=Wr.shape[1])
        qs.append(np.asarray(q))
        ss.append(np.asarray(sc))
    np.savez(
        os.path.join(a.out, "head.npz"),
        q=np.concatenate(qs, 0),
        s=np.concatenate(ss, 1),
    )
    print(f"head in {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
