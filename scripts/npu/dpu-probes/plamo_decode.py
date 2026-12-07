"""PLaMo 3 Translate 2B decoding with every decoder layer a program of ours (attn_long_verify.program(layer=True): a
block of --rows tokens a pass (4: the prompt 4 tokens a pass, a generated token a block of one real row; a pass costs
the same as one of 1 row), the 2048-slot caches in each layer graph's own input, streamed from DDR head by head), the LM head and the
embeddings from an export of ../plamo3/plamo3_npu.py (its head.blob and embed.npy).

  build: the 24 layer blobs from the checkpoint (per-output-column int8 weights, as real_layer_verify.py), into OUT.
  run:   ../plamo3/plamo3_npu.py's run() (prompt, greedy decoding, timing, --check against the fp32 reference) on them.

Each pass writes the token's hidden state into the first layer's input and cos and sin of its position into every
layer's, runs the 24 layers as one submit (one command list, each layer's output hidden state copied into the next one's
input on the device; --no-chain: a submit a layer, the host passing it on), then writes each layer's k row and v column
(v^T is the cache's layout) into the caches there and opens the slot in q x k^T's table (the bias of its record goes
from -inf to 0): nothing else crosses per token.

Usage: NPU_COMPILER_SRC=... python plamo_decode.py build CHECKPOINT OUT [--rows 4] [--int4 QDIR]
       NPU_COMPILER_SRC=... TOKENIZER_PYTHON=... python plamo_decode.py run CHECKPOINT OUT HEAD_DIR [--text ...] [--check]
           [--turbo] [--no-chain]
"""
import argparse
import json
import os
import sys
import tempfile
import time

import attn_layer_verify as A
import attn_long_verify as AL
import chain_decode as C
import layer_verify as LV
import numpy as np
import real_layer_verify as RL

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plamo3"))
import plamo3_npu as P  # noqa: E402
import plamo3_reference as R  # noqa: E402  (on the path through plamo3_npu)

H, NKV, HD = A.H, A.NKV, A.HD
L = RL.L


def int4_chunks():
    """{layer: (K, output channels a task)} of the int4 layers: LB.chunk()'s int4 sizes, twice the int8 ones but for qkv,
    whose chunk stays one head (written head-major)."""
    Hd, LB = LV.F // 2, LV.LB
    return {"qkv": (H, HD), "o": (A.NH * HD, LB.chunk(A.NH * HD, H, int4=True)), "gu": (H, LB.chunk(H, 2 * LV.F, int4=True)),
            "dh": (Hd, LB.chunk(Hd, H, int4=True))}


def build(checkpoint, out, S, int4=None):
    """`int4`: a directory of GPTQ codes (plamo3_gptq.py --group 0: NN.npz of qkv, o, gu, d codes [N, K] in -8 .. 7 and
    per-column scales), for int4 layers (palette tasks); else per-column int8 from the checkpoint."""
    Cn = L - S
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="plamo_decode_")
    rng = np.random.default_rng(0)
    skeleton, _, kern = A.setup(work, rng)
    LV.mlp_setup(work, rng, {}, kern)
    AL.shaped(work, kern, S, L)
    if int4:
        for name, (Kin, c) in int4_chunks().items():
            kern[name] = LV.MLP.linear_template4(work, 4, Kin, c, rng)
    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731
    Fh = LV.F // 2
    for i in range(model.L):
        path = os.path.join(out, "ours%02d.blob" % i)
        if os.path.exists(path):
            continue
        t = time.time()
        if int4:
            w = RL.gains(model, i)
            z = np.load(os.path.join(int4, "%02d.npz" % i))
            q4 = lambda codes, s: {"weights": codes.reshape(codes.shape[0], codes.shape[1], 1, 1), "w_scale": s[0].astype(np.float32),  # noqa: E731
                                   "bias": None}
            kern.update(q_qkv=q4(z["qkv_q"], z["qkv_s"]), q_o=q4(z["o_q"], z["o_s"]), q_gu=q4(z["gu_q"], z["gu_s"]),
                        q_d0=q4(np.ascontiguousarray(z["d_q"][:, :Fh]), z["d_s"]), q_d1=q4(np.ascontiguousarray(z["d_q"][:, Fh:]), z["d_s"]))
        else:
            w = RL.layer_weights(model, i)
            kern.update(q_qkv=q(w["Wqkv"], w["sqkv"]), q_o=q(w["Wo"], w["so"]), q_gu=q(w["Wgu"], w["sgu"]),
                        q_d0=q(w["Wd"][:Fh], w["sd"]), q_d1=q(w["Wd"][Fh:], w["sd"]))
        model._cache.clear()
        blob, tk_table, _ = AL.program(skeleton, S, Cn, w, kern, per_head=True, layer=True)
        bias = np.full(L, -np.inf, np.float32)
        bias[:S] = 0  # the block's own rows (the mask orders them); cache slots open as they fill
        with open(path + ".part", "wb") as f:
            f.write(blob)
        os.replace(path + ".part", path)
        with open(os.path.join(out, "table%02d.bin" % i), "wb") as f:
            f.write(tk_table(bias))
        print("layer %d built in %.0f s, %.0f MB" % (i, time.time() - t, len(blob) / 2**20), flush=True)
    offs, head, size = AL.layout(S, Cn)
    json.dump({"layers": model.L, "pattern": model.pattern, "offs": offs, "size": size, "rows": S}, open(os.path.join(out, "ours.json"), "w"))


class Ours:
    """plamo3_npu.Npu's interface (feed(), meta, layer_s) on our layer programs."""

    def __init__(self, out, head_dir, checkpoint, turbo=False, chain=True):
        import zenpu

        meta = json.load(open(os.path.join(out, "ours.json")))
        self.S = S = meta.get("rows", 1)
        self.Cn = Cn = L - S
        self.meta = {"rows": S, "cache_len": Cn, "layers": meta["layers"]}
        self.offs, self.pattern = meta["offs"], meta["pattern"]
        dev = zenpu.Device(turbo=turbo)
        self.layers, self.raw, self.y = [], [], []
        for i in range(meta["layers"]):
            with open(os.path.join(out, "ours%02d.blob" % i), "rb") as f:
                g = dev.graph(f.read())
            raw = next(iter(g.inputs.values())).reshape(-1).view(np.uint8)
            raw[...] = 0
            table = open(os.path.join(out, "table%02d.bin" % i), "rb").read()
            raw[self.offs["tk"]:self.offs["tk"] + len(table)] = np.frombuffer(table, np.uint8)
            if S > 1:  # causality inside the block, for every step (a padded row sees only itself and rows before it)
                mask = np.zeros((S, L), np.float16)
                mask[:, :S][np.triu(np.ones((S, S), bool), 1)] = -65504
                b = np.tile(mask, (A.G, 1)).view(np.uint8).reshape(-1)
                raw[self.offs["mask"]:self.offs["mask"] + len(b)] = b
            self.layers.append(g)
            self.raw.append(raw)
            self.y.append(next(iter(g.outputs.values())).reshape(-1))
        # with `chain`, a pass is one submit: the 24 layers in one command list, each layer's h2 copied into the next
        # one's x on the device (zenpu.Sequence); the host writes the caches after the pass
        self.seq = None
        if chain:
            self.seq = zenpu.Sequence(dev)
            for i, g in enumerate(self.layers):
                self.seq.execute(g)
                if i + 1 < len(self.layers):
                    self.seq.copy(self.raw[i + 1][self.offs["x"]:self.offs["x"] + S * H * 2], self.y[i][:S * H].view(np.uint8))
            self.seq.close()
        with open(os.path.join(head_dir, "head.blob"), "rb") as f:
            self.head = dev.graph(f.read())
        self.embed = np.load(os.path.join(head_dir, "embed.npy"), mmap_mode="r")
        ref = R.Plamo3Reference(R.load_config(checkpoint), None)
        self.rope = {False: (ref.inv_local, 1.0), True: (ref.inv_full, ref.conc)}
        self.pos = 0
        self.layer_s = np.zeros(len(self.layers))

    def put(self, i, name, arr, at=0):
        b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        self.raw[i][self.offs[name] + at:self.offs[name] + at + len(b)] = b

    def feed(self, tokens, logits_rows):
        """Up to `rows` tokens in one pass (the rest of the block padded with zeros); the logits after each of
        `logits_rows`."""
        S, Cn, n = self.S, self.Cn, len(tokens)
        if not 0 < n <= S or self.pos + n > Cn:
            raise ValueError("%d tokens at position %d: a pass holds %d, the cache %d" % (n, self.pos, S, Cn))
        pos, e = self.pos, 2
        x = np.zeros((S, H), np.float16)
        x[:n] = np.asarray(self.embed[np.asarray(tokens)], np.float32)
        tables = {}
        at = np.arange(pos, pos + S, dtype=np.float64)[:, None]
        for full, (inv, conc) in self.rope.items():
            ang = np.concatenate([at * inv, at * inv], -1)
            tables[full] = ((np.cos(ang) * conc).astype(np.float16), (np.sin(ang) * conc).astype(np.float16))
        for i, g in enumerate(self.layers):
            cos, sin = tables[(i + 1) % self.pattern == 0]
            self.put(i, "cos", cos)
            self.put(i, "sin", sin)
        if self.seq:
            self.put(0, "x", x)
            t = time.perf_counter()
            self.seq.run()
            self.layer_s[0] += time.perf_counter() - t
        for i, g in enumerate(self.layers):
            if not self.seq:
                self.put(i, "x", x)
                t = time.perf_counter()
                g.run()
                self.layer_s[i] += time.perf_counter() - t
            y = self.y[i]
            x = y[:S * H].reshape(S, H).copy()
            k = y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD)
            v = y[S * H + NKV * S * HD:S * H + 2 * NKV * S * HD].reshape(NKV, S, HD)
            kc = self.raw[i][self.offs["kc"]:self.offs["kc"] + NKV * Cn * HD * e].view(np.float16).reshape(NKV, Cn, HD)
            vtc = self.raw[i][self.offs["vtc"]:self.offs["vtc"] + NKV * HD * Cn * e].view(np.float16).reshape(NKV, HD, Cn)
            kc[:, pos:pos + n] = k[:, :n]
            vtc[:, :, pos:pos + n] = v[:, :n].transpose(0, 2, 1)
            tk = self.raw[i][self.offs["tk"]:self.offs["tk"] + NKV * L * 16].view(np.float32).reshape(NKV, L, 4)
            tk[:, S + pos:S + pos + n, 3] = 0.0  # the slots' bias: open
        self.pos += n
        logits = []
        for r in logits_rows:
            self.head.view("hidden", (1, H))[...] = x[r:r + 1].astype(np.float32)
            self.head.run()
            logits.append(self.head.view("logits", (-1,)).copy())
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "run"])
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("head_dir", nargs="?")
    ap.add_argument("--text", default="The weather is nice today, so let's go for a walk in the park.")
    ap.add_argument("--target", default="Japanese")
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rows", type=int, default=4, help="build: tokens a pass (1 or 4)")
    ap.add_argument("--int4", help="build: a directory of GPTQ codes (int4 layers)")
    ap.add_argument("--turbo", action="store_true", help="run: the driver's turbo mode (NPU_TURBO)")
    ap.add_argument("--no-chain", action="store_true", help="run: one submit a layer, the host passing h2 on")
    a = ap.parse_args()
    if a.what == "build":
        build(a.checkpoint, a.out, a.rows, a.int4)
        return
    P.Npu = lambda out, turbo: Ours(out, a.head_dir, a.checkpoint, turbo, not a.no_chain)  # plamo3_npu.run() on our programs
    P.run(a.checkpoint, a.out, a.text, a.target, a.max_new, a.turbo, a.check)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
