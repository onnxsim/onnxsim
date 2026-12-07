"""PLaMo 3 Translate 2B decoding with every decoder layer a program of ours (attn_long_verify.program(layer=True): one
token a pass, the 2048-slot caches in each layer graph's own input, streamed from DDR head by head), the LM head and the
embeddings from an export of ../plamo3/plamo3_npu.py (its head.blob and embed.npy).

  build: the 24 layer blobs from the checkpoint (per-output-column int8 weights, as real_layer_verify.py), into OUT.
  run:   ../plamo3/plamo3_npu.py's run() (prompt, greedy decoding, timing, --check against the fp32 reference) on them.

Each pass writes the token's hidden state, cos and sin of its position into a layer's input, runs it, and writes the
token's k row and v column (v^T is the cache's layout) into the caches there and opens the slot in q x k^T's table (the
bias of its record goes from -inf to 0): nothing else crosses per token.

Usage: NPU_COMPILER_SRC=... python plamo_decode.py build CHECKPOINT OUT
       NPU_COMPILER_SRC=... TOKENIZER_PYTHON=... python plamo_decode.py run CHECKPOINT OUT HEAD_DIR [--text ...] [--check]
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
L, S = RL.L, RL.S
Cn = L - S


def build(checkpoint, out):
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="plamo_decode_")
    rng = np.random.default_rng(0)
    skeleton, _, kern = A.setup(work, rng)
    LV.mlp_setup(work, rng, {}, kern)
    AL.shaped(work, kern, S, L)
    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731
    Fh = LV.F // 2
    for i in range(model.L):
        path = os.path.join(out, "ours%02d.blob" % i)
        if os.path.exists(path):
            continue
        t = time.time()
        w = RL.layer_weights(model, i)
        model._cache.clear()
        kern.update(q_qkv=q(w["Wqkv"], w["sqkv"]), q_o=q(w["Wo"], w["so"]), q_gu=q(w["Wgu"], w["sgu"]),
                    q_d0=q(w["Wd"][:Fh], w["sd"]), q_d1=q(w["Wd"][Fh:], w["sd"]))
        blob, tk_table, _ = AL.program(skeleton, S, Cn, w, kern, per_head=True, layer=True)
        bias = np.full(L, -np.inf, np.float32)
        bias[:S] = 0  # the token itself; cache slots open as they fill
        with open(path + ".part", "wb") as f:
            f.write(blob)
        os.replace(path + ".part", path)
        with open(os.path.join(out, "table%02d.bin" % i), "wb") as f:
            f.write(tk_table(bias))
        print("layer %d built in %.0f s, %.0f MB" % (i, time.time() - t, len(blob) / 2**20), flush=True)
    offs, head, size = AL.layout(S, Cn)
    json.dump({"layers": model.L, "pattern": model.pattern, "offs": offs, "size": size}, open(os.path.join(out, "ours.json"), "w"))


class Ours:
    """plamo3_npu.Npu's interface (feed(), meta, layer_s) on our layer programs."""

    def __init__(self, out, head_dir, checkpoint, turbo=False):
        import zenpu

        meta = json.load(open(os.path.join(out, "ours.json")))
        self.meta = {"rows": 1, "cache_len": Cn, "layers": meta["layers"]}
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
            self.layers.append(g)
            self.raw.append(raw)
            self.y.append(next(iter(g.outputs.values())).reshape(-1))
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
        if len(tokens) != 1 or self.pos >= Cn:
            raise ValueError("one token a pass, at most %d positions" % Cn)
        pos, e = self.pos, 2
        x = np.asarray(self.embed[tokens[0]], np.float32).reshape(1, H).astype(np.float16)
        tables = {}
        for full, (inv, conc) in self.rope.items():
            ang = np.concatenate([pos * inv, pos * inv])[None]
            tables[full] = ((np.cos(ang) * conc).astype(np.float16), (np.sin(ang) * conc).astype(np.float16))
        for i, g in enumerate(self.layers):
            cos, sin = tables[(i + 1) % self.pattern == 0]
            self.put(i, "x", x)
            self.put(i, "cos", cos)
            self.put(i, "sin", sin)
            t = time.perf_counter()
            g.run()
            self.layer_s[i] += time.perf_counter() - t
            y = self.y[i]
            x = y[:H].reshape(1, H).copy()
            k = y[H:H + NKV * HD].reshape(NKV, HD)
            v = y[H + NKV * HD:H + 2 * NKV * HD].reshape(NKV, HD)
            kc = self.raw[i][self.offs["kc"]:self.offs["kc"] + NKV * Cn * HD * e].view(np.float16).reshape(NKV, Cn, HD)
            vtc = self.raw[i][self.offs["vtc"]:self.offs["vtc"] + NKV * HD * Cn * e].view(np.float16).reshape(NKV, HD, Cn)
            kc[:, pos] = k
            vtc[:, :, pos] = v
            tk = self.raw[i][self.offs["tk"]:self.offs["tk"] + NKV * L * 16].view(np.float32).reshape(NKV, L, 4)
            tk[:, S + pos, 3] = 0.0  # the slot's bias: open
        self.pos += 1
        self.head.view("hidden", (1, H))[...] = x.astype(np.float32)
        self.head.run()
        return [self.head.view("logits", (-1,)).copy()]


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
    a = ap.parse_args()
    if a.what == "build":
        build(a.checkpoint, a.out)
        return
    P.Npu = lambda out, turbo: Ours(out, a.head_dir, a.checkpoint, turbo)  # plamo3_npu.run() on our programs
    P.run(a.checkpoint, a.out, a.text, a.target, a.max_new, False, a.check)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
