"""PLaMo 3 Translate 2B decoding with every decoder layer a program of ours (attn_long_verify.program(layer=True): a
block of --rows tokens a pass (4: the prompt 4 tokens a pass, a generated token a block of one real row; a pass costs
the same as one of 1 row), the caches in each layer graph's own input, streamed from DDR head by head), the LM head and
the embeddings from an export of ../plamo3/plamo3_npu.py (its head.blob and embed.npy).

  build: the 24 layer blobs from the checkpoint (per-output-column int8 weights, as real_layer_verify.py), into OUT.
  run:   ../plamo3/plamo3_npu.py's run() (prompt, greedy decoding, timing, --check against the fp32 reference) on them;
         --spec fills a generated token's block with prompt-lookup drafts (the same output in fewer passes).

The two kinds of layer (kv_slots.py): sliding-window layers attend over kv_slots.window_keys(rows) keys a pass (2064 at
4 rows: 2060 slots, a ring holding the 2047 positions the window needs before a pass, and more), so they decode without
end; full-attention layers (every 8th) over --context keys a pass in chunks of --chunk, slot = position: the maximum
context is --context - rows positions (4092 at the default 4096; 5120 is the most that fits on chip at 4 rows).

Each pass writes the token's hidden state, cos and sin of its position into the layers' inputs and the slots' q x k^T
table bias (and, for the window at 4 rows, the mask closing each row's oldest slots), runs the 24 layers as one submit (one
command list, each layer's output hidden state copied into the next one's input on the device; --no-chain: a submit a
layer, the host passing it on), then writes each layer's k row and v column (v^T is the cache's layout) into its slot:
nothing else crosses per token.

Usage: NPU_COMPILER_SRC=... python plamo_decode.py build CHECKPOINT OUT [--rows 4] [--int4 QDIR] [--context 4096]
       NPU_COMPILER_SRC=... TOKENIZER_PYTHON=... python plamo_decode.py run CHECKPOINT OUT HEAD_DIR [--text ... |
           --text-file F] [--check] [--turbo] [--no-chain] [--spec]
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
import kv_slots as KS
import layer_verify as LV
import numpy as np
import real_layer_verify as RL

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plamo3"))
import plamo3_npu as P  # noqa: E402
import plamo3_reference as R  # noqa: E402  (on the path through plamo3_npu)

H, NKV, HD = A.H, A.NKV, A.HD
L = RL.L  # keys a pass of every layer in builds before the window
CONTEXT, CHUNK = 4096, 1024  # keys a pass of the full-attention layers (the maximum context, less the block) and a chunk


def int4_chunks():
    """{layer: (K, output channels a task)} of the int4 layers: LB.chunk()'s int4 sizes, twice the int8 ones but for qkv,
    whose chunk stays one head (written head-major)."""
    Hd, LB = LV.F // 2, LV.LB
    return {"qkv": (H, HD), "o": (A.NH * HD, LB.chunk(A.NH * HD, H, int4=True)), "gu": (H, LB.chunk(H, 2 * LV.F, int4=True)),
            "dh": (Hd, LB.chunk(Hd, H, int4=True))}


def kinds(S, context, chunk):
    """{full: (L, chunk)}: the keys a pass of each kind of layer attends over, and the chunk its products take."""
    return {False: (KS.window_keys(S), None), True: (context, chunk)}


def build(checkpoint, out, S, int4=None, context=CONTEXT, chunk=CHUNK):
    """`int4`: a directory of GPTQ codes (plamo3_gptq.py --group 0: NN.npz of qkv, o, gu, d codes [N, K] in -8 .. 7 and
    per-column scales), for int4 layers (palette tasks); else per-column int8 from the checkpoint. Sliding-window layers
    attend over KS.window_keys(S) keys a pass (a ring of slots), full-attention layers over `context` keys in chunks of
    `chunk` (positions up to context - S)."""
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="plamo_decode_")
    rng = np.random.default_rng(0)
    skeleton, _, kern = A.setup(work, rng)
    LV.mlp_setup(work, rng, {}, kern)
    if int4:
        for name, (Kin, c) in int4_chunks().items():
            kern[name] = LV.MLP.linear_template4(work, 4, Kin, c, rng)
    kern_of = {}
    for full, (Lk, ck) in kinds(S, context, chunk).items():
        kern_of[full] = dict(kern)
        AL.shaped(work, kern_of[full], S, Lk, ck)
    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    q = lambda W, s: {"weights": W.T.reshape(W.shape[1], W.shape[0], 1, 1).copy(), "w_scale": s.astype(np.float32), "bias": None}  # noqa: E731
    Fh = LV.F // 2
    for i in range(model.L):
        path = os.path.join(out, "ours%02d.blob" % i)
        if os.path.exists(path):
            continue
        t = time.time()
        full = (i + 1) % model.pattern == 0
        Lk, ck = kinds(S, context, chunk)[full]
        kern = kern_of[full]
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
        blob, tk_table, end = AL.program(skeleton, S, Lk - S, w, kern, per_head=True, layer=True, chunk=ck)
        bias = np.full(Lk, -np.inf, np.float32)
        bias[:S] = 0  # the block's own rows (the mask orders them); cache slots open as they fill
        with open(path + ".part", "wb") as f:
            f.write(blob)
        os.replace(path + ".part", path)
        with open(os.path.join(out, "table%02d.bin" % i), "wb") as f:
            f.write(tk_table(bias))
        print("layer %d (%s, %d keys a pass) built in %.0f s, %.0f MB, on chip to 0x%x" % (
            i, "full" if full else "window", Lk, time.time() - t, len(blob) / 2**20, end), flush=True)
    meta = {"layers": model.L, "pattern": model.pattern, "rows": S, "window": KS.WINDOW, "kinds": {}}
    for full, (Lk, ck) in kinds(S, context, chunk).items():
        offs, head, size = AL.layout(S, Lk - S, ck)
        meta["kinds"]["full" if full else "window"] = {"L": Lk, "chunk": ck, "offs": offs, "size": size}
    json.dump(meta, open(os.path.join(out, "ours.json"), "w"))


class Ours:
    """plamo3_npu.Npu's interface (feed(), meta, layer_s) on our layer programs. Each kind of layer (sliding window,
    full attention) has its keys (kv_slots.Keys) and its slots (kv_slots.Slots: a ring for the window); every pass
    writes the slots' table bias (and, S > 1, the window's per-row mask) into each layer's input before it runs. With
    `chain`, a pass is one submit: the layers in one command list, each layer's h2 copied into the next one's x on the
    device (zenpu.Sequence); the host writes the caches after the pass."""

    def __init__(self, out, head_dir, checkpoint, turbo=False, chain=True):
        import zenpu

        meta = json.load(open(os.path.join(out, "ours.json")))
        self.S = S = meta.get("rows", 1)
        self.pattern = meta["pattern"]
        # a build before the window: every layer one program of L keys, slot = position
        kinds = meta.get("kinds") or {"full": {"L": L, "chunk": None, "offs": meta["offs"]}}
        self.kind = {}  # full -> (Keys, Slots, offs)
        for name, kd in kinds.items():
            keys = KS.Keys(S, kd["L"], kd["chunk"], HD)
            self.kind[name == "full"] = (keys, KS.Slots(S, keys.Cn, meta["window"] if name == "window" else None), kd["offs"])
        self.kind.setdefault(False, self.kind[True])
        self.meta = {"rows": S, "cache_len": self.kind[True][1].Cn, "layers": meta["layers"]}
        dev = zenpu.Device(turbo=turbo)
        self.layers, self.raw, self.y = [], [], []
        for i in range(meta["layers"]):
            keys, _, offs = self.kind[self.full(i)]
            with open(os.path.join(out, "ours%02d.blob" % i), "rb") as f:
                g = dev.graph(f.read())
            raw = next(iter(g.inputs.values())).reshape(-1).view(np.uint8)
            raw[...] = 0
            table = open(os.path.join(out, "table%02d.bin" % i), "rb").read()
            raw[offs["tk"]:offs["tk"] + len(table)] = np.frombuffer(table, np.uint8)
            if S > 1:  # causality inside the block, for every step (a padded row sees only itself and rows before it)
                mask = np.zeros((S, keys.chunk), np.float16)
                mask[:, :S][np.triu(np.ones((S, S), bool), 1)] = KS.FP16_MASK
                b = np.tile(mask, (A.G, 1)).view(np.uint8).reshape(-1)
                raw[offs["mask"]:offs["mask"] + len(b)] = b
            self.layers.append(g)
            self.raw.append(raw)
            self.y.append(next(iter(g.outputs.values())).reshape(-1))
        self.block_seen = None  # the block's causality as the masks hold it (lower triangle from the build)
        self.seq = None
        if chain:
            self.seq = zenpu.Sequence(dev)
            for i, g in enumerate(self.layers):
                self.seq.execute(g)
                if i + 1 < len(self.layers):
                    self.seq.copy(self.part(i + 1, "x", S * H, np.float16).view(np.uint8), self.y[i][:S * H].view(np.uint8))
            self.seq.close()
        self.head, self.head_rows = P.load_head(dev, head_dir)
        self.embed = np.load(os.path.join(head_dir, "embed.npy"), mmap_mode="r")
        ref = R.Plamo3Reference(R.load_config(checkpoint), None)
        self.rope = {False: (ref.inv_local, 1.0), True: (ref.inv_full, ref.conc)}
        self.pos = 0
        self.layer_s = np.zeros(len(self.layers))

    def full(self, i):
        return (i + 1) % self.pattern == 0

    def part(self, i, name, count, dtype):
        """Part `name` of layer i's input, `count` elements of `dtype`."""
        offs = self.kind[self.full(i)][2]
        return self.raw[i][offs[name]:offs[name] + count * np.dtype(dtype).itemsize].view(dtype)

    tree = True  # feed() takes `parents`: the block's rows as a tree of drafts

    def feed(self, tokens, logits_rows, keep=None, parents=None):
        """Up to `rows` tokens in one pass (the rest of the block padded with zeros); the logits after each of
        `logits_rows`. `keep(logits)`: how many of the tokens stay (all by default), or the rows that stay, in order (a
        path from row 0 down the tree). Every row's k and v go into its slot, but only the kept rows' slots open: a
        dropped row's slot holds a position no later pass sees, and is written again when its position comes (the
        window's ring has room for the block, KS.window_keys()).

        `parents` (row r's parent row, -1 for row 0; a chain by default): a tree of drafts. Row r sits at position
        pos + its depth and sees only itself and its ancestors in the block; a kept path whose rows are not 0, 1, 2 ..
        has their k and v copied into the slots of its positions after the pass."""
        S, n, pos = self.S, len(tokens), self.pos
        if not 0 < n <= S:
            raise ValueError("%d tokens: a pass holds %d" % (n, S))
        par = list(parents) if parents is not None else list(range(-1, n - 1))
        par += list(range(n - 1, S - 1))  # padded rows: after the last real one, as before
        depth, seen = [0] * S, np.zeros((S, S), bool)
        for r in range(S):
            if r and not 0 <= par[r] < r:
                raise ValueError("row %d's parent %d is not an earlier row" % (r, par[r]))
            depth[r] = depth[par[r]] + 1 if r else 0
            seen[r] = seen[par[r]] if r else seen[r]
            seen[r, r] = True
        if self.block_seen is None or not np.array_equal(seen, self.block_seen):  # the block's causality changed
            for i in range(len(self.layers)):
                chunk = self.kind[self.full(i)][0].chunk
                blk = self.part(i, "mask", A.G * S * chunk, np.float16).reshape(A.G, S, chunk)
                blk[:, :, :S] = np.where(seen, 0, KS.FP16_MASK).astype(np.float16)
            self.block_seen = seen
        state = {}
        for full, (_, sl, _) in self.kind.items():  # a full-attention layer refuses positions past its slots
            state[full] = (sl.slots(pos, n), sl.bias(pos), sl.row_mask(pos, depth))
        x = np.zeros((S, H), np.float16)
        x[:n] = np.asarray(self.embed[np.asarray(tokens)], np.float32)
        tables = {}
        at = (pos + np.asarray(depth, np.float64))[:, None]
        for full, (inv, conc) in self.rope.items():
            ang = np.concatenate([at * inv, at * inv], -1)
            tables[full] = ((np.cos(ang) * conc).astype(np.float16), (np.sin(ang) * conc).astype(np.float16))
        for i in range(len(self.layers)):  # every layer's position inputs before the pass (a chained pass runs them all)
            full = self.full(i)
            keys = self.kind[full][0]
            _, bias, row_mask = state[full]
            for name, arr in zip(("cos", "sin"), tables[full]):
                self.part(i, name, arr.size, np.float16)[...] = arr.reshape(-1)
            self.part(i, "tk", NKV * keys.L * 4, np.float32).reshape(NKV, keys.L, 4)[:, S:, 3] = bias  # slots open this pass
            if row_mask is not None and S > 1:  # rows that see fewer slots than the first (a window's oldest)
                self.part(i, "mask", A.G * S * keys.L, np.float16).reshape(A.G, S, keys.L)[:, :, S:] = row_mask
        # chained: the head runs on the last layer's h2 while the host writes the caches (the layers are done with them)
        overlap = self.seq is not None and len(logits_rows) <= self.head_rows
        if self.seq:
            self.part(0, "x", x.size, np.float16)[...] = x.reshape(-1)
            t = time.perf_counter()
            self.seq.run()
            self.layer_s[0] += time.perf_counter() - t
            if overlap:
                h2 = self.y[-1][:S * H].reshape(S, H).astype(np.float32)
                head = P.head_start(self.head, self.head_rows, h2, logits_rows)
        for i, g in enumerate(self.layers):
            keys = self.kind[self.full(i)][0]
            slots = state[self.full(i)][0]
            if not self.seq:
                self.part(i, "x", x.size, np.float16)[...] = x.reshape(-1)
                t = time.perf_counter()
                g.run()
                self.layer_s[i] += time.perf_counter() - t
            y = self.y[i]
            x = y[:S * H].reshape(S, H).copy()
            k = y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD)
            v = y[S * H + NKV * S * HD:S * H + 2 * NKV * S * HD].reshape(NKV, S, HD)
            self.part(i, "kc", NKV * keys.Cn * HD, np.float16).reshape(NKV, keys.Cn, HD)[:, slots] = k[:, :n]
            vtc = self.part(i, "vtc", NKV * HD * keys.Cn, np.float16).reshape(NKV, HD * keys.Cn)
            vtc[:, keys.v_offsets(slots)] = v[:, :n].transpose(0, 2, 1)
        if overlap:
            logits = P.head_finish(self.head, self.head_rows, logits_rows, head)
        else:
            logits = P.head_logits(self.head, self.head_rows, x.astype(np.float32), logits_rows)
        m = keep(logits) if keep else n
        if not isinstance(m, int):  # the kept rows: move any off their positions' slots
            path, m = list(m), len(m)
            if path != list(range(m)):
                self.move_rows(path, n)
        for sl in {id(sl): sl for _, sl, _ in self.kind.values()}.values():
            sl.write(pos, m)
        self.pos += m
        return logits

    def move_rows(self, path, n):
        """After a pass whose kept rows `path` (row path[j] at position pos + j) are not rows 0, 1, ..: copy their k and v
        from the pass's outputs into the slots of positions pos .. pos + len(path) - 1."""
        S, pos = self.S, self.pos
        for i in range(len(self.layers)):
            full = self.full(i)
            keys, sl, _ = self.kind[full]
            slots = sl.slots(pos, len(path))
            y = self.y[i]
            k = y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD)[:, path]
            v = y[S * H + NKV * S * HD:S * H + 2 * NKV * S * HD].reshape(NKV, S, HD)[:, path]
            self.part(i, "kc", NKV * keys.Cn * HD, np.float16).reshape(NKV, keys.Cn, HD)[:, slots] = k
            vtc = self.part(i, "vtc", NKV * HD * keys.Cn, np.float16).reshape(NKV, HD * keys.Cn)
            vtc[:, keys.v_offsets(slots)] = v.transpose(0, 2, 1)

    # Several sequences in one pass (plamo_batch.py). Each row of a pass belongs to a sequence and has its own
    # position and cache slot; the mask, which differs by row, decides what a row sees: the earlier rows of its own
    # sequence in the block, and the slots its sequence wrote before. The table bias opens every slot in use. A
    # full-attention layer applies the mask to its first chunk only, so the sequences share that chunk's slots
    # (pool(): 1020 at 4 rows, chunks of 1024) and the window never binds (a sequence holds fewer than 2048
    # positions). Keys need not be in order, so a sequence's slots can be any free ones. Do not mix with feed().

    SHARED = -2  # a slot every sequence sees (a prompt prefix they all start with)

    def pool(self):
        """Cache slots that feed_rows() can give out: those every kind of layer masks by row."""
        return min(keys.chunk - self.S for keys, _, _ in self.kind.values())

    def feed_rows(self, rows, logits_rows):
        """One pass of up to `rows` (seq, position, token, slot) rows; the rows of one sequence consecutive, in
        position order. Returns the logits after each of `logits_rows`. Each row's k and v go into its slot, which
        then holds (seq, position): seq SHARED is seen by every row at a later position."""
        S, n, Np = self.S, len(rows), self.pool()
        if self.seq is None:
            raise ValueError("feed_rows() needs the chained pass (no --no-chain)")
        if not hasattr(self, "slot_seq"):
            self.slot_seq = np.full(Np, -1, np.int64)
            self.slot_pos = np.zeros(Np, np.int64)
        if not 0 < n <= S:
            raise ValueError("%d rows: a pass holds %d" % (n, S))
        seq = np.array([r[0] for r in rows], np.int64)
        pos = np.array([r[1] for r in rows], np.int64)
        slot = np.array([r[3] for r in rows], np.int64)
        if slot.max() >= Np:
            raise ValueError("slot %d: there are %d" % (slot.max(), Np))
        x = np.zeros((S, H), np.float16)
        x[:n] = np.asarray(self.embed[np.asarray([r[2] for r in rows])], np.float32)
        at = np.zeros((S, 1), np.float64)
        at[:n, 0] = pos
        tables = {}
        for full, (inv, conc) in self.rope.items():
            ang = np.concatenate([at * inv, at * inv], -1)
            tables[full] = ((np.cos(ang) * conc).astype(np.float16), (np.sin(ang) * conc).astype(np.float16))
        mine = (self.slot_seq[None] == seq[:, None]) | (self.slot_seq[None] == self.SHARED)
        vis = mine & (self.slot_pos[None] < pos[:, None])  # [n, Np]
        block = np.eye(S, dtype=bool)
        block[:n, :n] |= (seq[:, None] == seq[None]) & (pos[None] < pos[:, None])
        masks, biases = {}, {}
        for full, (keys, _, _) in self.kind.items():
            m = np.full((S, keys.chunk), KS.FP16_MASK, np.float16)
            m[:, :S][block] = 0
            m[:n, S:S + Np][vis] = 0
            masks[full] = np.broadcast_to(m, (A.G, S, keys.chunk))
            b = np.full(keys.Cn, -np.inf, np.float32)
            b[:Np][self.slot_seq != -1] = 0
            biases[full] = b
        for i in range(len(self.layers)):
            full = self.full(i)
            keys = self.kind[full][0]
            for name, arr in zip(("cos", "sin"), tables[full]):
                self.part(i, name, arr.size, np.float16)[...] = arr.reshape(-1)
            self.part(i, "tk", NKV * keys.L * 4, np.float32).reshape(NKV, keys.L, 4)[:, S:, 3] = biases[full]
            self.part(i, "mask", A.G * S * keys.chunk, np.float16).reshape(A.G, S, keys.chunk)[...] = masks[full]
        self.block_seen = None  # feed() rewrites the block's causality after this
        self.part(0, "x", x.size, np.float16)[...] = x.reshape(-1)
        t = time.perf_counter()
        self.seq.run()
        self.layer_s[0] += time.perf_counter() - t
        h2 = self.y[-1][:S * H].reshape(S, H).astype(np.float32)
        overlap = 0 < len(logits_rows) <= self.head_rows
        if overlap:  # the head runs while the host writes the caches
            head = P.head_start(self.head, self.head_rows, h2, logits_rows)
        for i in range(len(self.layers)):
            keys = self.kind[self.full(i)][0]
            y = self.y[i]
            k = y[S * H:S * H + NKV * S * HD].reshape(NKV, S, HD)
            v = y[S * H + NKV * S * HD:S * H + 2 * NKV * S * HD].reshape(NKV, S, HD)
            self.part(i, "kc", NKV * keys.Cn * HD, np.float16).reshape(NKV, keys.Cn, HD)[:, slot] = k[:, :n]
            vtc = self.part(i, "vtc", NKV * HD * keys.Cn, np.float16).reshape(NKV, HD * keys.Cn)
            vtc[:, keys.v_offsets(slot)] = v[:, :n].transpose(0, 2, 1)
        if overlap:
            logits = P.head_finish(self.head, self.head_rows, logits_rows, head)
        else:
            logits = P.head_logits(self.head, self.head_rows, h2, logits_rows) if len(logits_rows) else []
        self.slot_seq[slot] = seq
        self.slot_pos[slot] = pos
        return logits

    def release(self, seq):
        """Free the slots of sequence `seq`: closed to every later pass."""
        self.slot_seq[self.slot_seq == seq] = -1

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
    ap.add_argument("--context", type=int, default=CONTEXT, help="build: keys a pass of the full-attention layers")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="build: keys a chunk of the full-attention layers")
    ap.add_argument("--text-file", help="run: the text to translate, from a file")
    ap.add_argument("--spec", action="store_true", help="run: prompt-lookup speculative decoding (greedy's output)")
    ap.add_argument("--medusa", action="store_true", help="run: drafts from the head's draft heads (medusa_head.py)")
    ap.add_argument("--no-tree", action="store_true", help="run: draft chains only (no tree of the heads' top-2)")
    a = ap.parse_args()
    if a.what == "build":
        build(a.checkpoint, a.out, a.rows, a.int4, a.context, a.chunk)
        return
    if a.text_file:
        a.text = open(a.text_file, encoding="utf-8").read().strip()
    P.Npu = lambda out, turbo: Ours(out, a.head_dir, a.checkpoint, turbo, not a.no_chain)  # plamo3_npu.run() on our programs
    P.MEDUSA = a.medusa
    Ours.tree = not a.no_tree
    P.run(a.checkpoint, a.out, a.text, a.target, a.max_new, a.turbo, a.check, a.spec, a.medusa)


layouts = C.load_layouts(os.environ["NPU_COMPILER_SRC"])
if __name__ == "__main__":
    main()
