"""PLaMo 3 Translate 2B on the Intel NPU through the NPU driver's own compiler, without OpenVINO.

The decoder layers are exported one per graph by scripts/npu/plamo3/plamo3_onnx.py (build_block: a block of --rows token
positions, a static KV cache of --cache-len slots), plus an int8 LM head. `compile` writes each as OpenVINO IR
(../ov_ir.py) and has the Level Zero driver's compiler build it (../zenpu.py); `run` loads the blobs through Level Zero.
Only the NPU driver packages are needed (intel-level-zero-npu, intel-driver-compiler-npu). Weights are int8 per column,
or int4 per column from GPTQ codes (--int4 QDIR, from scripts/npu/plamo3/plamo3_gptq.py --group 0, written as DequantizeLinear
of an INT4 initializer so that the NPU compile keeps them packed). The host keeps the
embedding table (fp16) and the KV caches. The prompt goes in --rows tokens per pass; each generated token is one pass with
one real row (a pass costs about the same either way: the weights' bandwidth dominates).

--spec (prompt-lookup speculative decoding) fills the rest of a generated token's pass with draft tokens: the tokens that
followed the latest earlier occurrence of the sequence's last few tokens. Row i's logits give the greedy choice after
draft i; the longest prefix of drafts that matches is kept, plus the choice after it, so the output is greedy decoding's,
token for token, in fewer passes. Only the kept rows' cache slots open; a rejected row's k and v sit in a closed slot
until its position comes again. `head OUT --rows R` compiles the LM head for R rows a run (head_rR.blob, used by run
when present), so a pass's R rows of logits cost one head run.

--medusa takes a pass's drafts from draft heads in the LM head's graph (medusa_head.py, trained by medusa_train.py): each
pass's head run also guesses the 3 tokens after the next one, from the last kept row, for about 0.2 ms. On our layer
programs (../dpu-probes/plamo_decode.py) the 3 draft rows are a tree: the first head's best guess, the second head's
after it, and the first head's second best beside them. With --spec as well, a prompt-lookup match of at least 2
tokens (PLAMO_LOOKUP_MIN) drafts instead.

  python plamo3_npu.py export CHECKPOINT OUT [--cache-len 255] [--rows 16] [--int4 QDIR]
  python plamo3_npu.py compile OUT [--turbo]
  python plamo3_npu.py head OUT [--rows 4] [--turbo]
  python plamo3_npu.py run CHECKPOINT OUT --text "..." [--target en] [--max-new 64] [--turbo] [--check] [--spec]
      [--medusa]

--check runs the float32 numpy reference (plamo3_reference.py) once over the prompt and the generated tokens, and reports
whether the reference's greedy choice after every prefix is the token the NPU picked, and the last-logit error. Weights
are memory-mapped and each layer's are dropped after use, so this fits a host with a few GB of RAM.

Tokenizing needs the checkpoint's tokenization_plamo.py (numba, transformers); TOKENIZER_PYTHON names a Python that has them.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))  # zenpu

STOP = (1, 16)  # <|plamo:bos|>, <|plamo:tag|>: the model ends a translation with either
BOS = 1  # <|plamo:bos|>: a prompt starts with it (the model card's format); the checkpoint's tokenizer does not add it


def prompt(text, target):
    return ("<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>%s"
            "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>%s<|plamo:msg|>" % (text, target))


def tokenizer_call(checkpoint, what, payload):
    """Encode a string to ids or decode ids to a string in a Python that has the tokenizer's dependencies."""
    code = ("import importlib.util, json, os, sys\n"
            "c = sys.argv[1]\n"
            "spec = importlib.util.spec_from_file_location('tp', os.path.join(c, 'tokenization_plamo.py'))\n"
            "tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)\n"
            "t = tp.Plamo3Tokenizer(vocab_file=os.path.join(c, 'tokenizer.jsonl'))\n"
            "p = json.loads(sys.stdin.read())\n"
            "print(json.dumps(t(p, add_special_tokens=True)['input_ids'] if sys.argv[2] == 'encode' else "
            "t.decode(p, skip_special_tokens=True)))\n")
    python = os.environ.get("TOKENIZER_PYTHON", sys.executable)
    r = subprocess.run([python, "-c", code, checkpoint, what], input=json.dumps(payload), capture_output=True, text=True,
                       check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def int4_dequantize(b, name, q, s):
    """Replaces plamo3_onnx._qconst4_grouped for per-column scales (one group): an INT4 initializer [K, N] and its scales,
    DequantizeLinear on axis 1 (opset 21)."""
    from onnx import TensorProto as T
    from onnx import helper as h

    if s.shape[0] != 1:
        raise ValueError("only per-column int4 (one group): the NPU compiler expands group-wise int4")
    K, N = q.shape
    flat = np.asarray(q, np.int8).reshape(-1)
    if flat.size % 2:
        flat = np.append(flat, np.int8(0))
    packed = ((flat[0::2] & 15) | ((flat[1::2] & 15) << 4)).astype(np.uint8)  # ONNX order: the first in the low half
    b.inits.append(h.make_tensor(name + "_q4", T.INT4, [K, N], packed.tobytes(), raw=True))
    scale = b.const(name + "_s", s[0].astype(np.float32))
    return b.node("DequantizeLinear", [name + "_q4", scale], axis=1)


def to_opset21(proto):
    """Move an opset-17 graph of these layers to opset 21 (for INT4). Two of its ops changed at opset 18: ReduceMean takes
    its axes as an input (an axes attribute is ignored there, and the mean is then over every axis), and Split without
    split sizes needs num_outputs. Raising only the version number silently broke every RMSNorm."""
    from onnx import helper as h
    from onnx import numpy_helper as nh

    for k, node in enumerate(proto.graph.node):
        attrs = {a.name: a for a in node.attribute}
        if node.op_type == "ReduceMean" and "axes" in attrs:
            name = "%s_axes_%d" % (node.op_type, k)
            proto.graph.initializer.append(nh.from_array(np.array(attrs["axes"].ints, np.int64), name))
            node.input.append(name)
            node.attribute.remove(attrs["axes"])
        elif node.op_type == "Split" and len(node.input) < 2 and "num_outputs" not in attrs:
            node.attribute.append(h.make_attribute("num_outputs", len(node.output)))
        elif node.op_type.startswith("Reduce") and "axes" in attrs:
            raise ValueError("%s with an axes attribute is not moved to opset 21 here" % node.op_type)
    proto.opset_import[0].version = 21
    proto.ir_version = 10


def f16_io(proto):
    """Every float input and output of the graph as fp16, with a Cast inside. The NPU computes in fp16 anyway, so the
    values are the same; the host and the device move half the bytes (the KV cache above all), and the device skips
    the fp32 conversions: a layer 1.99 -> 1.86 ms (32 rows, 1024 slots)."""
    from onnx import helper as h

    g = proto.graph
    pre, post = [], []
    for vi, inside in [(v, True) for v in g.input] + [(v, False) for v in g.output]:
        t = vi.type.tensor_type
        if t.elem_type != 1:
            continue
        new = vi.name + "__f32"
        for n in g.node:
            names = n.input if inside else n.output
            for k, x in enumerate(names):
                if x == vi.name:
                    names[k] = new
        if inside:
            pre.append(h.make_node("Cast", [vi.name], [new], to=1))
        else:
            post.append(h.make_node("Cast", [new], [vi.name], to=10))
        t.elem_type = 10
    nodes = pre + list(g.node) + post
    del g.node[:]
    g.node.extend(nodes)


def export(checkpoint, out, cache_len, rows, int4, split=None, fold_gqa=True, io16=True):
    import onnx
    import plamo3_onnx as X
    import plamo3_reference as R
    from onnx import TensorProto as T
    from onnx import helper as h

    X.FOLD_GQA = fold_gqa
    os.makedirs(out, exist_ok=True)
    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    qsource = None
    if int4:
        X._qconst4_grouped = int4_dequantize
        keys = {"qkv": "qkv", "o": "o", "gu": "gu", "d": "d"}

        def qsource(i, key, B):
            z = np.load(os.path.join(int4, "%02d.npz" % i))
            return z[keys[key] + "_q"].T, z[keys[key] + "_s"]

    for i in range(model.L):
        path = os.path.join(out, "layer%02d.onnx" % i)
        if not os.path.exists(path):
            t = time.time()
            X.build_block(model, [i], path, cache_len=cache_len, rows=rows, external=True, int8=not int4, int4=bool(int4),
                          qsource=qsource, split=split)
            if int4 or io16:
                proto = onnx.load(path, load_external_data=False)
                if int4:  # INT4 initializers need opset 21 and IR 10
                    to_opset21(proto)
                if io16:
                    f16_io(proto)
                onnx.save(proto, path)
            print("layer %d exported in %.0f s" % (i, time.time() - t), flush=True)
        model._cache.clear()
    path = os.path.join(out, "head.onnx")
    if not os.path.exists(path):
        b = X._Builder()
        c = X._common(b, model)
        x = b.rms("hidden", b.const("g_norm", 1.0 + model.w("model.norm.weight")), c["eps"])
        head4 = os.path.join(int4, "head.npz") if int4 else None
        if head4 and os.path.exists(head4):  # GPTQ codes of lm_head (plamo3_gptq.py --head)
            z = np.load(head4)
            w = int4_dequantize(b, "lm_head", z["q"].T, z["s"])
        else:
            w = X._qconst(b, "lm_head", model.w("lm_head.weight").T.copy())
        b.nodes.append(h.make_node("MatMul", [x, w], ["logits"]))
        graph = h.make_graph(b.nodes, "plamo3_head", [h.make_tensor_value_info("hidden", T.FLOAT, [1, model.H])],
                             [h.make_tensor_value_info("logits", T.FLOAT, [1, model.c["vocab_size"]])], b.inits)
        proto = h.make_model(graph, opset_imports=[h.make_opsetid("", X.OPSET)])
        proto.ir_version = 9
        if head4 and os.path.exists(head4):
            to_opset21(proto)
        X._save(proto, path, True)
        model._cache.clear()
    path = os.path.join(out, "embed.npy")
    if not os.path.exists(path):
        np.save(path, model.w("model.embed_tokens.weight").astype(np.float16))
    json.dump(dict(cache_len=cache_len, rows=rows, int4=bool(int4), layers=model.L, H=model.H, nkv=model.nkv, hd=model.hd),
              open(os.path.join(out, "meta.json"), "w"))


def compile_all(out, turbo):
    """Compile each graph with the NPU driver's own compiler: ONNX -> OpenVINO IR (`../ov_ir.py`) -> Level Zero
    (`../zenpu.py`). No OpenVINO install is needed; the blobs equal what OpenVINO's NPU plugin compiles."""
    import onnx
    import ov_ir
    import zenpu

    dev = zenpu.Device()
    meta = json.load(open(os.path.join(out, "meta.json")))
    for name in ["layer%02d" % i for i in range(meta["layers"])] + ["head"]:
        blob = os.path.join(out, name + ".blob")
        if os.path.exists(blob):
            continue
        t = time.time()
        xml, weights, io = ov_ir.to_ir(onnx.load(os.path.join(out, name + ".onnx")))
        graph = dev.compile(xml, weights, ov_ir.build_flags(io, turbo=turbo))
        del xml, weights
        with open(blob + ".part", "wb") as f:
            f.write(graph.native())
        os.replace(blob + ".part", blob)  # a failed run leaves no blob that looks finished
        print("%s compiled in %.0f s, %.0f MB" % (name, time.time() - t, os.path.getsize(blob) / 2**20), flush=True)
        del graph


def compile_head(out, rows, turbo=False):
    """head_r<rows>.blob: OUT's LM head (head.onnx: RMSNorm, MatMul) on `rows` hidden states a run. Its time is the
    weights', so the rows of a speculative pass cost about one."""
    import onnx
    import ov_ir
    import zenpu

    name = os.path.join(out, "head_r%d" % rows)
    if os.path.exists(name + ".blob"):
        return
    proto = onnx.load(os.path.join(out, "head.onnx"), load_external_data=False)  # the weights stay in head.onnx.data
    for vi in list(proto.graph.input) + list(proto.graph.output):  # [1, rows, n]: a leading 1 as the batch
        dims = vi.type.tensor_type.shape.dim
        n = dims[-1].dim_value
        del dims[:]
        for v in (1, rows, n):
            dims.add().dim_value = v
    del proto.graph.value_info[:]
    onnx.save(proto, name + ".onnx")
    t = time.time()
    xml, weights, io = ov_ir.to_ir(onnx.load(name + ".onnx"))
    graph = zenpu.Device().compile(xml, weights, ov_ir.build_flags(io, turbo=turbo))
    with open(name + ".blob.part", "wb") as f:
        f.write(graph.native())
    os.replace(name + ".blob.part", name + ".blob")
    print("head for %d rows compiled in %.0f s" % (rows, time.time() - t), flush=True)


LOOKUP_MIN = int(os.environ.get("PLAMO_LOOKUP_MIN", "2"))  # --spec with --medusa: the shortest match that drafts
MEDUSA = False  # run --medusa: load_head() takes the head with draft heads (medusa_head.py)


def load_head(dev, out):
    """(graph, rows a run): head_rR.blob with the most rows in `out`, else head.blob (one row). With MEDUSA, the
    head_med_kK_rR.blob of medusa_head.py, whose graph gets `med_k` = K (0 for the others)."""
    import glob
    if MEDUSA:
        found = sorted(glob.glob(os.path.join(out, "head_med_k*_r*.blob")))
        if not found:
            raise FileNotFoundError("no head_med_k*_r*.blob in %s (medusa_head.py build)" % out)
        k, rows = (int(v) for v in re.match(r"head_med_k(\d+)_r(\d+)\.blob", os.path.basename(found[-1])).groups())
        with open(found[-1], "rb") as f:
            g = dev.graph(f.read())
        g.med_k = k
        return g, rows
    best = max(((int(os.path.basename(p)[6:-5]), p) for p in glob.glob(os.path.join(out, "head_r*.blob"))), default=None)
    rows, path = best or (1, os.path.join(out, "head.blob"))
    with open(path, "rb") as f:
        g = dev.graph(f.read())
    g.med_k = 0
    return g, rows


def med_drafts(head, head_rows, row, top=1):
    """The draft heads' guesses after `row` of the last head run (the K tokens after the one row's logits pick): with
    top 1 a list of K tokens, else K lists of each head's `top` best, best first."""
    k = getattr(head, "med_k", 0)
    if not k:
        return []
    y = head.view("logits", (head_rows * (k + 1), -1))
    rows = [y[head_rows * (j + 1) + row] for j in range(k)]
    if top == 1:
        return [int(np.argmax(r)) for r in rows]
    return [[int(t) for t in sorted(np.argpartition(r, -top)[-top:], key=lambda t: -r[t])] for r in rows]


def med_tree(guesses, room):
    """A draft tree from the draft heads' top-2 guesses (K lists, best first) in `room` rows after the pass's first:
    (tokens, parents) of the drafts, rows numbered from 1. With 3 rows: the first head's best, the second head's best
    after it, and the first head's second best beside them; else the chain of the heads' best guesses."""
    if room >= 3 and len(guesses) >= 2:
        return [guesses[0][0], guesses[1][0], guesses[0][1]], [0, 1, 0]
    chain = [g[0] for g in guesses][:room]
    return chain, list(range(len(chain)))


def head_start(head, head_rows, hidden, rows):
    """Start the head on `rows` of `hidden` (at most head_rows of them) in a thread and return it; head_finish() waits.
    The driver's submit blocks until the graph is done, and ctypes lets go of the GIL meanwhile, so the caller's numpy
    work runs alongside."""
    import threading

    x = head.view("hidden", (head_rows, hidden.shape[1]))
    x[...] = 0
    x[:len(rows)] = hidden[list(rows)]
    t = threading.Thread(target=head.run)
    t.start()
    return t


def head_finish(head, head_rows, rows, thread, copy=True):
    thread.join()
    y = head.view("logits", (head_rows * (getattr(head, "med_k", 0) + 1), -1))  # draft heads' rows after
    return [y[j].copy() if copy else y[j] for j in range(len(rows))]


def head_logits(head, head_rows, hidden, rows, copy=True):
    """The logits after each of `rows` of `hidden` [R, H], head_rows of them a head run. copy=False: the rows are views
    of the head's output buffer, valid until its next run (one head run: at most head_rows rows); a copy of each 430 KB
    row costs more than the head's run."""
    if not copy and len(rows) > head_rows:
        copy = True
    H = hidden.shape[1]
    logits = []
    for at in range(0, len(rows), head_rows):
        group = list(rows[at:at + head_rows])
        x = head.view("hidden", (head_rows, H))
        x[...] = 0
        x[:len(group)] = hidden[group]
        head.run()
        y = head.view("logits", (head_rows * (getattr(head, "med_k", 0) + 1), -1))  # draft heads' rows after
        logits += [y[j].copy() if copy else y[j] for j in range(len(group))]
    return logits


def draft_tokens(seq, k, nmax=4, nmin=1):
    """Prompt lookup: up to k tokens that followed the latest earlier occurrence of seq's longest suffix (nmax tokens
    down to nmin); [] when none recurs."""
    for n in range(min(nmax, len(seq) - 1), nmin - 1, -1):
        suffix = seq[-n:]
        for s in range(len(seq) - n - 1, -1, -1):
            if seq[s:s + n] == suffix:
                return seq[s + n:s + n + k]
    return []


class Npu:
    """The blobs on the NPU through the Level Zero driver (`../zenpu.py`). Each layer's KV cache lives in that layer
    graph's own input buffers, so a pass copies only the new rows into them."""

    def __init__(self, out, turbo):
        import zenpu

        self.meta = dict({"rows": 1}, **json.load(open(os.path.join(out, "meta.json"))))  # one-token exports had no rows
        dev = self.dev = zenpu.Device(turbo=turbo)

        def load(name):
            with open(os.path.join(out, name + ".blob"), "rb") as f:
                return dev.graph(f.read())

        L, C, nkv, hd, H, R = (self.meta[k] for k in ["layers", "cache_len", "nkv", "hd", "H", "rows"])
        self.layers = [load("layer%02d" % i) for i in range(L)]
        self.head, self.head_rows = load_head(dev, out)
        self.embed = np.load(os.path.join(out, "embed.npy"), mmap_mode="r")
        self.k = [g.view("past_k_%d" % i, (nkv, C, hd)) for i, g in enumerate(self.layers)]
        self.v = [g.view("past_v_%d" % i, (nkv, C, hd)) for i, g in enumerate(self.layers)]
        for a in self.k + self.v:
            a[...] = 0
        self.neg = -6e4 if self.k[0].dtype == np.float16 else -1e9  # a masked score: fp16 boundaries (--io16) end at 65504
        self.pos = 0
        self.layer_s = np.zeros(L)

    def feed(self, tokens, logits_rows, keep=None):
        """Feed up to `rows` tokens in one pass; returns the logits after each row in `logits_rows`. `keep(logits)`: how
        many of the tokens stay (the rest's cache rows are left out of every later pass); all by default."""
        C, R = self.meta["cache_len"], self.meta["rows"]
        n = len(tokens)
        if not 0 < n <= R or self.pos + n > C:
            raise ValueError("%d tokens at position %d: a pass holds %d, the cache %d" % (n, self.pos, R, C))
        mask = np.full((R, C + R), self.neg, np.float32)
        mask[:, :self.pos] = 0
        for r in range(R):
            mask[r, C:C + min(r, n - 1) + 1] = 0  # itself and the real rows before it
        H, nkv, hd = self.meta["H"], self.meta["nkv"], self.meta["hd"]
        hidden = np.zeros((R, H), np.float32)
        hidden[:n] = self.embed[np.asarray(tokens)]
        pos = np.arange(self.pos, self.pos + R, dtype=np.int64)
        for i, g in enumerate(self.layers):
            g.view("hidden", (R, H))[...] = hidden
            g.view("position_ids", (R,))[...] = pos
            g.view("attn_mask", (R, C + R))[...] = mask
            t = time.perf_counter()
            g.run()
            self.layer_s[i] += time.perf_counter() - t
            hidden = g.view("hidden_out", (R, H))
            self.k[i][:, self.pos:self.pos + n] = g.view("k_new_%d" % i, (nkv, R, hd))[:, :n]
            self.v[i][:, self.pos:self.pos + n] = g.view("v_new_%d" % i, (nkv, R, hd))[:, :n]
        logits = head_logits(self.head, self.head_rows, np.asarray(hidden, np.float32), logits_rows)
        self.pos += keep(logits) if keep else n  # rows past pos are masked out of every later pass
        return logits

    # Several sequences in one pass (../dpu-probes/plamo_batch.py), the interface of plamo_decode.Ours.feed_rows():
    # every row its own sequence, position and cache slot; the mask input, a row of its own for every row, shows each
    # the slots its sequence wrote and the earlier rows of its sequence in the block. Do not mix with feed().

    SHARED = -2  # a slot every sequence sees (a prompt prefix they all start with)

    def pool(self):
        return self.meta["cache_len"]

    def feed_rows(self, rows, logits_rows):
        """The logits rows returned are views of the head's output: valid until the next pass."""
        C, R = self.meta["cache_len"], self.meta["rows"]
        H, nkv, hd = self.meta["H"], self.meta["nkv"], self.meta["hd"]
        n = len(rows)
        if not hasattr(self, "slot_seq"):
            self.slot_seq = np.full(C, -1, np.int64)
            self.slot_pos = np.zeros(C, np.int64)
        if not 0 < n <= R:
            raise ValueError("%d rows: a pass holds %d" % (n, R))
        seq = np.array([r[0] for r in rows], np.int64)
        pos = np.array([r[1] for r in rows], np.int64)
        slot = np.array([r[3] for r in rows], np.int64)
        mask = np.full((R, C + R), self.neg, np.float32)
        mine = (self.slot_seq[None] == seq[:, None]) | (self.slot_seq[None] == self.SHARED)
        mask[:n, :C][mine & (self.slot_pos[None] < pos[:, None])] = 0
        block = np.eye(R, dtype=bool)
        block[:n, :n] |= (seq[:, None] == seq[None]) & (pos[None] < pos[:, None])
        mask[:, C:][block] = 0
        if not hasattr(self, "chain"):  # the pass as one submit: each layer's hidden_out copied on the device
            import zenpu
            self.chain = zenpu.Sequence(self.dev)
            for i, g in enumerate(self.layers):
                self.chain.execute(g)
                if i + 1 < len(self.layers):
                    self.chain.copy(self.layers[i + 1].view("hidden", (-1,)).view(np.uint8),
                                    g.view("hidden_out", (-1,)).view(np.uint8))
            self.chain.close()
        hidden = self.layers[0].view("hidden", (R, H))
        hidden[...] = 0
        hidden[:n] = self.embed[np.asarray([r[2] for r in rows])]
        position = np.zeros(R, np.int64)
        position[:n] = pos
        mask = mask.astype(self.k[0].dtype)  # once, not in every layer's copy
        for g in self.layers:
            g.view("position_ids", (R,))[...] = position
            g.view("attn_mask", (R, C + R))[...] = mask
        t = time.perf_counter()
        self.chain.run()
        self.layer_s[0] += time.perf_counter() - t
        h2 = np.asarray(self.layers[-1].view("hidden_out", (R, H)), np.float32)
        overlap = 0 < len(logits_rows) <= self.head_rows
        if overlap:  # the head runs while the host writes the caches
            thread = head_start(self.head, self.head_rows, h2, logits_rows)
        for i, g in enumerate(self.layers):
            self.k[i][:, slot] = g.view("k_new_%d" % i, (nkv, R, hd))[:, :n]
            self.v[i][:, slot] = g.view("v_new_%d" % i, (nkv, R, hd))[:, :n]
        if overlap:
            logits = head_finish(self.head, self.head_rows, logits_rows, thread, copy=False)
        else:
            logits = head_logits(self.head, self.head_rows, h2, logits_rows, copy=False) if len(logits_rows) else []
        self.slot_seq[slot] = seq
        self.slot_pos[slot] = pos
        return logits

    def release(self, seq):
        self.slot_seq[self.slot_seq == seq] = -1


def reference_logits(checkpoint, ids, first=0, window=True):
    """Float32 logits of the reference after the prefixes of `ids` from `first` tokens on (row 0: after ids[:first + 1]),
    one layer's weights in memory at a time. `window` False: no sliding window (every layer full attention)."""
    import plamo3_reference as R

    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    if not window:
        model.window = None
    h = model.w("model.embed_tokens.weight")[np.asarray(ids)].astype(np.float32)
    model._cache.clear()
    for i in range(model.L):
        h = model.layer(i, h)
        model._cache.clear()
    h = model.rms(h[first:], model.w("model.norm.weight"), 1.0)
    return h @ model.w("lm_head.weight").T


def accept_tree(tokens, parents, logits):
    """(path, new): of a pass that fed the next token and draft rows `tokens` (row r + 1 holds tokens[r], after row
    parents[r]), the rows that stay (from row 0 down the tree while a row's greedy choice is a child's token) and the
    tokens that come out (those children's and the choice after the last)."""
    g = [int(np.argmax(lg)) for lg in logits]
    path, new = [0], []
    while True:
        cur = path[-1]
        nxt = next((r + 1 for r, (t, p) in enumerate(zip(tokens, parents)) if p == cur and t == g[cur]), None)
        new.append(g[cur])
        if nxt is None:
            return path, new
        path.append(nxt)


def accept(drafts, logits):
    """(kept, new): of a pass that fed the next token and `drafts`, how many tokens stay (the next token and the drafts
    the greedy choices confirm) and the tokens that come out (those drafts and the choice after them)."""
    g = [int(np.argmax(lg)) for lg in logits]
    k = 0
    while k < len(drafts) and g[k] == drafts[k]:
        k += 1
    return k + 1, drafts[:k] + [g[k]]


def generate(npu, ids, logits, max_new, spec, medusa=None):
    """Greedy decoding after the prompt `ids` (already fed; `logits` its last row's): (tokens, pass times, the logits
    each token was chosen from, drafts fed, drafts kept). With `spec`, prompt-lookup drafts fill a pass's other rows, as
    many as one head run gives logits for (npu.head_rows: with a one-row head, every draft would cost a head run)."""
    R = min(npu.meta["rows"], getattr(npu, "head_rows", npu.meta["rows"]))
    tree = getattr(npu, "tree", False)  # feed() takes a tree of drafts (plamo_decode.Ours); else chains only
    out_ids, times, all_logits, drafted, kept = [int(np.argmax(logits))], [], [logits], 0, 0
    while out_ids[-1] not in STOP and len(out_ids) < max_new:
        room = min(R - 1, max_new - len(out_ids) - 1)
        # beside the draft heads, a lookup draft only after a match of LOOKUP_MIN tokens (shorter ones guess worse)
        drafts = draft_tokens(ids + out_ids, room, nmin=LOOKUP_MIN if medusa else 1) if spec else []
        parents = list(range(len(drafts)))
        if not drafts and medusa:  # the draft heads' guesses after the token just chosen
            drafts, parents = med_tree(medusa, room) if tree else ([g[0] for g in medusa][:room], None)
            parents = parents if parents is not None else list(range(len(drafts)))
        got = {}

        def keep(lg):
            got["path"], got["new"] = accept_tree(drafts, parents, lg)
            got["n"] = len(got["path"])
            return got["path"] if tree else got["n"]

        t = time.perf_counter()
        if tree:
            logits = npu.feed([out_ids[-1]] + drafts, range(len(drafts) + 1), keep, [-1] + parents)
        else:
            logits = npu.feed([out_ids[-1]] + drafts, range(len(drafts) + 1), keep)
        times.append(time.perf_counter() - t)
        new = got["new"]
        if medusa is not None:
            medusa = med_drafts(npu.head, npu.head_rows, got["path"][-1], 2)
        for j, tok in enumerate(new):  # stop at the first end token (drafts past it are dropped)
            out_ids.append(tok)
            all_logits.append(logits[got["path"][j]])  # the row whose choice it is
            if tok in STOP:
                break
        drafted += len(drafts)
        kept += got["n"] - 1
    return out_ids, times, all_logits, drafted, kept


def run(checkpoint, out, text, target, max_new, turbo, check, spec=False, medusa=False):
    ids = [BOS] + tokenizer_call(checkpoint, "encode", prompt(text, target))
    t = time.time()
    npu = Npu(out, turbo)
    print("loaded in %.1f s; prompt %d tokens" % (time.time() - t, len(ids)), flush=True)
    t = time.perf_counter()
    R = npu.meta["rows"]
    for at in range(0, len(ids), R):
        block = ids[at:at + R]
        logits = npu.feed(block, [len(block) - 1])[0]
    prefill = time.perf_counter() - t
    first = med_drafts(npu.head, npu.head_rows, 0, 2) if medusa else None  # the prompt's last row went in as head row 0
    out_ids, times, all_logits, drafted, kept = generate(npu, ids, logits, max_new, spec, first)
    print("translation:", tokenizer_call(checkpoint, "decode", [t for t in out_ids if t not in STOP]), flush=True)
    passes = -(-len(ids) // R) + len(times)
    gen = len(out_ids) - 1  # the first token comes from the prompt's last pass
    print("prompt %d tokens in %.2f s; generation %d tokens in %d passes, %.1f ms/token (median pass %.0f ms); NPU layer "
          "launches %.0f ms per pass (mean over all %d passes), the rest host and LM head" % (
              len(ids), prefill, len(out_ids), len(times), 1e3 * sum(times) / max(gen, 1),
              1e3 * np.median(times) if times else 0, 1e3 * npu.layer_s.sum() / passes, passes), flush=True)
    if spec or medusa:
        print("speculative: %.2f tokens a pass, drafts kept %d of %d" % (gen / max(len(times), 1), kept, drafted), flush=True)
    del npu  # the reference needs the memory
    if check:
        seq = ids + out_ids
        ref = reference_logits(checkpoint, seq[:len(ids) + len(all_logits) - 1], len(ids) - 1)
        agree = sum(int(np.argmax(r)) == o for r, o in zip(ref, out_ids))
        err = [float(np.abs(a - r).max() / np.abs(r).max()) for a, r in zip(all_logits, ref)]
        print("reference: greedy choice equals the NPU's at %d of %d generated positions; logit error (max abs / max) "
              "first %.4f, median %.4f, worst %.4f; reference translation of the NPU's prefix: %s" % (
                  agree, len(out_ids), err[0], float(np.median(err)), max(err),
                  tokenizer_call(checkpoint, "decode", [int(np.argmax(r)) for r in ref if int(np.argmax(r)) not in STOP])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("checkpoint")
    e.add_argument("out")
    e.add_argument("--cache-len", type=int, default=255)
    e.add_argument("--rows", type=int, default=16)
    e.add_argument("--int4", metavar="QDIR", help="per-column int4 GPTQ codes (plamo3_gptq.py) instead of int8")
    e.add_argument("--split", default="", help="column slices per matrix, as qkv=N,o=N,gu=N,d=N (none by default: "
                   "gu=2 reads gate|up once instead of 2-3 times in the profiling trace, yet runs no faster)")
    e.add_argument("--no-fold-gqa", action="store_true", help="attention with K/V broadcast to the query heads (the old "
                   "graph) instead of query heads folded into rows")
    e.add_argument("--io32", action="store_true", help="fp32 layer inputs and outputs (the old blobs) instead of fp16")
    c = sub.add_parser("compile")
    c.add_argument("out")
    c.add_argument("--turbo", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("checkpoint")
    r.add_argument("out")
    r.add_argument("--text", required=True)
    r.add_argument("--target", default="en")
    r.add_argument("--max-new", type=int, default=64)
    r.add_argument("--turbo", action="store_true")
    r.add_argument("--check", action="store_true")
    r.add_argument("--spec", action="store_true", help="prompt-lookup speculative decoding (greedy's output)")
    r.add_argument("--medusa", action="store_true", help="drafts from the head's draft heads (medusa_head.py)")
    hd = sub.add_parser("head")
    hd.add_argument("out")
    hd.add_argument("--rows", type=int, default=4)
    hd.add_argument("--turbo", action="store_true")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.checkpoint, a.out, a.cache_len, a.rows, a.int4,
               {k: int(v) for k, v in (x.split("=") for x in a.split.split(",") if x)},
               not a.no_fold_gqa, not a.io32)
    elif a.cmd == "compile":
        compile_all(a.out, a.turbo)
    elif a.cmd == "head":
        compile_head(a.out, a.rows, a.turbo)
    else:
        global MEDUSA
        MEDUSA = a.medusa
        run(a.checkpoint, a.out, a.text, a.target, a.max_new, a.turbo, a.check, a.spec, a.medusa)


if __name__ == "__main__":
    main()
