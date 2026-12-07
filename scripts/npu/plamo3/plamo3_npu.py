"""PLaMo 3 Translate 2B on the Intel NPU through the NPU driver's own compiler, without OpenVINO.

The decoder layers are exported one per graph by scripts/axera/plamo3_onnx.py (build_block: a block of --rows token
positions, a static KV cache of --cache-len slots), plus an int8 LM head. `compile` writes each as OpenVINO IR
(../ov_ir.py) and has the Level Zero driver's compiler build it (../zenpu.py); `run` loads the blobs through Level Zero.
Only the NPU driver packages are needed (intel-level-zero-npu, intel-driver-compiler-npu). Weights are int8 per column,
or int4 per column from GPTQ codes (--int4 QDIR, from scripts/axera/plamo3_gptq.py --group 0, written as DequantizeLinear
of an INT4 initializer so that the NPU compile keeps them packed). The host keeps the
embedding table (fp16) and the KV caches. The prompt goes in --rows tokens per pass; each generated token is one pass with
one real row (a pass costs about the same either way: the weights' bandwidth dominates).

  python plamo3_npu.py export CHECKPOINT OUT [--cache-len 255] [--rows 16] [--int4 QDIR]
  python plamo3_npu.py compile OUT [--turbo]
  python plamo3_npu.py run CHECKPOINT OUT --text "..." [--target en] [--max-new 64] [--turbo] [--check]

--check runs the float32 numpy reference (plamo3_reference.py) once over the prompt and the generated tokens, and reports
whether the reference's greedy choice after every prefix is the token the NPU picked, and the last-logit error. Weights
are memory-mapped and each layer's are dropped after use, so this fits a host with a few GB of RAM.

Tokenizing needs the checkpoint's tokenization_plamo.py (numba, transformers); TOKENIZER_PYTHON names a Python that has them.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "axera"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))  # zenpu

STOP = (1, 16)  # <|plamo:bos|>, <|plamo:tag|>: the model ends a translation with either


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


def export(checkpoint, out, cache_len, rows, int4):
    import onnx
    import plamo3_onnx as X
    import plamo3_reference as R
    from onnx import TensorProto as T
    from onnx import helper as h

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
                          qsource=qsource)
            if int4:  # INT4 initializers need opset 21 and IR 10
                proto = onnx.load(path, load_external_data=False)
                to_opset21(proto)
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


class Npu:
    """The blobs on the NPU through the Level Zero driver (`../zenpu.py`). Each layer's KV cache lives in that layer
    graph's own input buffers, so a pass copies only the new rows into them."""

    def __init__(self, out, turbo):
        import zenpu

        self.meta = dict({"rows": 1}, **json.load(open(os.path.join(out, "meta.json"))))  # one-token exports had no rows
        dev = zenpu.Device(turbo=turbo)

        def load(name):
            with open(os.path.join(out, name + ".blob"), "rb") as f:
                return dev.graph(f.read())

        L, C, nkv, hd, H, R = (self.meta[k] for k in ["layers", "cache_len", "nkv", "hd", "H", "rows"])
        self.layers = [load("layer%02d" % i) for i in range(L)]
        self.head = load("head")
        self.embed = np.load(os.path.join(out, "embed.npy"), mmap_mode="r")
        self.k = [g.view("past_k_%d" % i, (nkv, C, hd)) for i, g in enumerate(self.layers)]
        self.v = [g.view("past_v_%d" % i, (nkv, C, hd)) for i, g in enumerate(self.layers)]
        for a in self.k + self.v:
            a[...] = 0
        self.pos = 0
        self.layer_s = np.zeros(L)

    def feed(self, tokens, logits_rows):
        """Feed up to `rows` tokens in one pass; returns the logits after each row in `logits_rows`."""
        C, R = self.meta["cache_len"], self.meta["rows"]
        n = len(tokens)
        if not 0 < n <= R or self.pos + n > C:
            raise ValueError("%d tokens at position %d: a pass holds %d, the cache %d" % (n, self.pos, R, C))
        mask = np.full((R, C + R), -1e9, np.float32)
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
        self.pos += n
        logits = []
        for r in logits_rows:
            self.head.view("hidden", (1, H))[...] = hidden[r:r + 1]
            self.head.run()
            logits.append(self.head.view("logits", (-1,)).copy())
        return logits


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


def run(checkpoint, out, text, target, max_new, turbo, check):
    ids = tokenizer_call(checkpoint, "encode", prompt(text, target))
    t = time.time()
    npu = Npu(out, turbo)
    print("loaded in %.1f s; prompt %d tokens" % (time.time() - t, len(ids)), flush=True)
    t = time.perf_counter()
    R = npu.meta["rows"]
    for at in range(0, len(ids), R):
        block = ids[at:at + R]
        logits = npu.feed(block, [len(block) - 1])[0]
    prefill = time.perf_counter() - t
    out_ids, times, all_logits = [], [], [logits]
    while len(out_ids) < max_new:
        nxt = int(np.argmax(logits))
        out_ids.append(nxt)
        if nxt in STOP:
            break
        t = time.perf_counter()
        logits = npu.feed([nxt], [0])[0]
        times.append(time.perf_counter() - t)
        all_logits.append(logits)
    print("translation:", tokenizer_call(checkpoint, "decode", [t for t in out_ids if t not in STOP]), flush=True)
    passes = -(-len(ids) // R) + len(times)
    print("prompt %d tokens in %.2f s; generation %d tokens, median %.0f ms/token; NPU layer launches %.0f ms per pass "
          "(mean over all %d passes), the rest host and LM head" % (
              len(ids), prefill, len(out_ids), 1e3 * np.median(times) if times else 0, 1e3 * npu.layer_s.sum() / passes,
              passes), flush=True)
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
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.checkpoint, a.out, a.cache_len, a.rows, a.int4)
    elif a.cmd == "compile":
        compile_all(a.out, a.turbo)
    else:
        run(a.checkpoint, a.out, a.text, a.target, a.max_new, a.turbo, a.check)


if __name__ == "__main__":
    main()
