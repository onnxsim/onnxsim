"""PLaMo 3 Translate 2B on the Intel NPU through OpenVINO's own compiler (the baseline for our own generator).

The decoder layers are exported one per graph by scripts/axera/plamo3_onnx.py (build_chunk: one token, a static KV cache of
--cache-len slots, int8 per-column weights dequantized in the graph), plus an int8 LM head; OpenVINO compiles each for the
NPU. The host keeps the embedding table (fp16) and the KV caches, and feeds one token at a time: the prompt token by token,
then greedy decoding.

  python plamo3_npu.py export CHECKPOINT OUT [--cache-len 255]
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


def export(checkpoint, out, cache_len):
    import onnx  # noqa: F401
    import plamo3_onnx as X
    import plamo3_reference as R
    from onnx import TensorProto as T
    from onnx import helper as h

    os.makedirs(out, exist_ok=True)
    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    for i in range(model.L):
        path = os.path.join(out, "layer%02d.onnx" % i)
        if not os.path.exists(path):
            t = time.time()
            X.build_chunk(model, [i], path, cache_len=cache_len, external=True, int8=True)
            print("layer %d exported in %.0f s" % (i, time.time() - t), flush=True)
        model._cache.clear()
    path = os.path.join(out, "head.onnx")
    if not os.path.exists(path):
        b = X._Builder()
        c = X._common(b, model)
        x = b.rms("hidden", b.const("g_norm", 1.0 + model.w("model.norm.weight")), c["eps"])
        w = X._qconst(b, "lm_head", model.w("lm_head.weight").T.copy())
        b.nodes.append(h.make_node("MatMul", [x, w], ["logits"]))
        graph = h.make_graph(b.nodes, "plamo3_head", [h.make_tensor_value_info("hidden", T.FLOAT, [1, model.H])],
                             [h.make_tensor_value_info("logits", T.FLOAT, [1, model.c["vocab_size"]])], b.inits)
        proto = h.make_model(graph, opset_imports=[h.make_opsetid("", X.OPSET)])
        proto.ir_version = 9
        X._save(proto, path, True)
        model._cache.clear()
    path = os.path.join(out, "embed.npy")
    if not os.path.exists(path):
        np.save(path, model.w("model.embed_tokens.weight").astype(np.float16))
    json.dump(dict(cache_len=cache_len, layers=model.L, H=model.H, nkv=model.nkv, hd=model.hd),
              open(os.path.join(out, "meta.json"), "w"))


def config(turbo):
    return {"NPU_TURBO": "YES"} if turbo else {}


def compile_all(out, turbo):
    import openvino as ov

    core = ov.Core()
    meta = json.load(open(os.path.join(out, "meta.json")))
    for name in ["layer%02d" % i for i in range(meta["layers"])] + ["head"]:
        blob = os.path.join(out, name + ".blob")
        if os.path.exists(blob):
            continue
        t = time.time()
        compiled = core.compile_model(os.path.join(out, name + ".onnx"), "NPU", config(turbo))
        with open(blob + ".part", "wb") as f:
            f.write(compiled.export_model().getvalue())
        os.replace(blob + ".part", blob)  # a failed run leaves no blob that looks finished
        print("%s compiled in %.0f s, %.0f MB" % (name, time.time() - t, os.path.getsize(blob) / 2**20), flush=True)
        del compiled


class Npu:
    def __init__(self, out, turbo):
        import openvino as ov

        core = ov.Core()
        self.meta = json.load(open(os.path.join(out, "meta.json")))

        def load(name):
            with open(os.path.join(out, name + ".blob"), "rb") as f:
                return core.import_model(f.read(), "NPU", config(turbo)).create_infer_request()

        self.layers = [load("layer%02d" % i) for i in range(self.meta["layers"])]
        self.head = load("head")
        self.embed = np.load(os.path.join(out, "embed.npy"), mmap_mode="r")
        C, nkv, hd = self.meta["cache_len"], self.meta["nkv"], self.meta["hd"]
        self.k = np.zeros((self.meta["layers"], nkv, C, hd), np.float32)
        self.v = np.zeros_like(self.k)
        self.pos = 0
        self.layer_s = np.zeros(self.meta["layers"])

    def step(self, token):
        """Feed one token; returns the logits after it."""
        C = self.meta["cache_len"]
        if self.pos >= C:
            raise ValueError("the cache holds %d tokens" % C)
        mask = np.full((1, C + 1), -1e9, np.float32)
        mask[0, :self.pos] = 0
        mask[0, C] = 0  # the new token
        hidden = self.embed[token][None].astype(np.float32)
        pos = np.array([self.pos], np.int64)
        for i, r in enumerate(self.layers):
            t = time.perf_counter()
            res = r.infer({"hidden": hidden, "position_ids": pos, "attn_mask": mask,
                           "past_k_%d" % i: self.k[i], "past_v_%d" % i: self.v[i]})
            self.layer_s[i] += time.perf_counter() - t
            hidden = np.array(res["hidden_out"])
            self.k[i][:, self.pos] = np.array(res["k_new_%d" % i])[:, 0]
            self.v[i][:, self.pos] = np.array(res["v_new_%d" % i])[:, 0]
        self.pos += 1
        return np.array(self.head.infer({"hidden": hidden})["logits"])[0]


def reference_logits(checkpoint, ids):
    """Float32 logits of the reference after every prefix of `ids`, one layer's weights in memory at a time."""
    import plamo3_reference as R

    model = R.Plamo3Reference.from_checkpoint(checkpoint)
    h = model.w("model.embed_tokens.weight")[np.asarray(ids)].astype(np.float32)
    model._cache.clear()
    for i in range(model.L):
        h = model.layer(i, h)
        model._cache.clear()
    h = model.rms(h, model.w("model.norm.weight"), 1.0)
    return h @ model.w("lm_head.weight").T


def run(checkpoint, out, text, target, max_new, turbo, check):
    ids = tokenizer_call(checkpoint, "encode", prompt(text, target))
    t = time.time()
    npu = Npu(out, turbo)
    print("loaded in %.1f s; prompt %d tokens" % (time.time() - t, len(ids)), flush=True)
    t = time.perf_counter()
    for token in ids:
        logits = npu.step(token)
    prefill = time.perf_counter() - t
    out_ids, times, all_logits = [], [], [logits]
    while len(out_ids) < max_new:
        nxt = int(np.argmax(logits))
        out_ids.append(nxt)
        if nxt in STOP:
            break
        t = time.perf_counter()
        logits = npu.step(nxt)
        times.append(time.perf_counter() - t)
        all_logits.append(logits)
    print("translation:", tokenizer_call(checkpoint, "decode", [t for t in out_ids if t not in STOP]), flush=True)
    steps = len(ids) + len(times)
    print("prompt %.2f s (%.0f ms/token); generation %d tokens, median %.0f ms/token; NPU layer launches %.0f ms/token "
          "(mean over all %d steps), the rest host and LM head" % (
              prefill, 1e3 * prefill / len(ids), len(out_ids), 1e3 * np.median(times) if times else 0,
              1e3 * npu.layer_s.sum() / steps, steps), flush=True)
    del npu  # the reference needs the memory
    if check:
        seq = ids + out_ids
        ref = reference_logits(checkpoint, seq[:len(ids) + len(all_logits) - 1])
        ref = ref[len(ids) - 1:]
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
        export(a.checkpoint, a.out, a.cache_len)
    elif a.cmd == "compile":
        compile_all(a.out, a.turbo)
    else:
        run(a.checkpoint, a.out, a.text, a.target, a.max_new, a.turbo, a.check)


if __name__ == "__main__":
    main()
