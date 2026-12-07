#!/usr/bin/env python3
"""Greedy Qwen3 decoding on a Hexagon cDSP through onnx-remote-hexagon-worker (row-block programs from export_blocks.py,
compiled by ../onnx_remote/compile_v69.sh). Same loop as ../plamo3/run_phone_spec.py: one chained run_compiled request per
pass, KV caches resident on the device, optional prompt-lookup drafts. The host keeps the embedding, the final norm and the
tied LM head.

  run_q8b.py CHECKPOINT TGHX_DIR [--prompt "The capital of France is" | --ids 785,...] [--host 127.0.0.1 --port 39520]
             [--rows 32] [--cache-len 256] [--max-new 20] [--no-spec] [--max-drafts 8] [--profile] [--check]
"""

import argparse
import glob
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..", "..")
sys.path.insert(0, os.path.join(REPO, "tools", "onnx-remote", "python"))
sys.path.insert(0, os.path.join(REPO, "scripts", "axera"))
sys.path.insert(0, os.path.join(HERE, "..", "plamo3"))

import llm_reference as R  # noqa: E402
import onnx_remote_client as C  # noqa: E402
from run_phone_spec import block_inputs, generate  # noqa: E402


def tokenizer(checkpoint):
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(os.path.join(checkpoint, "tokenizer.json"))
    except ImportError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("tghx_dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=39520)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--cache-len", type=int, default=256)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--ids", help="prompt token ids, comma separated (instead of --prompt)"
    )
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument(
        "--no-spec", action="store_true", help="plain greedy, one token per pass"
    )
    ap.add_argument(
        "--max-drafts",
        type=int,
        default=8,
        help="drafts per pass: each costs a row of the host LM head (151936 x 2048); the device pass costs the same",
    )
    ap.add_argument("--no-chain", action="store_true", help="one request per program")
    ap.add_argument(
        "--profile",
        action="store_true",
        help="split a pass into device / transfer / head",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the prefill logits with the fp32 NumPy reference",
    )
    ap.add_argument(
        "--eval-text",
        help="teacher-forced accuracy instead of generation: run this text through the device in blocks and compare "
        "every position's next-token prediction with the fp32 reference (top-1 agreement, perplexity)",
    )
    ap.add_argument(
        "--eval-tokens", type=int, default=224, help="tokens of --eval-text to use"
    )
    a = ap.parse_args()

    m = R.Model.load(a.checkpoint, cache_bytes=0)
    tok = tokenizer(a.checkpoint)
    if a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        assert tok is not None, "pip install tokenizers, or pass --ids"
        ids = tok.encode(a.prompt).ids
    E = m.E  # [vocab, H] fp32: embedding and the tied head
    gain = m.weight("model.norm.weight")
    head = m.weight("lm_head.weight") if "lm_head.weight" in m._w else E
    nkv, hd, H, RW, C_ = m.nkv, m.hd, m.H, a.rows, a.cache_len

    # artifact ids carry a hash of the artifact: the worker treats a loaded id as attached, so two builds with the same
    # file names (another export or quantization) must not share ids
    progs, blobs = [], {}
    for path in sorted(glob.glob(os.path.join(a.tghx_dir, "chunk_*.tghx"))):
        base = os.path.basename(path)
        lo, hi = (int(x) for x in base[6:-5].split("_"))
        blob = open(path, "rb").read()
        name = f"{hashlib.sha1(blob).hexdigest()[:10]}_{base}"
        blobs[name] = blob
        progs.append((name, lo, hi))
    covered = [i for _, lo, hi in progs for i in range(lo, hi + 1)]
    assert covered == list(range(m.L)), (
        f"programs cover layers {covered}, expected 0..{m.L - 1}"
    )
    # one connection for all passes: a new one per pass restarted TCP slow start (10-14 ms per pass over the network)
    cli = C.Client(a.host, a.port, io_timeout=3600.0, keepalive=True)
    t0 = time.time()
    for n, _, _ in progs:
        cli.load_compiled(n, blobs.pop(n))
    print(f"loaded {len(progs)} programs in {time.time() - t0:.1f}s", flush=True)

    chain = not a.no_chain and len({hi - lo for _, lo, hi in progs}) == 1
    groups = (
        [("+".join(n for n, _, _ in progs), progs[0][1], progs[0][2])]
        if chain
        else progs
    )
    level = C.PROFILING_SUMMARY if a.profile else C.PROFILING_OFF
    ran = set()
    tm = {"rpc": 0.0, "device": 0.0, "head": 0.0}
    per_prog = {}
    first = {}

    def block(tokens, p0):
        hidden, pos, mask, wsel, wmask = block_inputs(E[np.asarray(tokens)], p0, RW, C_)
        for name, lo, hi in groups:
            inputs = [hidden, pos, mask, wsel, wmask]
            for _ in range(
                lo, hi + 1
            ):  # resident caches: zeros on a program's first call, empty after
                inputs += [
                    np.zeros((0,) if name in ran else (nkv, C_, hd), np.float32)
                ] * 2
            ran.add(name)
            tr = time.time()
            resp = cli.request(
                "run_compiled", inputs, artifact_id=name, profiling=level
            )
            tm["rpc"] += time.time() - tr
            for e in resp.profile:
                if e.name == "hexagon_run":
                    prog = e.detail.split()[0] if chain and e.detail else name
                    tm["device"] += e.duration_us / 1e6
                    per_prog[prog] = per_prog.get(prog, 0.0) + e.duration_us / 1e6
            hidden = resp.outputs[0].reshape(RW, H).astype(np.float32)
        th = time.time()
        lg = R.rmsnorm(hidden[: len(tokens)], gain, m.eps) @ head.T
        tm["head"] += time.time() - th
        first.setdefault("prefill", lg)
        return lg

    if a.eval_text:
        with open(a.eval_text, encoding="utf-8") as f:
            ev = tok.encode(f.read()).ids[: a.eval_tokens]
        assert len(ev) <= C_, "the eval text must fit the cache"
        got = np.concatenate([block(ev[p : p + RW], p) for p in range(0, len(ev), RW)])
        ref, _ = m.forward_full(ev)

        def nll(lg):
            lg = lg[:-1].astype(np.float64)
            lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
            return float(np.mean(lse - lg[np.arange(len(lg)), ev[1:]]))

        agree = float((got.argmax(-1) == ref.argmax(-1)).mean())
        print(
            f"eval {len(ev)} tokens: top-1 agreement with fp32 {agree:.3f}, perplexity device "
            f"{np.exp(nll(got)):.3f} vs fp32 {np.exp(nll(ref)):.3f}",
            flush=True,
        )
        return 0

    t_start = time.time()
    t_dec = [0.0]

    def prefilled():
        print(f"prefill {len(ids)} tokens in {time.time() - t_start:.2f}s", flush=True)
        for k in tm:
            tm[k] = 0.0
        per_prog.clear()
        t_dec[0] = time.time()

    def pass_done(i, fed, nd, k, new, dt):
        print(
            f"  pass {i}: fed {fed} (drafts {nd}, accepted {k}) -> {new} in {dt:.2f}s",
            flush=True,
        )

    out, passes, accepted, drafted = generate(
        block,
        ids,
        RW,
        C_,
        a.max_new,
        set(m.eos_ids),
        not a.no_spec,
        pass_done,
        prefilled,
        a.max_drafts,
    )
    dt = time.time() - t_dec[0]
    print(f"generated {out}", flush=True)
    if tok is not None:
        print(f"text: {tok.decode(ids)!r} -> {tok.decode(out)!r}", flush=True)
    n_dec = max(1, len(out) - 1)  # the first token comes from the prefill
    print(
        f"{len(out)} tokens, {passes} decode passes, {dt:.2f}s decode: {dt / n_dec:.3f} s/token, drafts accepted "
        f"{accepted}/{drafted}",
        flush=True,
    )
    if a.profile:
        pp = max(1, passes)
        print(
            f"per pass: rpc {tm['rpc'] / pp:.3f}s (device {tm['device'] / pp:.3f}, transfer+worker "
            f"{(tm['rpc'] - tm['device']) / pp:.3f}) + head {tm['head'] / pp:.3f}",
            flush=True,
        )
        print(
            "device per program per pass: "
            + ", ".join(f"{k} {v / pp * 1e3:.0f} ms" for k, v in per_prog.items()),
            flush=True,
        )
    if a.check:
        ref, _ = m.forward_full(ids)
        got = first["prefill"]
        d = float(np.abs(got - ref).max() / np.abs(ref).max())
        print(
            f"prefill logits vs fp32 reference: rel-max-diff {d:.3e}, last-row argmax {int(np.argmax(got[-1]))} "
            f"(ref {int(np.argmax(ref[-1]))}), row argmax agreement "
            f"{int((got.argmax(-1) == ref.argmax(-1)).sum())}/{len(ids)}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
