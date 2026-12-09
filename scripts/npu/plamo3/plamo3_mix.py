"""PLaMo 3 Translate 2B with some layers in int8 and the rest in int4: each layer is its own blob, so a mixed build is an
int4 export and an int8 export of the same shape (plamo3_npu.py export --rows R --cache-len C, compile, head --rows R)
with some of its layer blobs taken from the other. Measured: README.md, "int4 and int8 layers mixed".

  python plamo3_mix.py mix OUT INT4_DIR INT8_DIR [--int8 3,17,...] [--head int4|int8]
  python plamo3_mix.py score CHECKPOINT OUT --src F --ref G --target en [--save A.npz] [--against B.npz] [-n 100]

`mix` makes OUT of links to the two builds' files: the layers named by --int8 (indices, or "all") and the head named by
--head from INT8_DIR, the rest from INT4_DIR.

`score` feeds each source line's prompt followed by the reference translation (the same line of G), 32 rows a pass
across texts (Npu.feed_rows), and reports the mean negative log-likelihood of the reference's tokens and how often the
build's best guess is the reference token. --save keeps the best guesses; --against reports how often they equal a
saved run's (another build's, for example all int8). The texts are teacher-forced, so a build's score does not depend
on what it generated earlier. The model is sure of most tokens (median nll 0.004) and very wrong on a few, so the mean
nll moves with those few; KL to a saved run is the smoother measure of one layer's change.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "dpu-probes"))
import plamo3_npu as P  # noqa: E402


def mix(out, int4_dir, int8_dir, int8_layers, head):
    meta4 = json.load(open(os.path.join(int4_dir, "meta.json")))
    meta8 = json.load(open(os.path.join(int8_dir, "meta.json")))
    for k in ["cache_len", "rows", "layers"]:
        if meta4[k] != meta8[k]:
            raise ValueError("%s differs: %s %s, %s %s" % (k, int4_dir, meta4[k], int8_dir, meta8[k]))
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(out):
        if name.endswith(".blob") or name in ("embed.npy", "meta.json"):
            os.remove(os.path.join(out, name))

    def link(src_dir, name):
        os.symlink(os.path.abspath(os.path.join(src_dir, name)), os.path.join(out, name))

    for i in range(meta4["layers"]):
        link(int8_dir if i in int8_layers else int4_dir, "layer%02d.blob" % i)
    hd = int8_dir if head == "int8" else int4_dir
    for name in os.listdir(hd):
        if name.startswith("head") and name.endswith(".blob"):
            link(hd, name)
    link(int4_dir, "embed.npy")
    json.dump(dict(meta4, int4=len(int8_layers) < meta4["layers"], int8_layers=sorted(int8_layers), head=head),
              open(os.path.join(out, "meta.json"), "w"))


TOP = 64


def score(npu, seqs, ref_lengths, against=None):
    """Teacher-forced passes over `seqs` (token lists, the last ref_lengths[i] of them a reference); returns, per text,
    the negative log-likelihoods and the best guesses at the reference's tokens, the TOP most likely tokens and their
    log-probabilities, and the log-probabilities of `against`'s (per text, per token: token ids)."""
    R, C = npu.meta["rows"], npu.pool()
    free = list(range(C))
    queue = list(range(len(seqs)))
    live = {}  # text -> [next token, slots]
    nll = [[] for _ in seqs]
    best = [[] for _ in seqs]
    tops = [[] for _ in seqs]  # (TOP most likely tokens, their log-probabilities, log-probabilities of against's)
    passes = 0
    t = time.perf_counter()
    while queue or live:
        while queue and len(free) >= len(seqs[queue[0]]) and len(live) < R:
            i = queue.pop(0)
            live[i] = [0, [free.pop(0) for _ in seqs[i]]]
        rows, want = [], []
        for i, (at, slots) in live.items():
            s = seqs[i]
            first = len(s) - ref_lengths[i] - 1  # the row whose logits predict the reference's first token
            while at < len(s) and len(rows) < R:
                if at >= first and at + 1 < len(s):
                    want.append((len(rows), i, s[at + 1]))
                rows.append((i, at, s[at], slots[at]))
                at += 1
            live[i][0] = at
            if len(rows) == R:
                break
        logits = npu.feed_rows(rows, [w[0] for w in want])
        passes += 1
        for (_, i, tok), lg in zip(want, logits):
            lg = np.asarray(lg, np.float64)
            m = lg.max()
            lp = lg - (m + np.log(np.exp(lg - m).sum()))
            nll[i].append(-lp[tok])
            top = np.argpartition(lp, -TOP)[-TOP:]
            best[i].append(int(lg.argmax()))
            other = lp[against[i][len(tops[i])]] if against is not None else None
            tops[i].append((top, lp[top].astype(np.float32), other))
        for i in [i for i, (at, _) in live.items() if at == len(seqs[i])]:
            npu.release(i)
            free.extend(live.pop(i)[1])
    return nll, best, tops, passes, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mix")
    m.add_argument("out")
    m.add_argument("int4_dir")
    m.add_argument("int8_dir")
    m.add_argument("--int8", default="", help="comma-separated layer indices, or all")
    m.add_argument("--head", choices=["int4", "int8"], default="int4")
    s = sub.add_parser("score")
    s.add_argument("checkpoint")
    s.add_argument("out")
    s.add_argument("--src", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--target", default="en")
    s.add_argument("-n", type=int, default=100)
    s.add_argument("--save")
    s.add_argument("--against")
    s.add_argument("--turbo", action="store_true")
    a = ap.parse_args()
    if a.cmd == "mix":
        layers = json.load(open(os.path.join(a.int4_dir, "meta.json")))["layers"]
        chosen = set(range(layers)) if a.int8 == "all" else {int(x) for x in a.int8.split(",") if x}
        mix(a.out, a.int4_dir, a.int8_dir, chosen, a.head)
        return
    from plamo_batch import tokenize
    src = [t.strip() for t in open(a.src, encoding="utf-8") if t.strip()][:a.n]
    ref = [t.strip() for t in open(a.ref, encoding="utf-8") if t.strip()][:a.n]
    prompts = tokenize(a.checkpoint, "encode", [P.prompt(t, a.target) for t in src])
    refs = tokenize(a.checkpoint, "encode", ref)
    seqs = [[P.BOS] + p + r for p, r in zip(prompts, refs)]
    t = time.time()
    npu = P.Npu(a.out, a.turbo)
    print("loaded in %.1f s" % (time.time() - t), flush=True)
    z = np.load(a.against) if a.against else None
    split = np.cumsum([len(r) for r in refs])[:-1]
    nll, best, tops, passes, seconds = score(npu, seqs, [len(r) for r in refs],
                                             np.split(z["top"], split) if z is not None else None)
    tops = [x for t in tops for x in t]
    flat = np.concatenate([np.array(x) for x in nll])
    hit = np.mean([b == r for bs, rs in zip(best, refs) for b, r in zip(bs, rs)])
    line = "%s: %d texts, %d reference tokens, %d passes in %.1f s; nll %.4f, top-1 = reference %.4f" % (
        a.out, len(seqs), flat.size, passes, seconds, flat.mean(), hit)
    if a.against:
        # KL(other || this) over the other run's TOP most likely tokens, which hold nearly all of its probability
        kl = [np.sum(np.exp(olp) * (olp - lp)) for olp, (_, _, lp) in zip(z["top_lp"], tops)]
        line += ", top-1 = %s's %.4f, KL %.5f" % (os.path.basename(a.against), np.mean(np.concatenate(best) == z["best"]),
                                                  np.mean(kl))
    print(line, flush=True)
    if a.save:
        np.savez(a.save, best=np.concatenate(best), nll=flat, top=np.array([t for t, _, _ in tops]),
                 top_lp=np.array([lp for _, lp, _ in tops]))


if __name__ == "__main__":
    main()
