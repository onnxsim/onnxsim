"""PLaMo 3 Translate 2B translating several texts at once: every pass fills its rows from up to --active sequences,
one row for each sequence that is generating, the rest with the prompts of sequences still reading theirs
(feed_rows() of plamo_decode.Ours or ../plamo3/plamo3_npu.Npu: per-row positions, slots and masks). A pass costs
about what a pass of one row does, so the rows a single translation leaves empty while it generates carry other
texts' tokens. Each text's output is greedy decoding's, as if it ran alone (the logits differ by fp16 summation
order: its keys sit in other slots).

The prompt template's head (every text's first tokens, up to its input) is fed once and its slots shared by every
sequence (SHARED). Measured: ../plamo3/README.md, "Several texts at once".

Usage: NPU_COMPILER_SRC=... TOKENIZER_PYTHON=... python plamo_batch.py CHECKPOINT OUT HEAD_DIR --text-file F
           [--target en] [--active 4] [--max-new 120] [--compare 1] [--sentences]
F has one text a line (--sentences: each line's sentences apart, joined again after). --compare N runs the texts again
N at a time (1: one after another) and checks the tokens. OUT is a build of plamo_decode.py (our programs, HEAD_DIR's
head) or an export of ../plamo3/plamo3_npu.py with its head_rR.blob (the compiler's blobs, more rows a pass; HEAD_DIR
unused).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import deque

import numpy as np
import plamo_decode as D

P = D.P


class Seq:
    def __init__(self, i, ids, start):
        self.i, self.ids, self.fed, self.out, self.slots, self.logits = i, ids, start, [], [], []
        self.done = False

    def next_rows(self, room):
        """(position, token) of the rows this sequence feeds next, at most `room`: its next prompt tokens, or the
        token it generated last."""
        if self.fed < len(self.ids):
            n = min(room, len(self.ids) - self.fed)
            return [(self.fed + j, self.ids[self.fed + j]) for j in range(n)]
        return [(len(self.ids) + len(self.out) - 1, self.out[-1])] if room else []


def translate(npu, prompts, max_new, active, shared=0, keep_logits=False):
    """Greedy translations of the token-id lists `prompts`, up to `active` at a time; `shared` first tokens common to
    all of them, fed once. Returns (outputs, the logits of each output token (with `keep_logits`; a row is 107520
    floats), passes, seconds)."""
    S, pool = npu.meta["rows"], npu.pool()
    free = deque(range(pool))
    t0 = time.perf_counter()
    passes = 0
    if shared:
        for at in range(0, shared, S):
            rows = [(npu.SHARED, p, prompts[0][p], free.popleft()) for p in range(at, min(at + S, shared))]
            npu.feed_rows(rows, [])
            passes += 1
    queue = deque(range(len(prompts)))
    live, seqs, restarts = [], {}, 0
    # A sequence is let in when its prompt and as many generated tokens fit in the free slots besides what the live
    # ones still expect (a translation is about as long as its input); when a pass would find too few slots, the
    # sequence let in last starts over later (greedy decoding gives it the same tokens again).
    expect = lambda s: max(0, len(s.ids) - s.fed) + max(0, min(max_new, len(s.ids) - shared) - len(s.out))  # noqa: E731
    if max(len(p) - shared + max_new for p in prompts) > pool - shared:
        raise ValueError("a text needs %d slots, there are %d" % (max(len(p) for p in prompts) - shared + max_new,
                                                                  pool - shared))
    while queue or live:
        while queue and len(live) < active:
            s = Seq(queue[0], prompts[queue[0]], shared)
            if live and expect(s) + sum(map(expect, live)) > len(free):
                break
            queue.popleft()
            seqs[s.i] = s
            live.append(s)
        while len(free) < S and len(live) > 1:
            s = live.pop()
            npu.release(s.i)
            free.extend(s.slots)
            queue.appendleft(s.i)
            restarts += 1
        rows, owner = [], []  # owner: (seq, takes the logits)
        for s in sorted(live, key=lambda s: s.fed < len(s.ids)):  # generating sequences first: one row each
            for p, tok in s.next_rows(S - len(rows)):
                rows.append((s.i, p, tok, free.popleft()))
                s.slots.append(rows[-1][3])
                owner.append((s, p == len(s.ids) + len(s.out) - 1))
                s.fed = max(s.fed, p + 1)
        want = [j for j, (_, w) in enumerate(owner) if w]
        logits = npu.feed_rows(rows, want)
        passes += 1
        for j, lg in zip(want, logits):
            s = owner[j][0]
            s.out.append(int(np.argmax(lg)))
            if keep_logits:
                s.logits.append(np.array(lg))  # feed_rows rows can be views of the head output
            if s.out[-1] in P.STOP or len(s.out) >= max_new:
                s.done = True
        for s in [s for s in live if s.done]:
            live.remove(s)
            npu.release(s.i)
            free.extend(s.slots)
    seconds = time.perf_counter() - t0
    if shared:
        npu.release(npu.SHARED)
        free.extend(range(pool))  # every sequence has left
    if restarts:
        print("%d restarts (too few free slots)" % restarts, flush=True)
    return [seqs[i].out for i in range(len(prompts))], [seqs[i].logits for i in range(len(prompts))], passes, seconds


def tokenize(checkpoint, what, items):
    """P.tokenizer_call() on a list in one process: encode strings to ids, or decode id lists."""
    code = ("import importlib.util, json, os, sys\n"
            "c = sys.argv[1]\n"
            "spec = importlib.util.spec_from_file_location('tp', os.path.join(c, 'tokenization_plamo.py'))\n"
            "tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)\n"
            "t = tp.Plamo3Tokenizer(vocab_file=os.path.join(c, 'tokenizer.jsonl'))\n"
            "p = json.loads(sys.stdin.read())\n"
            "print(json.dumps([t(x, add_special_tokens=True)['input_ids'] for x in p] if sys.argv[2] == 'encode' else "
            "[t.decode(x, skip_special_tokens=True) for x in p]))\n")
    python = os.environ.get("TOKENIZER_PYTHON", sys.executable)
    r = subprocess.run([python, "-c", code, checkpoint, what], input=json.dumps(items), capture_output=True, text=True,
                       check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def report(name, outs, passes, seconds, prompts):
    gen = sum(len(o) for o in outs)
    print("%s: %d texts, %d prompt + %d generated tokens in %d passes, %.2f s: %.1f generated tokens/s, %.1f ms a "
          "pass" % (name, len(outs), sum(map(len, prompts)), gen, passes, seconds, gen / seconds, 1e3 * seconds / passes),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("head_dir")
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--target", default="en")
    ap.add_argument("--active", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--compare", type=int, nargs="*", default=[], help="also run N at a time, and compare tokens")
    ap.add_argument("--no-shared", action="store_true", help="feed the template's head with every text")
    ap.add_argument("--turbo", action="store_true")
    ap.add_argument("--sentences", action="store_true", help="translate each line's sentences apart, then join them")
    ap.add_argument("--output", help="write the translations there, one a line of F")
    a = ap.parse_args()
    lines = [t.strip() for t in open(a.text_file, encoding="utf-8") if t.strip()]
    if a.sentences:  # after 。！？ or . ! ? and a space
        parts = [[x for x in re.split(r"(?<=[。！？])|(?<=[.!?])\s+", t) if x and x.strip()] for t in lines]
    else:
        parts = [[t] for t in lines]
    texts = [x.strip() for p in parts for x in p]
    prompts = [[P.BOS] + ids for ids in tokenize(a.checkpoint, "encode", [P.prompt(t, a.target) for t in texts])]
    shared = 0
    if not a.no_shared:  # the template's head, the same in every prompt
        while all(len(p) > shared + 1 and p[shared] == prompts[0][shared] for p in prompts):
            shared += 1
    t = time.time()
    if os.path.exists(os.path.join(a.out, "meta.json")):  # the compiler's blobs (plamo3_npu.py export, compile, head)
        npu = P.Npu(a.out, a.turbo)
    else:
        npu = D.Ours(a.out, a.head_dir, a.checkpoint, a.turbo)
    print("loaded in %.1f s; %d texts, %d shared prompt tokens, %d slots" % (time.time() - t, len(texts), shared,
                                                                            npu.pool()), flush=True)
    runs = {}
    for active in [a.active] + a.compare:
        outs, logits, passes, seconds = translate(npu, prompts, a.max_new, active, shared, bool(a.compare))
        report("%d at a time" % active, outs, passes, seconds, prompts)
        runs[active] = (outs, logits)
    outs = runs[a.active][0]
    done = [t.strip() for t in tokenize(a.checkpoint, "decode", [[t for t in o if t not in P.STOP] for o in outs])]
    at, joined = 0, []
    for i, p in enumerate(parts):
        glue = "" if a.target.lower() in ("ja", "japanese", "zh", "chinese") else " "
        joined.append(glue.join(done[at:at + len(p)]).replace("\n", " "))
        print("[%d] %s" % (i, joined[-1]), flush=True)
        at += len(p)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write("\n".join(joined) + "\n")
    for active in a.compare:
        other, ol = runs[active]
        same = sum(x == y for x, y in zip(outs, other))
        err = max(float(np.abs(np.asarray(p) - np.asarray(q)).max()) for x, y in zip(runs[a.active][1], ol)
                  for p, q in zip(x, y))
        print("%d at a time against %d: %d of %d texts the same tokens; largest logit difference %.4g" % (
            a.active, active, same, len(outs), err), flush=True)


if __name__ == "__main__":
    sys.exit(main())
