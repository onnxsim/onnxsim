"""Medusa draft heads for PLaMo 3 Translate on the NPU (`plamo3_npu.py run --medusa`, `medusa_head.py`), trained on a
CUDA GPU against the NPU build's own int4 weights.

A draft head k (1..K) maps the final-norm hidden state h_t to y = h + silu(W_k h + b_k), and the frozen LM head turns y
into a guess of token t + 1 + k. The NPU runs them in the LM head's graph: a pass's rows and the heads' rows go
through one sweep of the LM head's weights (16 rows cost what 4 do), so drafts for the next pass come for about 0.2 ms.

  medusa_train.py gen OUT.jsonl --n 24000 --wiki-ja P --wiki-en P --web-ja P --web-en P   # the int4 model's translations
  medusa_train.py feats OUT.jsonl FEATS.pt                       # its hidden states at every output position
  medusa_train.py train FEATS.pt HEADS.npz [--k 3] [--epochs 3]  # the heads (W [K, H, H], b [K, H])
  medusa_train.py eval FEATS.pt HEADS.npz                        # tokens a pass, chain and tree, offline

Every command takes --checkpoint (pfnet/plamo-3-translate-2b) and --gptq (plamo3_gptq.py --group 0 --head output: the
layer codes NN.npz and head.npz); the GPU model is the checkpoint with those int4 matrices dequantized into it, so the
training targets are the NPU's greedy choices (bf16 targets lose about 0.1 token a pass). The sources are parquet files
with a `text` column (Wikipedia, FineWeb): one paragraph a document, ja->en and en->ja. Needs torch (CUDA),
transformers 4.57 (the checkpoint's remote code), pyarrow.
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plamo3_npu import STOP, prompt  # noqa: E402

MATS = {"qkv": "mixer.qkv_proj", "o": "mixer.o_proj", "gu": "mlp.gate_up_proj", "d": "mlp.down_proj"}


def dequant(q, s):
    """GPTQ codes q [out, in] and scales s [in / G, out] -> float32 [out, in]."""
    G = q.shape[1] // s.shape[0]
    return (q.astype(np.float32).reshape(q.shape[0], s.shape[0], G) * s.T[:, :, None]).reshape(q.shape)


def load_model(checkpoint, gptq):
    """The checkpoint on the GPU in bf16, its layer matrices and lm_head replaced by the int4 build's."""
    import torch
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=True, dtype=torch.bfloat16)
    for i, layer in enumerate(m.model.layers.layers):
        z = np.load(os.path.join(gptq, "%02d.npz" % i))
        for k, path in MATS.items():
            mod = layer.get_submodule(path)
            mod.weight.data = torch.from_numpy(dequant(z[k + "_q"], z[k + "_s"])).to(torch.bfloat16)
    m.lm_head.weight.data = lm_head(gptq).cpu()
    return m.cuda().eval()


def lm_head(gptq):
    import torch

    z = np.load(os.path.join(gptq, "head.npz"))
    return torch.from_numpy(dequant(z["q"], z["s"])).to(torch.bfloat16).cuda()


def paragraphs(path, lo, hi, n, rng, docs_max=200000):
    import pyarrow.parquet as pq

    f, docs = pq.ParquetFile(path), []
    for g in range(f.num_row_groups):
        docs += f.read_row_group(g, columns=["text"]).column("text").to_pylist()
        if len(docs) >= docs_max:
            break
    rng.shuffle(docs)
    out = []
    for doc in docs:
        ps = [p.strip() for p in doc.split("\n") if lo <= len(p.strip()) <= hi and "|" not in p and "http" not in p]
        if ps:
            out.append(rng.choice(ps))
        if len(out) >= n:
            break
    return out


def gen(a):
    """Greedy translations, batched by prompt length; resumes past the lines already in OUT."""
    import torch
    from transformers import AutoTokenizer

    rng = random.Random(a.seed)
    q = a.n // 4
    src = [(p, "en") for path in (a.wiki_ja, a.web_ja) for p in paragraphs(path, 30, 300, q, rng)]
    src += [(p, "ja") for path in (a.wiki_en, a.web_en) for p in paragraphs(path, 60, 700, q, rng)]
    rng.shuffle(src)
    tok = AutoTokenizer.from_pretrained(a.checkpoint, trust_remote_code=True)
    enc = [tok(prompt(s, t)).input_ids for s, t in src]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    m = load_model(a.checkpoint, a.gptq)
    at = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    f, t0, ntok = open(a.out, "a"), time.time(), 0
    while at < len(order):
        B = max(4, min(64, 9000 // len(enc[order[at]])))  # the KV cache of a batch within 8 GB
        idx = order[at:at + B]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), 3, dtype=torch.long)  # left-padded with <pad>
        att = torch.zeros_like(ids)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]):] = torch.tensor(enc[i])
            att[r, L - len(enc[i]):] = 1
        with torch.no_grad():
            out = m.generate(ids.cuda(), attention_mask=att.cuda(), max_new_tokens=int(L * 1.5) + 16, do_sample=False,
                             eos_token_id=list(STOP), pad_token_id=3)
        for r, i in enumerate(idx):
            g = out[r, L:].tolist()
            end = next((j for j, x in enumerate(g) if x in STOP), len(g) - 1)
            ntok += end + 1
            f.write(json.dumps({"ids": enc[i] + g[:end + 1], "p": len(enc[i])}) + "\n")
        f.flush()
        at += len(idx)
        print("%d/%d %d tokens %.0f tokens/s" % (at, len(order), ntok, ntok / (time.time() - t0)), flush=True)


def feats(a):
    """h (bf16 [N, H]): the final norm's output at every position from the prompt's last on; tok (int32 [N, 5]): the
    tokens 1 .. 5 after each (-1 past the end)."""
    import torch

    m = load_model(a.checkpoint, a.gptq)
    cap = {}
    m.lm_head.register_forward_hook(lambda mod, i, o: cap.__setitem__("h", i[0]))
    hs, ts, agree = [], [], 0
    with torch.no_grad():
        for n, line in enumerate(open(a.data)):
            d = json.loads(line)
            ids, first = d["ids"], d["p"] - 1
            lg = m(torch.tensor([ids]).cuda()).logits[0]
            agree += int((lg[first:-1].argmax(-1).cpu() == torch.tensor(ids[first + 1:])).sum())
            hs.append(cap["h"][0, first:len(ids) - 1].cpu())
            T = len(ids) - 1 - first
            t = torch.full((T, 5), -1, dtype=torch.int32)
            for k in range(5):
                nxt = ids[first + 1 + k:]
                t[:min(T, len(nxt)), k] = torch.tensor(nxt[:T], dtype=torch.int32)
            ts.append(t)
            if n % 1000 == 0:
                print(n, flush=True)
    tok = torch.cat(ts)
    print("%d rows; the forward's greedy choice is the generated token at %.4f of them" % (len(tok), agree / len(tok)))
    torch.save({"h": torch.cat(hs), "tok": tok}, a.out)


def heads_apply(h, W, b, k):
    import torch

    return h + torch.nn.functional.silu(h @ W[k].T + b[k])


def train(a):
    import torch

    torch.manual_seed(0)
    Wlm = lm_head(a.gptq)
    d = torch.load(a.feats)
    H, T = d["h"], d["tok"].long()
    perm = torch.randperm(len(H))
    nval = min(20000, len(H) // 20)
    val, tr = perm[:nval], perm[nval:]
    K, D = a.k, H.shape[1]
    W = torch.zeros(K, D, D, device="cuda", requires_grad=True)  # zero heads: y = h, the LM head's own guess
    b = torch.zeros(K, D, device="cuda", requires_grad=True)
    BS = 2048
    steps = int(a.epochs * len(tr) / BS)
    opt = torch.optim.AdamW([W, b], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 100) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    for s in range(steps):
        i = tr[torch.randint(len(tr), (BS,))]
        h, t = H[i].cuda().float(), T[i].cuda()
        loss = 0
        for k in range(K):
            lg = (heads_apply(h, W, b, k).to(torch.bfloat16) @ Wlm.T).float()
            loss = loss + torch.nn.functional.cross_entropy(lg, t[:, k + 1], ignore_index=-1) * 0.8 ** k
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 500 == 0 or s == steps - 1:
            print("step %d loss %.3f; held-out: %s" % (s, loss.item(), score(H[val], T[val], W.detach(), b.detach(), Wlm)),
                  flush=True)
    np.savez(a.out, W=W.detach().cpu().numpy(), b=b.detach().cpu().numpy())


def score(H, T, W, b, Wlm):
    """Tokens a pass of 4 rows: the chain of the heads' best guesses, and the tree [a1, a2 after a1, b1] (b1 the first
    head's second best), plus each head's top-1 rate."""
    import torch

    sums, n = np.zeros(5), 0
    with torch.no_grad():
        for at in range(0, len(H), 4096):
            h, t = H[at:at + 4096].cuda().float(), T[at:at + 4096].cuda()
            top = [torch.topk(heads_apply(h, W, b, k).to(torch.bfloat16) @ Wlm.T, 2, -1).indices for k in range(len(W))]
            hit = [(top[k][:, 0] == t[:, k + 1]) & (t[:, k + 1] >= 0) for k in range(len(W))]
            b1 = (top[0][:, 1] == t[:, 1]) & (t[:, 1] >= 0)
            run, ok = torch.zeros(len(h), device="cuda"), torch.ones(len(h), dtype=torch.bool, device="cuda")
            for x in hit[:3]:
                ok = ok & x
                run += ok
            sums += [run.sum().item(), (hit[0].float() + (hit[0] & hit[1]).float() + b1.float()).sum().item(),
                     hit[0].sum().item(), hit[1].sum().item(), hit[2].sum().item()]
            n += len(h)
    s = sums / n
    return "chain %.3f tree %.3f tokens a pass; heads' top-1 %.3f %.3f %.3f" % (1 + s[0], 1 + s[1], s[2], s[3], s[4])


def evaluate(a):
    import torch

    d, w = torch.load(a.feats), np.load(a.heads)
    print(score(d["h"], d["tok"].long(), torch.from_numpy(w["W"]).cuda(), torch.from_numpy(w["b"]).cuda(), lm_head(a.gptq)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=next(iter(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--pfnet--plamo-3-translate-2b/snapshots/*"))), None))
    ap.add_argument("--gptq", required=True, help="plamo3_gptq.py --group 0 --head output directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("out")
    g.add_argument("--n", type=int, default=24000)
    g.add_argument("--seed", default="b")
    for name in ("wiki-ja", "wiki-en", "web-ja", "web-en"):
        g.add_argument("--" + name, required=True, help="a parquet file with a text column")
    f = sub.add_parser("feats")
    f.add_argument("data")
    f.add_argument("out")
    t = sub.add_parser("train")
    t.add_argument("feats")
    t.add_argument("out")
    t.add_argument("--k", type=int, default=3)
    t.add_argument("--epochs", type=float, default=3)
    t.add_argument("--lr", type=float, default=1e-3)
    e = sub.add_parser("eval")
    e.add_argument("feats")
    e.add_argument("heads")
    a = ap.parse_args()
    {"gen": gen, "feats": feats, "train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
