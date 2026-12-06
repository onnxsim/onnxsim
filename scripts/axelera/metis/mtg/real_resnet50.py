"""Accuracy check with real weights: torchvision's pretrained ResNet-50 (IMAGENET1K_V1), post-training quantized
into the mtg ResNet-50 (models.resnet50) and run in tinygrad, lowered, and on the card.

    # 1. host with torch + torchvision + the weights: fold BN, measure activation ranges, preprocess the images
    python real_resnet50.py prep IMAGENETTE_DIR prep.npz [N_EVAL=500] [N_CAL=64]
    # 2. tinygrad (CPU): quantize, run the traced graph and the lowered IR on all images, save the model for the card
    CC=/usr/bin/clang DEV=CPU python real_resnet50.py quant prep.npz r50real.pkl
    # 3. card: run every image, check bit-exact vs the lowered IR on the first BB, report top-1
    WORKDIR=$PWD/w_r50real python real_resnet50.py device r50real.pkl

Imagenette (https://github.com/fastai/imagenette) holds 10 ImageNet classes; top-1 is the argmax over all 1000
logits against the ImageNet index of each image's class.

Quantization (symmetric, per-tensor activations, per-output-channel weights):
  - each activation tensor t has a scale s_t from the calibration images (percentile PCT of |value|; / 255 for
    relu outputs, which are uint8, / 127 otherwise);
  - a residual add needs its two inputs and its output on one scale, so every block of a stage shares one scale
    (the max over the stage's block outputs and the downsample conv's output);
  - conv: w_q = round(W / s_w), m = s_w * s_x / s_y, b = B / s_y. The residual-branch 1x1 conv (c) picks s_w so that
    m = 1 / K exactly (K <= 127): that is what lets the add run fused inside the conv on the MVM.
"""
import os, pickle, sys, time

import numpy as np

IMAGENETTE = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
              "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888605": 701,
              "n03888257": 701}
PCT = float(os.environ.get("PCT", "99.99"))


def _images(root, split, n, seed):
    from PIL import Image
    rng = np.random.default_rng(seed)
    classes = sorted(os.listdir(os.path.join(root, split)))
    per = -(-n // len(classes))
    files = []
    for c in classes:
        fs = sorted(os.listdir(os.path.join(root, split, c)))
        files += [(os.path.join(root, split, c, f), IMAGENETTE[c]) for f in rng.permutation(fs)[:per]]
    files = [files[i] for i in rng.permutation(len(files))[:n]]
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    xs = []
    for f, _ in files:
        im = Image.open(f).convert("RGB")
        w, h = im.size
        s = 256 / min(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
        w, h = im.size
        l, t = (w - 224) // 2, (h - 224) // 2
        a = np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255.0
        xs.append(((a - mean) / std).transpose(2, 0, 1))
    return np.stack(xs), np.array([lab for _, lab in files])


def prep(root, out, n_eval=500, n_cal=64):
    import torch
    import torch.nn.functional as F
    import torchvision
    net = torchvision.models.resnet50(weights="IMAGENET1K_V1").eval()
    xe, ye = _images(root, "val", n_eval, 0)
    xc, _ = _images(root, "train", n_cal, 1)
    d = {}

    def fold(conv, bn, name):
        g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        d[name + ".w"] = (conv.weight.detach() * g[:, None, None, None]).numpy()
        d[name + ".b"] = (bn.bias.detach() - bn.running_mean * g).numpy()

    fold(net.conv1, net.bn1, "stem")
    for s in range(4):
        for i, blk in enumerate(getattr(net, f"layer{s + 1}")):
            n = f"l{s + 1}_{i}"
            fold(blk.conv1, blk.bn1, n + "a"); fold(blk.conv2, blk.bn2, n + "b"); fold(blk.conv3, blk.bn3, n + "c")
            if blk.downsample is not None:
                fold(blk.downsample[0], blk.downsample[1], n + "d")
    d["fc.w"] = net.fc.weight.detach().numpy()[:, :, None, None]
    d["fc.b"] = net.fc.bias.detach().numpy()

    # activation ranges on the calibration images (hooks on the float model)
    acts, mx = {}, {}
    rs = np.random.default_rng(2)

    def rec(name, v):  # a random sample (the 6 GB host can't hold every activation) + the exact max
        v = v.detach().abs().flatten().numpy()
        mx[name] = max(mx.get(name, 0.0), float(v.max()))
        acts.setdefault(name, []).append(v[rs.integers(0, len(v), min(len(v), 1 << 21))])

    torch.set_grad_enabled(False)
    for j in range(0, len(xc), 16):
        x = torch.from_numpy(xc[j:j + 16])
        rec("input", x)
        y = net.relu(net.bn1(net.conv1(x))); rec("stem", y)
        y = net.maxpool(y)
        for s in range(4):
            for i, blk in enumerate(getattr(net, f"layer{s + 1}")):
                n = f"l{s + 1}_{i}"
                a = blk.relu(blk.bn1(blk.conv1(y))); rec(n + "a", a)
                b = blk.relu(blk.bn2(blk.conv2(a))); rec(n + "b", b)
                c = blk.bn3(blk.conv3(b))
                idn = blk.downsample(y) if blk.downsample is not None else y
                if blk.downsample is not None:
                    rec(n + "d", idn)
                y = blk.relu(c + idn); rec(n + "o", y)
        rec("fc", F.conv2d(y, net.fc.weight[:, :, None, None], net.fc.bias))
    with torch.no_grad():
        logits = np.concatenate([net(torch.from_numpy(xe[j:j + 50])).numpy() for j in range(0, len(xe), 50)])
    for k, v in acts.items():
        v = np.concatenate(v)
        d["act." + k] = np.array([np.percentile(v, p) for p in (99.9, 99.99, 99.999)] + [mx[k]], np.float32)
    top1 = (logits.argmax(1) == ye).mean()
    print(f"torch float32: top-1 {top1 * 100:.1f}% on {len(ye)} images")
    np.savez(out, xe=xe.astype(np.float32), ye=ye, logits=logits, **d)


def _pct(d, k):
    return float(d["act." + k][[99.9, 99.99, 99.999, 100.0].index(PCT)])


def quant(d, model):
    """set every conv of the mtg ResNet-50 from d (prep's npz); -> scales, notes"""
    import nn
    convs = {}
    for b in model.blocks:
        convs.update({l.name: l for l in (b.a, b.b, b.c, b.down) if l is not None})
    convs["stem"], convs["fc"] = model.stem, model.fc
    s = {"input": _pct(d, "input") / 127, "stem": _pct(d, "stem") / 255}
    s["mp"] = s["stem"]
    stages = {}
    for b in model.blocks:
        n = b.a.name[:-1]
        st = n.split("_")[0]
        stages[st] = max(stages.get(st, 0), _pct(d, n + "o") / 255, (_pct(d, n + "d") / 127) if b.down else 0)
    prev = "mp"
    for b in model.blocks:
        n = b.a.name[:-1]
        s[n + "a"], s[n + "b"] = _pct(d, n + "a") / 255, _pct(d, n + "b") / 255
        s[n + "o"] = s[n + "c"] = s[n + "d"] = stages[n.split("_")[0]]
        s[n + "in"] = s[prev]
        prev = n + "o"
    s["fc"] = _pct(d, "fc") / 127
    ks, clipped = [], 0

    def src(name):
        if name == "stem":
            return s["input"]
        if name == "fc":
            return s[prev]
        n, k = name[:-1], name[-1]
        return {"a": s[n + "in"], "d": s[n + "in"], "b": s[n + "a"], "c": s[n + "b"]}[k]

    for name, lay in convs.items():
        W, B = d[name + ".w"].astype(np.float64), d[name + ".b"].astype(np.float64)
        sx, sy = src(name), s[name]
        wmax = np.abs(W).reshape(len(W), -1).max(1) + 1e-12
        if name.endswith("c"):  # fused residual: m = 1/K
            k = np.clip(np.floor(127 * sy / (sx * wmax)), 1, 127)
            ks.append(k)
            sw = sy / (k * sx)
        else:
            sw = wmax / 127
            dead = wmax < 1e-6 * np.median(wmax)  # all-zero channels (BN gamma ~ 0): a typical scale, not ~0
            sw[dead] = np.median(sw)
        q = np.round(W / sw[:, None, None, None])
        clipped += int((np.abs(q) > 127).sum())
        lay.w = np.clip(q, -127, 127).astype(np.int8)
        lay.m = (sw * sx / sy).astype(np.float32)
        lay.b = (B / sy).astype(np.float32)
    k = np.concatenate(ks)
    return s, [f"residual K: min {k.min():.0f} median {np.median(k):.0f}, {int((k == 1).sum())} channels at K=1; "
               f"{clipped} weights clipped"]


def to_int8(x, s_in):
    return np.clip(np.round(x / s_in), -127, 127).astype(np.int8)


def main_quant(prep_path, out):
    from tinygrad import Tensor
    import exec_tg, lower, models, nn
    d = np.load(prep_path)
    model = models.resnet50()
    s, notes = quant(d, model)
    g = nn.trace(model, (3, 224, 224))
    xe, ye, logits = d["xe"], d["ye"], d["logits"]
    img = to_int8(xe, s["input"]).transpose(0, 2, 3, 1).copy()  # NHWC int8
    ir = lower.lower(g, **lower.opts_from_env())
    print("\n".join(notes + ir.notes))
    bs, tr, lw = 25, [], []
    t = time.time()
    for i in range(0, len(img), bs):
        x = img[i:i + bs]
        if os.environ.get("GRAPH", "1") != "0":  # GRAPH=0: the lowered IR only (lowering-option sweeps)
            tr.append(g.run(Tensor(x.transpose(0, 3, 1, 2).copy())).numpy())
        lw.append(exec_tg.run(ir, Tensor(x)).numpy())
        print(f"  {i + len(x)}/{len(img)} ({time.time() - t:.0f} s)", flush=True)
    lw = np.concatenate(lw)
    tr = np.concatenate(tr) if tr else lw
    f = (logits.argmax(1) == ye).mean()
    for k, v in (("torch float32", logits), ("mtg graph (tinygrad)", tr), ("mtg lowered IR (tinygrad)", lw)):
        print(f"{k:28s} top-1 {(v.argmax(1) == ye).mean() * 100:5.1f}%  agrees with float top-1 "
              f"{(v.argmax(1) == logits.argmax(1)).mean() * 100:5.1f}%")
    print(f"float top-1 {f * 100:.1f}%; PCT {PCT}")
    with open(out, "wb") as fh:
        pickle.dump(dict(ir=ir, img=img, ref=lw, ye=ye, logits=logits, graph=tr), fh)
    print("saved", out)


def main_device(path):
    import metis
    from axelera.runtime import Context
    import lower
    dd = pickle.load(open(path, "rb"))
    ir, img, ref, ye, logits = dd["ir"], dd["img"], dd["ref"], dd["ye"], dd["logits"]
    bb, half = int(os.environ.get("BB", "8")), int(os.environ.get("HALF", "4"))
    n = len(img) // bb * bb
    model, _ = metis.build(ir, bb, half, os.environ.get("TAG", "net"))
    ctx = Context()
    run = metis.Runner(ctx, ctx.load_model(str(model)), ir, bb)
    got = run(lower.pack_input(ir, img[:n]))
    print(f"device vs lowered IR on {n} images: bit-exact {np.array_equal(got, ref[:n])} "
          f"(max |diff| {np.abs(got.astype(np.float64) - ref[:n]).max()})")
    for k, v in (("torch float32", logits[:n]), ("mtg graph (tinygrad)", dd["graph"][:n]), ("card", got)):
        print(f"{k:22s} top-1 {(v.argmax(1) == ye[:n]).mean() * 100:5.1f}%  agrees with float top-1 "
              f"{(v.argmax(1) == logits[:n].argmax(1)).mean() * 100:5.1f}%")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3], *[int(a) for a in sys.argv[4:6]])
    elif cmd == "quant":
        main_quant(sys.argv[2], sys.argv[3])
    else:
        main_device(sys.argv[2])
