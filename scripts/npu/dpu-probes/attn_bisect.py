"""Bisect attn_layer_verify.program on the device: the program cut after step UPTO (1 qkv, 2 q/k norm and RoPE, 3 v^T,
4 q x k^T (and the mask), 5 Softmax, 6 p x v, 7 o's input, 8 o; 9 the whole), writing out the buffer that step wrote,
against numpy. One run a process: a launch that fails says which step broke it.

Usage: NPU_COMPILER_SRC=... python attn_bisect.py S UPTO   (the NPU driver only; ../zenpu.py)
"""
import os
import sys

import attn_layer_verify as A
import numpy as np

H, NH, NKV, G, HD, L = A.H, A.NH, A.NKV, A.G, A.HD, A.L


def references(w, x, cos, sin, kc, vc, mask):
    """What each step writes, in numpy."""
    S = x.shape[0]
    R = G * S
    qkv = A.rms(x, w["g_pre"]) @ (w["Wqkv"].astype(np.float32) * w["sqkv"].astype(np.float32))
    q = qkv[:, :NH * HD].reshape(S, NH, HD).transpose(1, 0, 2)
    k = qkv[:, NH * HD:(NH + NKV) * HD].reshape(S, NKV, HD).transpose(1, 0, 2)
    v = qkv[:, (NH + NKV) * HD:].reshape(S, NKV, HD).transpose(1, 0, 2)
    q2, k2 = A.rope(A.rms(q, w["g_q"]), cos, sin), A.rope(A.rms(k, w["g_k"]), cos, sin)
    kall = np.concatenate([k2, kc.astype(np.float32)], 1)
    vall = np.concatenate([v, vc.astype(np.float32)], 1)
    s = q2.reshape(NKV, R, HD) @ kall.transpose(0, 2, 1) / np.sqrt(HD) + np.tile(mask, (G, 1))
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = p @ vall
    oc = o.reshape(NH, S, HD).transpose(1, 0, 2).reshape(S, NH * HD)
    op = oc @ (w["Wo"].astype(np.float32) * w["so"].astype(np.float32))
    return {1: q, 2: q2, 3: vall.transpose(0, 2, 1), 4: np.maximum(s, -65504), 5: p, 6: o, 7: oc, 8: op}


def main():
    S, upto = (int(a) for a in sys.argv[1:3])
    work = os.path.join(os.environ.get("TMPDIR", "/tmp"), "attn_bisect")
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(11)
    skeleton, w, kern = A.setup(work, rng)
    A.shaped(work, kern, S)
    blob, tk_table, end = A.program(skeleton, S, L - S, w, kern, None if upto >= 9 else upto)
    args, xin = A.inputs(rng, S, tk_table)
    try:
        y = A.MLP.zenpu.infer_tool(blob, xin, timeout=20)[0].astype(np.float32)
    except A.MLP.zenpu.ZeError as err:
        sys.exit("S %d upto %d (on chip to 0x%x): DEVICE ERROR %s" % (S, upto, end, err))
    if upto >= 9:
        print("S %d whole: launch ok" % S)
        return
    r = references(w, *args)[upto].reshape(-1)
    fin = np.isfinite(r)
    print("S %d upto %d (on chip to 0x%x): launch ok, max error %.4f (largest value %.3f)" % (
        S, upto, end, np.abs(y[fin] - r[fin]).max(), np.abs(r[fin]).max()))


if __name__ == "__main__":
    main()
