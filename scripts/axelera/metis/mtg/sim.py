#!/usr/bin/env python3
"""Transfer / compute overlap simulator for the programs metis.py emits.

It parses the generated AxScript source (the exact op list the card runs) plus the constant arrays, turns every op
into busy time on five resources, and schedules them three ways:

  serial    every op: setup + its transfers (IMC weight load, DMA copies) + its compute, one after another; this is
            what the current programs do (validated against the measured device time)
  overlap   transfers of op i+1 hidden behind the compute of op i (double-buffered IMC / DMA); compute stays serial
  bound     perfect overlap of everything: the busiest resource (MVM, IFD, DPU, DMA, IMC load)

plus the MVM peak for the model's useful MACs (real channels, no padding). Achievement = ideal / measured.

Compute inside one datapath op is pipelined (IFD -> MVM -> DPU -> ODR), so an op computes for
max(MVM, IFD, DPU) cycles. Rates (cycles at 800 MHz, one AI core), all measured on this card earlier:
  MVM   8 tile-ops (64-in x 64-out PWORD products) per cycle   GEMM: 8.24 cycles per 512 x 512 row, 204 TOPS chained
  IFD   2.4 cycles per input PWORD pushed                       dw_test.py: 3x3 depthwise 22 cycles / 9 pushes
        (the pushes of one pixel are shared by all output blocks of the op: the "repeat" of lower_virtual_imc)
  DPU   per output PWORD: 2.34 + 1.04 per chain op (constants DPU-resident), 2.34 / 4.35 / 8.35 /
        +4 per further op when streamed through IFD1                       bias_test2.py
  IMC   19 bytes per cycle weight load, from L1, L2 or DDR alike           wload_bench.py
  DMA   30 bytes per cycle to/from card DDR (24 GB/s), 64 B/cycle L1 <-> L2
  setup SETUP cycles per op (fitted; see --fit)

    python sim.py MODEL.pkl [measured_us_per_image]      (BB, HALF, MAXB as for metis.py; builds no program)
"""
import ast, os, sys
from collections import defaultdict

import numpy as np

# IFD, the DPU scale and setup are fitted (sim.py --fit, 10 models, rms error 9%); the rest are microbenchmarks
R = dict(mvm_tiles=8.0, ifd=float(os.environ.get("SIM_IFD", "1.0")), dpu0=2.34, dpu_res=1.04, imc=19.0, ddr=30.0,
         l2=64.0, setup=float(os.environ.get("SIM_SETUP", "4750")), resize=860.0, pool_push=1.0, dwpu=1.0,
         dpu_scale=float(os.environ.get("SIM_DPU", "1.2")))
DPU_STREAMED = {0: 2.34, 1: 4.35, 2: 8.35}
RES_MAX = 600 * 1024


def dpu_cycles(n_ops, resident):
    if resident:
        return (R["dpu0"] + R["dpu_res"] * n_ops) * R["dpu_scale"]
    return DPU_STREAMED.get(n_ops, 8.35 + 4 * (n_ops - 2)) * R["dpu_scale"]


class Op:
    def __init__(self, kind, name, mvm=0.0, ifd=0.0, dpu=0.0, dma=0.0, imc=0.0, other=0.0, macs=0.0):
        self.kind, self.name = kind, name
        self.mvm, self.ifd, self.dpu, self.dma, self.imc, self.other = mvm, ifd, dpu, dma, imc, other

    @property
    def compute(self):
        return max(self.mvm, self.ifd, self.dpu) + self.other

    @property
    def transfer(self):
        return self.dma + self.imc


def _val(node, ns):
    """literal / constant-dict lookup / slice of a constant array"""
    try:
        return ast.literal_eval(node)
    except Exception:
        pass
    if isinstance(node, ast.Name):
        return ns.get(node.id, node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ns:
        return eval(compile(ast.Expression(node), "<sim>", "eval"), {}, ns)  # e.g. M[0:64]
    return None


def _call_name(c):
    f = c.func
    parts = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    return ".".join(reversed(parts))


ELEM = {"int8x64": 64, "float16x64": 128, "float32x64": 256, "float32x16": 64}


def simulate(src, ns):
    """-> list of Op for one program call"""
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    bufs = {}  # name -> (shape, dtype, scope)
    arg = fn.args.args[0]
    sh = ast.literal_eval(arg.annotation.args[0])
    bufs[arg.arg] = (tuple(sh), "int8x64", "DDR")
    ops = []

    def shape(node):
        if isinstance(node, ast.Name):
            return bufs[node.id]
        if isinstance(node, ast.Call) and _call_name(node) == "axol.atomic.slice":  # an inline slice
            return sliced(node)
        if isinstance(node, ast.Subscript):  # x[a:b, 0:H, ...]
            base = bufs[node.value.id]
            dims = [d.upper.value - d.lower.value for d in node.slice.elts]
            return tuple(dims), base[1], base[2]
        raise ValueError(ast.dump(node))

    def sliced(c):
        base = shape(c.args[0])
        kw = {k.arg: ast.literal_eval(k.value) for k in c.keywords}
        dims = list(base[0])
        dims[kw["dim"]] = kw["end"] - kw["start"]
        return tuple(dims), base[1], base[2]

    def nbytes(s):
        return int(np.prod(s[0])) * ELEM.get(s[1], 64)

    def pwords(s):
        return int(np.prod(s[0]))

    def bw(a, b):
        return R["ddr"] if "DDR" in (a, b) else R["l2"]

    def chain_len(node):
        return len(node.elts) if isinstance(node, ast.List) else 1

    def conv_op(kind, name, data, w, kernel, stride, pad, n_chain, icr=1, out_hw=None, rows_override=None,
                res_rows=None):
        (b, h, wd, cb), _, _ = data
        kh, kw = kernel
        if out_hw is None:
            oh, ow = (h + 2 * pad[0] - kh) // stride[0] + 1, (wd + 2 * pad[1] - kw) // stride[1] + 1
        else:
            oh, ow = out_hw
        pix = b * oh * ow
        ob = w.shape[0] // icr
        rows = rows_override if rows_override is not None else int(np.prod(w.shape[1:-1])) // 64
        resident = w.nbytes <= RES_MAX
        o = Op(kind, name,
               mvm=pix * ob * rows / R["mvm_tiles"] / icr if icr > 1 else pix * ob * rows / R["mvm_tiles"],
               ifd=pix / icr * rows * R["ifd"],
               dpu=pix * ob * dpu_cycles(n_chain, resident),
               imc=w.nbytes / R["imc"], dma=w.nbytes / R["ddr"] * 0)  # weights stream into the IMC load
        ops.append(o)

    for st in fn.body:
        tgt = None
        if isinstance(st, ast.Assign):
            tgt, c = st.targets[0].id, st.value
        elif isinstance(st, ast.Expr):
            c = st.value
        else:
            continue
        if not isinstance(c, ast.Call):
            continue
        nm = _call_name(c)
        a = c.args
        kw = {k.arg: k.value for k in c.keywords}
        if nm == "A.alloc_buffer":
            bufs[tgt] = (tuple(ast.literal_eval(a[0])), ast.literal_eval(a[1]), kw["scope"].attr)
        elif nm == "axol.atomic.copy":
            s, d = shape(a[0]), bufs[kw["output"].id]
            ops.append(Op("copy", tgt or kw["output"].id, dma=nbytes(s) / bw(s[2], d[2])))
        elif nm == "axol.atomic.strided_write":
            d, s = bufs[a[0].id], shape(a[1])
            ops.append(Op("strided_write", a[0].id, dma=nbytes(s) / bw(s[2], d[2])))
        elif nm == "fused_conv.slot_conv":
            data, w = shape(a[0]), _val(a[1], ns)
            kernel, stride, pad = (ast.literal_eval(a[i]) for i in (2, 3, 4))
            icr = ast.literal_eval(a[6])
            kwv = {k: ast.literal_eval(v) for k, v in kw.items()}
            nib = kwv.get("in_blocks", 0)
            conv_op("dw" if kwv.get("dw") else "slot_conv", a[7].id, data, w, kernel, stride, pad, chain_len(a[5]), icr)
        elif nm == "fused_conv.conv1x1_bias":
            data, w = shape(a[0]), _val(a[1], ns)
            conv_op("conv1x1_bias", a[3].id, data, w, (1, 1), (1, 1), (0, 0), chain_len(a[2]),
                    rows_override=w.shape[1] // 64)
        elif nm == "fused_conv.res_conv":
            data, w = shape(a[0]), _val(a[1], ns)
            conv_op("res_conv", a[5].id, data, w, (1, 1), (1, 1), (0, 0), chain_len(a[2]),
                    rows_override=w.shape[1] // 64)
        elif nm == "cdc.convolution_dpu_chain":  # swICR stem: 8 outputs per datapath, kh * 2 packed rows
            data, w = shape(a[0]), _val(a[1], ns)
            info = kw["output"]
            oshape = ast.literal_eval(next(k.value for k in info.keywords if k.arg == "shape"))
            pix = int(np.prod(oshape[:3]))
            rows = w.shape[1] * w.shape[2]
            ops.append(Op("stem", tgt, mvm=pix * rows / R["mvm_tiles"], ifd=pix / 8 * rows * R["ifd"],
                          dpu=pix * dpu_cycles(chain_len(kw["chain"]), True), imc=w.nbytes / R["imc"]))
            bufs[tgt] = (tuple(oshape), "int8x64", "L1")
        elif nm == "axol.atomic.pool":
            s = shape(a[0])
            k = ast.literal_eval(kw["kernel"])
            st_ = ast.literal_eval(kw["stride"])
            p = ast.literal_eval(kw["padding"])
            b, h, w_, cb = s[0]
            oh, ow = (h + 2 * p[0] - k[0]) // st_[0] + 1, (w_ + 2 * p[1] - k[1]) // st_[1] + 1
            o = (b, oh, ow, cb)
            ops.append(Op("maxpool", tgt, ifd=int(np.prod(o)) * k[0] * k[1] * R["pool_push"],
                          dpu=int(np.prod(o)) * R["dpu0"]))
            bufs[tgt] = (o, "int8x64", s[2])
        elif nm in ("add_op", "fused_conv.binary_chain"):
            s = shape(a[0])
            n = 1 + (chain_len(a[3]) if nm != "add_op" else 0)
            ops.append(Op("binary", nm, ifd=pwords(s) * R["ifd"] / 2, dpu=pwords(s) * dpu_cycles(n, True)))
        elif nm == "axol.atomic.dpu_cast":
            s = shape(a[0])
            ops.append(Op("cast", kw["output"].id, dpu=pwords(s) * R["dpu0"]))
        elif nm == "axol.core.dwpu_pool":
            s = shape(a[0])
            ops.append(Op("dwpu_pool", tgt, other=pwords(s) / R["dwpu"]))
            bufs[tgt] = ((s[0][0], 1, 1, s[0][3]), "float32x64", s[2])
        elif nm == "axol.atomic.full":
            size = ast.literal_eval(kw["size"])
            ops.append(Op("full", tgt, dma=int(np.prod(size)) * 64 / R["l2"]))
            bufs[tgt] = (tuple(size), "int8x64", "L1")
        elif nm == "axol.atomic.upsample_nearest2d":
            s = shape(a[0])
            f = ast.literal_eval(kw["scale_factor"])
            o = (s[0][0], s[0][1] * f[0], s[0][2] * f[1], s[0][3])
            ops.append(Op("upsample", tgt, dma=int(np.prod(o)) * 64 / R["l2"]))
            bufs[tgt] = (o, "int8x64", s[2])
        elif nm == "fused_conv.bilinear_resize_tiled":  # calibrated: SegNet 64x64x64 -> 100x100 ~ 10 ms
            s = shape(a[0])
            oh, ow = ast.literal_eval(a[2])
            o = (s[0][0], oh, ow, s[0][3])
            ops.append(Op("resize", tgt, other=int(np.prod(o)) * R["resize"]))
            bufs[tgt] = (o, "int8x64", s[2])
        elif nm == "axol.atomic.slice":
            s = sliced(c)
            ops.append(Op("slice", tgt, dma=nbytes(s) / bw(s[2], s[2])))
            bufs[tgt] = s
        elif nm == "axol.atomic.reshape":  # a copy into the new shape
            s = shape(a[0])
            ops.append(Op("reshape", tgt, dma=nbytes(s) / bw(s[2], s[2])))
            bufs[tgt] = (tuple(ast.literal_eval(kw["shape"])), s[1], s[2])
        elif nm == "axol.aten.constant_pad_nd":  # pads the sequence axis (dim 2) of a (B, 1, N, D) view
            s = shape(a[0])
            p_ = ast.literal_eval(a[1])
            o = (s[0][0], s[0][1], s[0][2] + p_[2] + p_[3], s[0][3])
            ops.append(Op("pad", tgt, dma=int(np.prod(o)) * 64 / bw(s[2], s[2])))
            bufs[tgt] = (o, s[1], s[2])
        elif nm == "axol.core.scaled_dot_product_attention":
            (b, _, nq, qb), _, _ = shape(a[0])
            ctx_b = shape(a[1])[0][2] // 64
            vb = shape(a[2])[0][3]
            qk, pv = b * nq * ctx_b * qb, b * nq * ctx_b * vb  # IFD pushes (= MVM 1x1 tile ops) of the 2 matmuls
            ops.append(Op("sdpa", tgt, mvm=(qk + pv) / R["mvm_tiles"], ifd=(qk + pv) * R["ifd"],
                          dpu=b * nq * (ctx_b * (dpu_cycles(9, True) + R["dpu0"]) + vb * dpu_cycles(5, True)),
                          imc=b * ctx_b * 64 * (qb + vb) * 64 / R["imc"]))
            bufs[tgt] = ((b, 1, nq, vb), "int8x64", "L1")
        elif nm in ("A.output", "A.evaluate"):
            pass
        else:
            raise NotImplementedError(f"sim: no model for {nm}")
    return ops


def useful_macs(ir):
    """MACs per image the model needs: output pixels x nonzero weights (channel padding, group sparsity and the
    zeros of a zero-inserted transposed conv excluded; pooling-as-conv included)"""
    macs = 0.0
    for op in ir.ops:
        if op.kind not in ("conv", "convres", "convT"):
            continue
        t = ir.t[op.name]
        nnz = np.count_nonzero(op.a["w"])
        pix = t.h * t.w
        if op.kind == "convT":  # every output pixel sees 1 / k^2 of the taps
            pix /= op.a["stride"] ** 2
        elif ir.producer(op.srcs[0]).kind == "dilate":  # only 1 / s^2 of the inputs are real
            pix /= ir.producer(op.srcs[0]).a["s"] ** 2
        macs += pix * nnz
    return macs


def report(ops, bb, ir=None, measured_us=None, cores=4, host_bytes=None):
    us = 1 / 800.0 / bb  # cycles per program -> us per image
    tot = defaultdict(float)
    for o in ops:
        for r in ("mvm", "ifd", "dpu", "dma", "imc", "other"):
            tot[r] += getattr(o, r)
    serial = sum(o.compute + o.transfer + R["setup"] for o in ops)
    overlap = 0.0
    for i, o in enumerate(ops):  # transfers of op i+1 run under the compute of op i
        nxt = ops[i + 1].transfer if i + 1 < len(ops) else 0.0
        overlap += max(o.compute + R["setup"], nxt) if i else o.transfer + max(o.compute + R["setup"], nxt)
    bound = max(tot["mvm"], tot["ifd"], tot["dpu"] + tot["other"], tot["dma"], tot["imc"])
    print(f"  {len(ops)} device ops per call ({bb} images); busy us/image:  " +
          "  ".join(f"{r} {tot[r] * us:.0f}" for r in ("mvm", "ifd", "dpu", "dma", "imc", "other")) +
          f"  setup {len(ops) * R['setup'] * us:.0f}")
    rows = [("serial (current schedule)", serial * us), ("overlap (transfers hidden)", overlap * us),
            ("bound (perfect overlap)", bound * us)]
    if ir is not None:
        macs = useful_macs(ir)
        rows.append((f"MVM peak, useful MACs ({macs / 1e9:.2f} G)", macs / 32768 / 800))
    for name, t in rows:
        line = f"  {name:44s} {t:8.0f} us/image  {1e6 / t * cores:8.0f} img/s ({cores} cores)"
        if measured_us:
            line += f"   measured/this {measured_us / t:5.2f}x" if "serial" in name else f"   achievement {t / measured_us * 100:5.1f}%"
        print(line)
    if host_bytes:
        print(f"  host link (PCIe Gen3 x2 ~1.6 GB/s, all cores): {host_bytes / 1.6e3:.0f} us/image of transfer -> "
              f"{1.6e9 / host_bytes:.0f} img/s ceiling")
    import re
    per = defaultdict(float)
    for o in ops:  # per layer: strip the per-group suffix (_s<seg>_<base>) and chunk / block tags
        per[re.sub(r"(_s\d+_\d+)$", "", str(o.name))] += o.compute + o.transfer + R["setup"]
    top = sorted(per.items(), key=lambda kv: -kv[1])[:6]
    print("  heaviest layers (serial us/image): " + ", ".join(f"{k} {v * us:.0f}" for k, v in top))
    return dict(serial=serial * us, overlap=overlap * us, bound=bound * us)


def load(path, maxb=None):
    """-> (ops, ir, emitter) for a pickled IR (metis.Emitter generates the source; nothing is compiled)"""
    import pickle
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import metis
    ir = pickle.load(open(path, "rb"))["ir"]
    if "outputs" not in ir.__dict__:  # pickles from before multi-output IRs
        ir.outputs = [ir.__dict__.pop("output")]
    bb, half = int(os.environ.get("BB", "8")), int(os.environ.get("HALF", "4"))
    ns = dict()
    em = metis.Emitter(ir, ns, maxb or bb)
    ops = simulate(em.source(bb, half), ns)
    return ops, ir, em


def fit(specs):
    """grid search IFD cycles/push and per-op setup so that the serial schedule matches the measured device times:
    specs 'model.pkl:us[:maxb]' ..."""
    data = []
    for sp in specs:
        p = sp.split(":")
        ops, ir, em = load(p[0], int(p[2]) if len(p) > 2 else None)
        data.append((p[0], ops, float(p[1])))
    best = None
    arrs = [(np.array([[o.mvm, o.ifd, o.dpu, o.other + o.transfer] for o in ops]), meas) for _, ops, meas in data]
    for ifd in np.arange(0.8, 2.61, 0.1):
        for dsc in np.arange(0.6, 1.41, 0.05):
            for setup in range(0, 12001, 250):
                err = []
                for a, meas in arrs:
                    c = np.maximum(np.maximum(a[:, 0], a[:, 1] * ifd / R["ifd"]), a[:, 2] * dsc / R["dpu_scale"])
                    tot = (c + a[:, 3] + setup).sum() / 800 / 8
                    err.append(np.log(tot / meas))
                e = float(np.sqrt(np.mean(np.square(err))))
                if best is None or e < best[0]:
                    best = (e, ifd, setup, dsc, err)
    e, ifd, setup, dsc, err = best
    print(f"fit: IFD {ifd:.1f} cycles/push, DPU x{dsc:.2f}, setup {setup} cycles/op -> rms log error {e:.3f}")
    for (name, _, meas), le in zip(data, err):
        print(f"  {name:20s} measured {meas:6.0f} us, model {meas * np.exp(le):6.0f} us ({np.exp(le):.2f}x)")
    return ifd, setup, dsc


def table(specs):
    """'model.pkl:device_us:measured_img_s[:maxb]' ... -> one line per model"""
    print(f"{'model':14s} {'measured':>9s} {'serial':>7s} {'overlap':>8s} {'bound':>7s} {'MVMpeak':>8s}   "
          f"{'ach.ovl':>7s} {'ach.bnd':>7s} {'ach.MVM':>7s}  bound-by  {'4c meas':>8s} {'4c ideal':>8s} {'host cap':>8s}")
    for sp in specs:
        p = sp.split(":")
        ops, ir, em = load(p[0], int(p[3]) if len(p) > 3 else None)
        meas, ips = float(p[1]), float(p[2])
        bb = int(os.environ.get("BB", "8"))
        us = 1 / 800.0 / bb
        tot = defaultdict(float)
        for o in ops:
            for r in ("mvm", "ifd", "dpu", "dma", "imc", "other"):
                tot[r] += getattr(o, r)
        tot["dpu"] += tot.pop("other")
        serial = sum(o.compute + o.transfer + R["setup"] for o in ops) * us
        overlap = (ops[0].transfer + sum(max(o.compute + R["setup"], ops[i + 1].transfer if i + 1 < len(ops) else 0)
                                         for i, o in enumerate(ops))) * us
        res, bound = max(tot.items(), key=lambda kv: kv[1])
        bound *= us
        mvm = useful_macs(ir) / 32768 / 800
        xs = em.xs
        host = int(np.prod(xs)) * 64 + sum(ir.t[n].h * ir.t[n].w * ir.t[n].c * (4 if ir.t[n].dtype == "float32" else 1)
                                          for n in ir.outputs)
        print(f"{p[0][:-4]:14s} {meas:7.0f}us {serial:6.0f}  {overlap:7.0f} {bound:7.0f} {mvm:8.1f}   "
              f"{overlap / meas * 100:6.1f}% {bound / meas * 100:6.1f}% {mvm / meas * 100:6.2f}%  {res:8s}  "
              f"{ips:8.0f} {4e6 / bound:8.0f} {1.6e9 / host:8.0f}")


def main():
    if sys.argv[1] == "--fit":
        fit(sys.argv[2:])
        return
    if sys.argv[1] == "--table":
        table(sys.argv[2:])
        return
    import pickle
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import metis
    d = pickle.load(open(sys.argv[1], "rb"))
    ir = d["ir"]
    if "outputs" not in ir.__dict__:  # pickles from before multi-output IRs
        ir.outputs = [ir.__dict__.pop("output")]
    measured = float(sys.argv[2]) if len(sys.argv) > 2 else None
    bb, half = int(os.environ.get("BB", "8")), int(os.environ.get("HALF", "4"))
    ns = dict()
    em = metis.Emitter(ir, ns, int(os.environ.get("MAXB", bb)))
    src = em.source(bb, half)
    ops = simulate(src, ns)
    xs = em.xs
    host = int(np.prod(xs)) * 64 + sum(ir.t[n].h * ir.t[n].w * ir.t[n].c * (4 if ir.t[n].dtype == "float32" else 1)
                                      for n in ir.outputs)
    print(f"{sys.argv[1]}: segments {[(s[0][0].name, s[1]) for s in em.segs]}")
    report(ops, bb, ir, measured, host_bytes=host)


if __name__ == "__main__":
    main()
