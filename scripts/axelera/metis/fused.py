#!/usr/bin/env python3
"""Fused IFD -> MatMul -> DPU(scale + cast int8) -> ODR datapath on one Metis core.
REP repeats the datapath on L1-resident data to isolate on-device time.
EPI: cast (int32 -> int8 cast only) | scale (fp18 multiply by a literal, then cast)
Usage: REP=n EPI=scale python fused.py M K N"""
import os, statistics, sys, tempfile, time
from pathlib import Path
M, K, N = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
KB, NB = K // 64, N // 64
REP = int(os.environ.get("REP", "1"))
EPI = os.environ.get("EPI", "scale")
WORK = Path(tempfile.mkdtemp(prefix="fused-", dir=os.path.expanduser("~/layerprof")))
TRACE = WORK / "host_trace.log"
os.environ["AXE_LZ_PERF_LOG_PATH"] = str(TRACE)
os.environ["AXE_PROFILING_CONFIG"] = "HOST_TEMPLATE"
import numpy as np
import axelera.compiler.alto.script as A
from axelera.compiler.alto import axol
from axelera.compiler.alto.compiler.config.config import AltoConfig
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.config import HardwareGeneration
from axelera.runtime import Context

if EPI == "scale":
    dpu = ['                    v = A.var("float18x64")',
           '                    v = A.cast(mvm_stream.pop(), "float18x64")',
           '                    dpu_stream.push(A.cast(v * A.cast(0.000244140625, "float18x64"), "int8x64"))']
elif EPI == "expr":  # EXPR uses X for the int32 accumulator stream value
    dpu = ['                    dpu_stream.push(' + os.environ["EXPR"].replace("X", "mvm_stream.pop()") + ')']
elif EPI == "shift":
    dpu = ['                    dpu_stream.push(A.cast(A.shift_right(mvm_stream.pop(), 12), "int8x64"))']
else:
    dpu = ['                    dpu_stream.push(A.cast(mvm_stream.pop(), "int8x64"))']
RG = int(os.environ.get("RGRID", "1"))  # one datapath sweeps the same L1 rows RG times
dp = [
    (f"        for rg, m, nb in A.grid({RG}, {M}, {NB}):" if RG > 1 else f"        for m, nb in A.grid({M}, {NB}):"),
    "            with A.Datapath(kind=A.DP_MVMEXE):",
    '                ifd_stream = A.decl_stream("int8x64")',
    '                mvm_stream = A.decl_stream("int32x64")',
    '                dpu_stream = A.decl_stream("int8x64")',
    f"                for kb in A.serial({KB}):",
    "                    with A.IFD(num=0):",
    "                        ifd_stream.push(s[m, kb])",
    "                with A.pseudo.MatMul():",
    "                    acc = A.mvm_accumulator()",
    "                    A.reset_accumulator(acc)",
    f"                    for kb in A.serial({KB}):",
    "                        acc += A.mvm_1x1(ifd_stream.pop(), w_imc[kb, nb])",
    "                    mvm_stream.push(acc)",
    "                with A.DPU():",
    *dpu,
    "                with A.ODR():",
    "                    o_l1[m, nb] = dpu_stream.pop()",
]
if os.environ.get("DPROW", "0") == "1":
    dpu_row = [ln[4:] for ln in dpu]  # epilogue body without the extra indent
    dp = [
        f"        for m in A.serial({M}):",
        "            with A.Datapath(kind=A.DP_MVMEXE):",
        '                ifd_stream = A.decl_stream("int8x64")',
        '                mvm_stream = A.decl_stream("int32x64")',
        '                dpu_stream = A.decl_stream("int8x64")',
        f"                for nb in A.serial({NB}):",
        f"                    for kb in A.serial({KB}):",
        "                        with A.IFD(num=0):",
        "                            ifd_stream.push(s[m, kb])",
        f"                for nb in A.serial({NB}):",
        "                    with A.pseudo.MatMul():",
        "                        acc = A.mvm_accumulator()",
        "                        A.reset_accumulator(acc)",
        f"                        for kb in A.serial({KB}):",
        "                            acc += A.mvm_1x1(ifd_stream.pop(), w_imc[kb, nb])",
        "                        mvm_stream.push(acc)",
        "                with A.DPU():",
        f"                    for nb in A.serial({NB}):",
        *["    " + ln for ln in dpu],
        "                with A.ODR():",
        f"                    for nb in A.serial({NB}):",
        "                        o_l1[m, nb] = dpu_stream.pop()",
    ]
NC = int(os.environ.get("NC", "1"))
WCONST = os.environ.get("WCONST", "0") == "1"
import numpy as _np
WVAL = _np.random.default_rng(1).integers(-8, 8, (K, NB, 64), dtype=_np.int8)
LAYERS = int(os.environ.get("LAYERS", "1"))
WVALS = [_np.random.default_rng(10 + l).integers(-8, 8, (K, NB, 64), dtype=_np.int8) for l in range(LAYERS)]
assert M % NC == 0
MC = M // NC
b = [f'        o = A.alloc_buffer(({M}, {NB}), "int8x64", scope=A.DDR)']
if WCONST:
    b += ['        w = A.alloc_constant(WVAL, dtype="int8x64", scope=A.DDR)']
for c in range(NC):
    ind = "            "
    blk = [f'{ind}s = A.alloc_buffer(({MC}, {KB}), "int8x64", scope=A.L1)',
           f"{ind}axol.atomic.copy(x[{c*MC}:{(c+1)*MC}, 0:{KB}], output=s)",
           f'{ind}w_l1 = A.alloc_buffer(({K}, {NB}), "int8x64", scope=A.L1)',
           f"{ind}axol.atomic.copy(w, output=w_l1)",
           f"{ind}w_imc = axol.atomic.load_imc(w_l1)",
           f'{ind}o_l1 = A.alloc_buffer(({MC}, {NB}), "int8x64", scope=A.L1)']
    for _ in range(REP):
        blk += ["    " + l.replace(f"A.grid({M}, {NB})", f"A.grid({MC}, {NB})").replace(f"A.serial({M}):", f"A.serial({MC}):") for l in dp]
    blk += [f"{ind}axol.atomic.copy(o_l1, output=o[{c*MC}:{(c+1)*MC}, 0:{NB}])"]
    if NC > 1 and os.environ.get("BARRIER", "1") == "1":
        blk += [f"{ind}A.barrier(" + ", ".join(str(cc) for cc in range(NC)) + ")"]
    if NC > 1:
        b += [f"        with A.AICore(core={c}):"] + blk
    else:
        b += [l[4:] for l in blk]
INCONST = os.environ.get("INCONST", "0") == "1"
OUTROWS = int(os.environ.get("OUTROWS", str(M)))
XVAL = _np.random.default_rng(0).integers(-8, 8, (M, KB, 64), dtype=_np.int8)
if LAYERS > 1:
    assert NC == 1 and K == N and WCONST
    I = "        "
    b = [f'{I}o = A.alloc_buffer(({OUTROWS}, {NB}), "int8x64", scope=A.DDR)',
         f'{I}s = A.alloc_buffer(({M}, {KB}), "int8x64", scope=A.L1)',
         *([f'{I}xc = A.alloc_constant(XVAL, dtype="int8x64", scope=A.DDR)'] if INCONST else []),
         f"{I}axol.atomic.copy({'xc' if INCONST else 'x'}, output=s)",
         f'{I}o_l1 = A.alloc_buffer(({M}, {NB}), "int8x64", scope=A.L1)']
    PREF = int(os.environ.get("PREFETCH", "0"))  # 1: DDR->L1 one layer ahead; 2: also load_imc one layer ahead
    if PREF:
        def wcopy(l):
            return [f'{I}w{l} = A.alloc_constant(WVALS[{l}], dtype="int8x64", scope=A.DDR)',
                    f'{I}w{l}_l1 = A.alloc_buffer(({K}, {NB}), "int8x64", scope=A.L1)',
                    f"{I}axol.atomic.copy(w{l}, output=w{l}_l1)"]
        b += wcopy(0)
        if PREF == 2:
            b += [f"{I}w0_imc = axol.atomic.load_imc(w0_l1)"]
        for l in range(LAYERS):
            src, dst = ("s", "o_l1") if l % 2 == 0 else ("o_l1", "s")
            if l + 1 < LAYERS:
                b += wcopy(l + 1)
                if PREF == 2:
                    b += [f"{I}w{l+1}_imc = axol.atomic.load_imc(w{l+1}_l1)"]
            if PREF == 1:
                b += [f"{I}w{l}_imc = axol.atomic.load_imc(w{l}_l1)"]
            b += [ln.replace("s[m, kb]", f"{src}[m, kb]").replace("o_l1[m, nb]", f"{dst}[m, nb]").replace("w_imc[", f"w{l}_imc[") for ln in dp]
    for l in (range(0) if PREF else range(LAYERS)):
        src, dst = ("s", "o_l1") if l % 2 == 0 else ("o_l1", "s")
        WSHARE = os.environ.get("WSHARE", "0") == "1"
        if WSHARE and l > 0:
            b += [ln.replace("s[m, kb]", f"{src}[m, kb]").replace("o_l1[m, nb]", f"{dst}[m, nb]").replace("w_imc[", "w0_imc[") for ln in dp]
            continue
        b += [f'{I}w{l} = A.alloc_constant(WVALS[{l}], dtype="int8x64", scope=A.DDR)',
              f'{I}w{l}_l1 = A.alloc_buffer(({K}, {NB}), "int8x64", scope=A.L1)',
              f"{I}axol.atomic.copy(w{l}, output=w{l}_l1)",
              f"{I}w{l}_imc = axol.atomic.load_imc(w{l}_l1)"]
        b += [ln.replace("s[m, kb]", f"{src}[m, kb]").replace("o_l1[m, nb]", f"{dst}[m, nb]").replace("w_imc[", f"w{l}_imc[") for ln in dp]
    last = "o_l1" if LAYERS % 2 == 1 else "s"
    b += [f"{I}axol.atomic.copy({last}" + (f"[0:{OUTROWS}, 0:{NB}]" if OUTROWS != M else "") + ", output=o)"]
b += ["        A.output(o)"]
SRC = ("@A.ir_module\nclass Fused:\n    @A.prim_func\n"
       f"    def main(x: A.Buffer(({1 if INCONST and LAYERS > 1 else M}, {KB}), \"int8x64\", scope=A.DDR)" + ("" if WCONST else f", w: A.Buffer(({K}, {NB}), \"int8x64\", scope=A.DDR)") + "):\n"
       + "\n".join(b) + "\n")
(WORK / "module_src.py").write_text(SRC)
ns = {"A": A, "axol": axol, "WVAL": WVAL, "WVALS": WVALS, "XVAL": XVAL}
exec(compile(SRC, str(WORK / "module_src.py"), "exec"), ns)
axm = alto_compile(ns["Fused"], AltoConfig(output_dir=WORK / "build", clean_output_dir=True,
                                         generation=HardwareGeneration.OMEGA, num_cores=NC,
                                         **__import__("json").loads(os.environ.get("CFG", "{}"))))
ctx = Context()
m = ctx.load_model(str(axm))
NSUB = int(os.environ.get("NSUB", str(NC)))
conn = ctx.device_connect(None, num_sub_devices=NSUB)
DB = int(os.environ.get("DB", "0"))
inst = conn.load_model_instance(m, num_sub_devices=NSUB, aipu_cores=int(os.environ.get("AIPU", str(NC))), host_profiling=True, double_buffer=DB)
rng = np.random.default_rng(0)
x = rng.integers(-8, 8, (M, KB, 64), dtype=np.int8)
assert np.array_equal(x, XVAL)
x_feed = x[:1].copy() if INCONST and LAYERS > 1 else x
w = WVAL if WCONST else rng.integers(-8, 8, (K, NB, 64), dtype=np.int8)
outs = [np.zeros((OUTROWS if LAYERS > 1 else M, NB, 64), dtype=np.int8)]
for _ in range(5):
    inst.run([x_feed] if WCONST else [x_feed, w], outs)
off = TRACE.stat().st_size if TRACE.exists() else 0
DEVLOG = os.environ.get("DEVLOG", "0") == "1"
if DEVLOG:
    _dev = ctx.list_devices()[0]
    ctx.device_set_log_level(_dev, "aicore0", "wrn")
    ctx.device_clear_log(_dev, "aicore0")
walls = []
for _ in range(30):
    t0 = time.perf_counter(); inst.run([x_feed] if WCONST else [x_feed, w], outs); walls.append((time.perf_counter() - t0) * 1e6)
if DEVLOG:
    import re as _re
    _txt = ctx.device_peek_log(_dev, "aicore0")
    _cyc = sorted(int(v) for v in _re.findall(r"ai_core_kernel_0 (\d+) cycles", _txt))
    print(f"device cycles core0: n={len(_cyc)} median={_cyc[len(_cyc)//2] if _cyc else None} min={_cyc[0] if _cyc else None}", flush=True)
krn = []
for raw in TRACE.read_bytes()[off:].splitlines():
    f = dict(p.split(":", 1) for p in raw.decode().split()[1:] if ":" in p)
    if "krn" in f:
        krn.append(int(f["krn"], 16) / 1000)
# correctness: int32 matmul, then epilogue on host
ref = (x.reshape(M, K).astype(np.int64) @ w.reshape(K, N).astype(np.int64))
if EPI == "scale":
    ref = ref * 0.000244140625
if LAYERS > 1:
    a = x.reshape(M, K).astype(np.int64)
    for l in range(LAYERS):
        r = a @ WVALS[0 if os.environ.get("WSHARE", "0") == "1" else l].reshape(K, N).astype(np.int64)
        r = r * 0.000244140625 if EPI == "scale" else r
        r = _np.floor(r / 4096) if EPI == "shift" else r
        a = np.clip(np.round(r), -128, 127).astype(np.int64)
    ref = a.astype(np.float64)
got = outs[0].reshape(-1, N).astype(np.float64)
ref = ref[: got.shape[0]]
refc = np.clip(np.round(ref), -128, 127)
agree = float(np.mean(np.abs(got - refc) <= 1))
print(f"fused LAYERS={LAYERS} WCONST={int(WCONST)} NC={NC} EPI={EPI} REP={REP} M={M} K={K} N={N} RGRID={RG}: kernel {statistics.median(krn):.1f} us, "
      f"wall {statistics.median(walls):.1f} us, within-1 agreement {agree:.4f}", flush=True)

THREADS = int(os.environ.get("THREADS", "0"))
if THREADS:
    import threading
    conns = [conn] + [ctx.device_connect(None, num_sub_devices=NSUB) for _ in range(THREADS - 1)]
    insts = [inst] + [c.load_model_instance(m, num_sub_devices=NSUB, aipu_cores=NC, double_buffer=DB) for c in conns[1:]]
    ins_ = [x_feed] if WCONST else [x_feed, w]
    slots = [[np.zeros_like(outs[0])] for _ in range(THREADS)]
    R = int(os.environ.get("R", "100"))
    def worker(it, oo):
        for _ in range(R):
            it.run(ins_, oo)
    for it, oo in zip(insts, slots):
        it.run(ins_, oo)
    t0 = time.perf_counter()
    th = [threading.Thread(target=worker, args=(it, oo)) for it, oo in zip(insts, slots)]
    [t.start() for t in th]; [t.join() for t in th]
    dt = (time.perf_counter() - t0) / (R * THREADS)
    ok = all(np.array_equal(sl[0], outs[0]) for sl in slots)
    print(f"threads={THREADS} NC={NC} DB={DB}: {dt*1e6:.1f} us/call aggregate, {2*M*K*N*LAYERS*RG/dt/1e12:.3f} TOPS, outputs_match={ok}", flush=True)

DEPTH = int(os.environ.get("DEPTH", "0"))
if DEPTH:
    import threading
    N_ASYNC = 200
    sem = threading.Semaphore(DEPTH)
    done = threading.Event()
    lock = threading.Lock()
    cnt = [0]
    errs = []
    slots = [[np.zeros_like(outs[0])] for _ in range(DEPTH)]
    ins_ = [x_feed] if WCONST else [x_feed, w]
    def cb(res, _slot=None):
        if int(getattr(res, "value", res)) != 0:
            errs.append(res)
        sem.release()
        with lock:
            cnt[0] += 1
            if cnt[0] == N_ASYNC:
                done.set()
    t0 = time.perf_counter()
    for i in range(N_ASYNC):
        sem.acquire()
        inst.run_async(ins_, slots[i % DEPTH], cb)
    done.wait(120)
    dt = (time.perf_counter() - t0) / N_ASYNC
    ok = all(np.array_equal(sl[0], outs[0]) for sl in slots)
    print(f"async DEPTH={DEPTH} DB={DB} NC={NC}: {dt*1e6:.1f} us/call, {2*M*K*N*LAYERS*RG/dt/1e12:.3f} TOPS, "
          f"errors={len(errs)}, outputs_match_sync={ok}", flush=True)
