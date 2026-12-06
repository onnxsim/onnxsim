# Axelera Metis 113m: hand-written int8 GEMM / CNN programs

Experiments on a real Axelera Embedded 113m card (Metis AIPU, 4 cores, Voyager SDK 1.9.0), written
directly in AxScript (`axelera.compiler.alto.script`) instead of going through `deploy.py`.
`NOTES-metis-gemm.md` is the full lab notebook (cost model, SDK limits, every measurement).

Headline results (device output bit-exact vs the host reference in every row):

| what | result |
|---|---|
| chained int8 GEMM (128 x 512x512 layers, M=2048, 4 cores) | 35.9 TOPS at the 8.5 W power limit; 204 TOPS GEMM with it off |
| hand-written ResNet-50 (`r50_metis.py`) | 1810 images/s (4 cores) vs 1245 for the SDK-compiled model |
| `mtg/`: any int8 CNN written in tinygrad -> one Metis program | ResNet-18 3970, ResNet-50 1818, MobileNetV2 1659, YOLOv8-like 1502, UNet 4539 images/s |

## Files

| file | what |
|---|---|
| `fused_conv.py` | device ops used by everything else: `SlotConvDPUChain` (MVM conv + DPU chain, fused residual, MVM bias row, depthwise, strided outputs), broadcast binary ops, tiled bilinear resize |
| `r50_metis.py`, `r50q.py`, `r50_tg.py`, `r50b.py` | hand-written batched ResNet-50: quantized reference, tinygrad port, AxScript program |
| `fused.py`, `micro.py`, `ddr.py`, `io_bench.py`, `wload_bench.py`, `conv_batch.py`, `dpu_ilp.py`, ... | microbenchmarks behind the cost model in the notes |
| `axm_pool.py` | patches the `.axm` constant pool (used by `mtg/metis.py`) |
| `mtg/` | the generalized tinygrad frontend + compiler + overlap simulator; see `mtg/README.md` |

The top-level experiment scripts write their work directories under `~/layerprof` (where they were
run); `mtg/` finds its siblings relative to its own location and runs from any checkout.

Requirements: the card, Voyager SDK 1.9.0 venv (`axelera.compiler`, `axelera.runtime`), tinygrad 0.14.
The CPU side of `mtg/` (`check_cpu.py`) needs only tinygrad.
