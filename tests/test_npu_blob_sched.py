"""scripts/npu/dpu-probes/blob_sched.py past 32 tasks, without a device: the descriptor ring slots (checked against the
addresses in the driver compiler's blobs of 64 and 129 tasks), unchanged slots up to 32 tasks, and check_pushes()."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "npu", "dpu-probes"))
import blob_sched as S  # noqa: E402


def test_up_to_32_tasks_the_slots_are_unchanged():
    for n in (1, 7, 32):
        assert S.descriptor_slots(n) == [
            (S.INV_END - S.INV_BYTES * (n - t), S.VAR_END - S.VAR_BYTES * (n - t))
            for t in range(n)
        ]


def test_ring_matches_the_compiler():
    # (task, invariant, variant) read from the compiler's 2560 -> 20480 blob of 129 tasks
    seen = {
        0: (0x3C00, 0xB000),
        31: (0x66A0, 0xCB20),
        32: (0x6800, 0xE800),
        63: (0x92A0, 0x10320),
        64: (0x3C00, 0xB000),
        127: (0x92A0, 0x10320),
        128: (0x66A0, 0xCB20),
    }
    slots = S.descriptor_slots(129)
    assert {t: slots[t] for t in seen} == seen
    # 64 tasks fill both regions; 50 leave the end of region B to the second batch
    assert S.descriptor_slots(64)[32:] == slots[32:64]
    assert S.descriptor_slots(50)[32] == (
        0x6800 + S.INV_BYTES * 14,
        0xE800 + S.VAR_BYTES * 14,
    )


def entry(wait, post, ordered=None, fifo_push_at=None):
    d = bytearray(S.DMA)
    relocs = ()
    if fifo_push_at is not None:
        d[48:52] = (S.FIFO_REGISTER).to_bytes(4, "little")
        relocs = ((40, "symtab", "buffer.Constant.0.constant", fifo_push_at),)
    return (d, wait, post, relocs) + (() if ordered is None else (ordered,))


def test_check_pushes():
    pushes = {(1, 0): 0x140}
    # a load signalling 66 and touching round 1's barrier 64 only after the push (and its ordered load signalling 63)
    good = {
        "task.dma.1.0": [
            entry(61, 62),
            entry(62, None, True, 0x140),
            entry(62, 63, True),
            entry(64, 65),
        ],
        "task.dma.0.1": [entry(63, 64)],
    }
    S.check_pushes(good, 62, pushes)
    early = {
        "task.dma.1.0": [
            entry(61, 62),
            entry(62, None, True, 0x140),
            entry(62, 63, True),
        ],
        "task.dma.0.1": [entry(60, 64)],  # signals 64 while only waiting for 60
    }
    with pytest.raises(AssertionError, match="touches barrier 64"):
        S.check_pushes(early, 62, pushes)
    with pytest.raises(AssertionError, match="push is missing"):
        S.check_pushes({"task.dma.1.0": [entry(62, 63)]}, 62, pushes)


def test_k_split_rule_and_add_fields():
    import linear_block as LB
    import numpy as np

    # the compiler gives a task at most 8192 inputs; past that it cuts K in two (probed 8704 to 12288)
    assert LB.split_chunk(8192, 1024) is None
    assert (
        LB.split_chunk(10240, 2560) == 80
    )  # PLaMo 3's down projection, as the compiler chunks it
    assert LB.split_chunk(10240, 1024) == 64
    assert LB.split_chunk(9216, 1024) == 128
    with pytest.raises(ValueError):
        LB.split_chunk(20480, 1024)  # three parts: not done
    fields = LB.add_values(
        4, 2560, {"p0": 0x20000, "p1": 0x30000, "out": 0x40000}, 0.6566625833511353, 160
    )
    inv = fields[(LB.INV, 0)]
    # read from the compiler's add of [4, 10240] x [10240, 80] with this output quantization
    assert (
        inv["ppe_fp_scale.ppe_fp_scale"] == 0x3FC2ECD2
        and inv["ppe_cfg.ppe_g8_bias_c"] == 160
    )
    assert (
        inv["ppe_scale_hclamp.ppe_fp_scale_hclamp"] == 0x42BE0000
        and inv["ppe_scale_lclamp.ppe_fp_scale_lclamp"] == 0xC3200000
    )
    assert fields[(LB.VAR, 0)]["weight_size.weight_size"] == 4 * 2560
    mult, bias = LB.partial_records(
        {"x_scale": 0.5, "w_scale": np.array([0.25, 0.125]), "bias": np.array([3, -7])},
        0,
        2,
        last=True,
    )
    assert mult.tolist() == [0.125, 0.0625] and bias.tolist() == [3.0, -7.0]
    assert (
        LB.partial_records(
            {"x_scale": 0.5, "w_scale": np.array([0.25]), "bias": np.array([3])},
            0,
            1,
            False,
        )[1][0]
        == 0
    )


def test_int4_chunks_are_twice_the_int8_ones():
    import linear_block as LB

    # int8 chunks as before: PLaMo 3's gate/up 160, down halves 80, qkv one head (128)
    assert (LB.chunk(2560, 20480), LB.chunk(5120, 2560), LB.chunk(2560, 4096)) == (
        160,
        80,
        128,
    )
    # int4 blocks (16-byte records, then two weights a byte) take chunks up to the same CHUNK_BYTES; the compiler's own
    # one-chunk int4 templates of 320 x 2560 and 320 x 3072 (497 KB) are one task
    assert LB.block_bytes(3072, 320, int4=True) == 16 * 320 + 3072 * 320 // 2 == 496640
    assert LB.block_bytes(2560, 160) == LB.chunk.__globals__["N"].weight_bytes(
        2560, 160, 1
    )
    assert (
        LB.chunk(2560, 20480, int4=True),
        LB.chunk(5120, 2560, int4=True),
        LB.chunk(3072, 2560, int4=True),
        LB.chunk(2560, 4096, int4=True),
    ) == (320, 160, 320, 256)


def test_softmax_scalars_match_the_compiler():
    # the words at 80..143 of the compiler's softmax argument block for [1, 384, 271] (192 rows a SHAVE unit)
    import shave_task as ST

    seen = [0, 0, 1, 3, 271, 271, 1, 1, 192, 192, 271, 271, 1, 1, 0xCB40, 0xCB40]
    assert ST.softmax_scalars(271, 192) == {80 + 4 * i: w for i, w in enumerate(seen)}


def test_layer_program_barriers():
    # RMSNorm (SHAVE), gate/up (3 tasks), Swish and the product (SHAVE), down (2 tasks): every item waits for the
    # barrier the one before signals; a layer's last output takes one barrier more (5 and 10, the final one)
    import layer_program as LP

    b0, stages, tasks, nbar, late, moves = LP.plan(
        [("shave", 0), ("linear", 3), ("shave", 1), ("shave", 2), ("linear", 2)]
    )
    assert b0 == 0 and nbar == 11 and moves == []
    assert stages == {0: (0, 1), 1: (5, 6), 2: (6, 7)}
    assert tasks == [(1, 2), (2, 3), (3, 4), (7, 8), (8, 9)]
    assert late == {1}  # Swish starts on its own doorbell; the product follows it
    # a program starting with a layer: its input signals barrier 1, as blob_sched.linear() has it
    assert LP.plan([("linear", 2)])[:4] == (1, {}, [(1, 2), (2, 3)], 5)
    # K split by hand: two layers, an elementwise add (no output transfer of its own), then the store (final)
    b0, _, tasks, nbar, _, moves = LP.plan(
        [("linear", 2), ("linear", 1), ("eltwise", 1), ("store", 0)]
    )
    assert tasks == [(1, 2), (2, 3), (4, 5), (6, 7)]
    assert moves == [(7, 8)] and nbar == 9
    # attention's core: 4 q x k^T tasks, Softmax (SHAVE, after DPU tasks: its own doorbell), 4 p x v tasks, the store
    b0, stages, tasks, nbar, late, moves = LP.plan(
        [("eltwise", 1)] * 4 + [("shave", 0)] + [("eltwise", 1)] * 4 + [("store", 0)]
    )
    assert b0 == 1 and stages == {0: (5, 6)} and late == {0}
    assert tasks == [(b, b + 1) for b in (1, 2, 3, 4, 6, 7, 8, 9)]
    assert moves == [(10, 11)] and nbar == 12
    # a long cache, head by head: q x k^T streams the head's k rows (a task with weights but no output transfer, so no
    # extra barrier), Softmax, the step's v copied in, p x v streaming v^T
    b0, stages, tasks, nbar, late, moves = LP.plan(
        [
            ("linear", 2),
            ("stream", 1),
            ("shave", 0),
            ("copy", 0),
            ("stream", 1),
            ("store", 0),
        ]
    )
    assert tasks == [(1, 2), (2, 3), (4, 5), (7, 8)] and stages == {0: (5, 6)}
    assert moves == [(6, 7), (8, 9)] and nbar == 10 and late == {0}


def test_table_task_records():
    # attention's products read b's rows through a weight table: per row its on-chip address, 0xffffff, the scale and
    # the bias (fp32); a masked cache slot is a bias of -inf
    import struct

    import layer_program as LP

    table = LP.TableTask.table([0x18000, 0x18100], 0.125, [0.0, float("-inf")])
    assert len(table) == 32
    assert struct.unpack("<IIff", table[:16]) == (0x18000, 0xFFFFFF, 0.125, 0.0)
    assert struct.unpack("<IIff", table[16:]) == (
        0x18100,
        0xFFFFFF,
        0.125,
        float("-inf"),
    )
    assert struct.unpack("<IIff", LP.TableTask.table([0x40])) == (
        0x40,
        0xFFFFFF,
        1.0,
        0.0,
    )


def test_layer_program_relays():
    # a DMA list whose waits jump by more than 8 barriers gets empty transfers waiting every 8 in between (each signals
    # the next barrier), so its head never looks at a physical barrier whose use 16 before is still open: the copy after
    # qkv's last output (waiting 33) waits for 49
    import layer_program as LP

    relay = lambda b: ("relay", b, b + 1)  # noqa: E731
    entries = [
        ("load", None, 1),
        ("out", 2, 3),
        ("out", 33, 34),
        ("copy", 49, 50),
        ("store", 50, 51),
    ]
    got = LP.relayed(entries, relay)
    assert [x[:2] for x in got] == [
        ("load", None),
        ("out", 2),
        ("relay", 10),
        ("relay", 18),
        ("relay", 26),
        ("out", 33),
        ("relay", 41),
        ("copy", 49),
        ("store", 50),
    ]
    assert LP.relayed(entries[:2], relay) == entries[:2]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="scripts/npu/zenpu.py is the Linux driver interface (fcntl)",
)
def test_zenpu_sequence_puts_a_barrier_between_steps():
    # zenpu.Sequence (one submit for a whole decode pass) with a fake driver: graph executes and copies in order, a
    # barrier between every two steps, copies of the arrays' own addresses and sizes
    import numpy as np

    sys.path.insert(0, os.path.join(HERE, "..", "scripts", "npu"))
    import zenpu

    calls = []

    class Fake:
        def __getattr__(self, name):
            return lambda *a: calls.append((name, a)) or 0

    dev = type("Dev", (), {})()
    dev.ze, dev.g, dev.ctx, dev.device, dev.ordinal = Fake(), Fake(), None, None, 0
    seq = zenpu.Sequence(dev)
    graph = type("G", (), {"handle": "g0"})()
    src, dst = np.zeros(8, np.float16), np.zeros(16, np.uint8)
    seq.execute(graph)
    seq.copy(dst, src.view(np.uint8))
    seq.execute(graph)
    with pytest.raises(ValueError):
        seq.copy(dst[:8], src.view(np.uint8))
    assert [n for n, _ in calls] == [
        "zeCommandListCreate",
        "AppendGraphExecute",
        "zeCommandListAppendBarrier",
        "zeCommandListAppendMemoryCopy",
        "zeCommandListAppendBarrier",
        "AppendGraphExecute",
    ]
    copy = calls[3][1]
    assert (copy[1].value, copy[2].value, copy[3]) == (
        dst.ctypes.data,
        src.ctypes.data,
        16,
    )
    seq.list = None  # nothing to destroy
