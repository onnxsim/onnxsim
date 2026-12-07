"""scripts/npu/dpu-probes/kv_slots.py without a device: plamo_decode.py's cache slots. A sliding-window ring shows each
row of every pass exactly the positions its window holds (the table bias and the per-row mask together), and never
overwrites one still needed; full-attention slots are positions, refused past the end; the chunked v layout is a
permutation with each chunk's columns packed."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "npu", "dpu-probes"))
import kv_slots as KS  # noqa: E402


def test_window_keys():
    assert KS.window_keys(1) == 2048  # S = 1: 2047 slots, the window exactly
    assert KS.window_keys(4) == 2064
    assert KS.window_keys(4, 16) == 32


def _open(sl, p, S):
    """bool [S, Cn]: the slots each row of the pass at p sees through the bias and the row mask, as the device applies
    them."""
    ok = np.tile(sl.bias(p) == 0, (S, 1))
    rows = sl.row_mask(p)
    return ok if rows is None else ok & (rows == 0)


@pytest.mark.parametrize(
    "S, Cn, window",
    [(4, 2060, 2048), (1, 2047, 2048), (4, 15, 16), (4, 20, 16), (2, 15, 16)],
)
def test_ring_shows_each_row_its_window(S, Cn, window):
    sl = KS.Slots(S, Cn, window)
    rng = np.random.default_rng(0)
    p, end = 0, 3 * Cn + 50 if Cn < 100 else 5000
    while p < end:
        n = int(rng.integers(1, S + 1))  # prompt blocks and single generated tokens
        ok = _open(sl, p, S)
        for r in range(S):
            seen = np.sort(sl.pos[ok[r]])
            assert np.array_equal(seen, np.arange(max(0, p + r - window + 1), p)), (
                p,
                r,
            )
        assert np.array_equal(sl.mask(p)[:, S:] == 0, ok)
        sl.write(p, n)
        p += n


def test_ring_needs_window_minus_one_slots():
    with pytest.raises(ValueError):
        KS.Slots(4, 2046, 2048)


def test_full_slots_are_positions():
    sl = KS.Slots(4, 4092)
    sl.write(0, 3000)
    assert np.array_equal(sl.slots(3000, 4), np.arange(3000, 3004))
    assert np.array_equal(sl.bias(3000) == 0, np.arange(4092) < 3000)
    assert sl.row_mask(3000) is None
    sl.slots(4088, 4)
    with pytest.raises(ValueError):
        sl.slots(4089, 4)


@pytest.mark.parametrize(
    "S, L, chunk", [(4, 64, 16), (1, 64, 16), (4, 2064, None), (4, 4096, 1024)]
)
def test_chunked_v_layout(S, L, chunk):
    hd = 8
    keys = KS.Keys(S, L, chunk, hd)
    off = keys.v_offsets(np.arange(keys.Cn))
    assert sorted(off.reshape(-1).tolist()) == list(
        range(hd * keys.Cn)
    )  # a permutation of the v region
    covered = []
    for c in range(keys.nc):
        first, n = keys.chunk_slots(c)
        covered += range(first, first + n)
        # the chunk's columns packed as [hd, n] from element hd * first: one contiguous stream
        np.testing.assert_array_equal(
            off[:, first : first + n], hd * first + np.arange(hd * n).reshape(hd, n)
        )
        assert keys.key_of_slot(first) == (c * keys.chunk if c else S)
    assert covered == list(range(keys.Cn))
    if keys.nc == 1:  # one chunk: v^T [hd, Cn], as before
        np.testing.assert_array_equal(
            off, np.arange(hd)[:, None] * keys.Cn + np.arange(keys.Cn)[None]
        )
