"""Where plamo_decode.py's layer programs keep each position's k and v, and what a pass attends to (no device needed).

A layer program attends over L keys a pass: its S block rows, then Cn = L - S cache slots, held in the layer graph's own
input (k [4, Cn, 128], v transposed) and streamed from DDR. q x k^T's table bias opens (0) or closes (-inf) a slot for
every row of the pass; the mask added to the scores (S > 1) can differ by row.

- Sliding-window layers (PLaMo 3's window_size 2048; modeling_plamo.swa_mask: a query at position p attends keys
  p - 2047 .. p): a ring, the slot of position p is p mod Cn. A pass at positions p .. p + S - 1 needs the 2047 positions
  before p for its first row, so Cn >= 2047 (L = window_keys(S)); the table opens the slots of p - 2047 .. p - 1, and
  the mask closes, for row r, the r oldest of them (positions before p + r - 2047). Keys need not be in order: each was
  stored after RoPE at its own position.
- Full-attention layers: slot = position, up to Cn positions (the maximum context); the table opens every slot written.
  Their L keys a pass are streamed in chunks of `chunk` keys (q x k^T and p x v a chunk at a time): chunk 0 is the
  block's S rows and the first chunk - S slots, chunk c > 0 the next `chunk` slots. v is stored chunk by chunk, each
  chunk's columns packed ([128, n] for its n slots), so that each chunk's stream is one contiguous read.
"""
import numpy as np

WINDOW = 2048  # PLaMo 3's window_size
FP16_MASK = -65504.0  # a closed position in the fp16 mask


def window_keys(S, window=WINDOW):
    """Keys a pass of a sliding-window layer attends over: its S rows and at least window - 1 cache slots, rounded up to
    16 (the products' channel granularity). 2048 for S = 1, 2064 for S = 4."""
    return -(-(S + window - 1) // 16) * 16


class Keys:
    """The L keys of a pass in chunks of `chunk` (L for one chunk): which cache slots each chunk streams, and where a
    slot's v column lies in a KV head's v region (HD x Cn elements)."""

    def __init__(self, S, L, chunk=None, hd=128):
        self.S, self.L, self.hd = S, L, hd
        self.chunk = chunk or L
        if L % self.chunk or self.chunk <= S:
            raise ValueError("%d keys do not split into chunks of %d" % (L, self.chunk))
        self.nc, self.Cn = L // self.chunk, L - S

    def chunk_slots(self, c):
        """(first slot, number of slots) of chunk c."""
        if c == 0:
            return 0, self.chunk - self.S
        return c * self.chunk - self.S, self.chunk

    def key_of_slot(self, slots):
        """The key index (0 .. L - 1, the block's rows first) of cache slots."""
        return np.asarray(slots) + self.S

    def v_offsets(self, slots):
        """[hd, len(slots)] element offsets, in a KV head's v region, of the v columns of `slots`: chunk c's columns
        packed as [hd, n_c] from element hd * (chunk c's first slot)."""
        slots = np.asarray(slots)
        key = slots + self.S
        c = key // self.chunk
        first = np.where(c == 0, 0, c * self.chunk - self.S)
        n = np.where(c == 0, self.chunk - self.S, self.chunk)
        return self.hd * first[None] + np.arange(self.hd)[:, None] * n[None] + (slots - first)[None]


class Slots:
    """The cache slots of one kind of layer and the positions they hold. `window` None: full attention, slot = position,
    at most Cn positions; else a ring of Cn >= window - 1 slots."""

    def __init__(self, S, Cn, window=None):
        if window is not None and Cn < window - 1:
            raise ValueError("a window of %d needs %d slots, there are %d" % (window, window - 1, Cn))
        self.S, self.Cn, self.window = S, Cn, window
        self.pos = np.full(Cn, -1, np.int64)  # the position each slot holds, -1 none

    def slots(self, p, n):
        """The slots positions p .. p + n - 1 go to; a full-attention layer refuses positions past its slots."""
        if self.window is None:
            if p + n > self.Cn:
                raise ValueError("positions to %d: the full-attention layers hold %d (the maximum context)" % (p + n - 1, self.Cn))
            return np.arange(p, p + n)
        return np.arange(p, p + n) % self.Cn

    def write(self, p, n):
        """Positions p .. p + n - 1 now in their slots (after the pass at p)."""
        self.pos[self.slots(p, n)] = np.arange(p, p + n)

    def visible(self, p, r=0):
        """bool [Cn]: the slots row r of the pass at p (position p + r) attends to (the block's own rows aside)."""
        held = (self.pos >= 0) & (self.pos < p)
        if self.window is None:
            return held
        return held & (self.pos > p + r - self.window)

    def bias(self, p):
        """q x k^T's table bias for the cache slots of the pass at p (fp32 [Cn]): 0 open, -inf closed; the same for every
        row (the window as its first row sees it)."""
        return np.where(self.visible(p), 0.0, -np.inf).astype(np.float32)

    def row_mask(self, p, depth=None):
        """The mask's cache columns for the pass at p (fp16 [S, Cn]): rows that see fewer slots than the first row (in a
        sliding window, row r at position p + depth[r] loses the depth[r] oldest; depth[r] = r without a tree) are
        closed there; None for a full-attention layer."""
        if self.window is None:
            return None
        first = self.visible(p)
        out = np.zeros((self.S, self.Cn), np.float16)
        for r in range(1, self.S):
            out[r, first & ~self.visible(p, r if depth is None else depth[r])] = FP16_MASK
        return out

    def mask(self, p):
        """The whole [S, S + Cn] mask (0 / -inf) a pass at p must apply, for numpy references: causal inside the block,
        then each row's visible slots."""
        m = np.full((self.S, self.S + self.Cn), -np.inf, np.float32)
        for r in range(self.S):
            m[r, :r + 1] = 0
            m[r, self.S:][self.visible(p, r)] = 0
        return m
