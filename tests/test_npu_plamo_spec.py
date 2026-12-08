"""Host-side checks of PLaMo 3's prompt-lookup speculative decoding (scripts/npu/plamo3/plamo3_npu.py): the output is
greedy decoding's, token for token, in fewer passes, and a pass keeps only the rows the greedy choices confirm."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "npu", "plamo3"))
import plamo3_npu as P  # noqa: E402

V = 20


def next_token(seq):
    """A toy model: the next token from the last two (periodic, so the text repeats and drafts can match)."""
    return (
        seq[-1] * 7 + (seq[-2] if len(seq) > 1 else 0) * 3 + 5
    ) % 9 + 2  # 2 .. 10: never an end token


class FakeNpu:
    """feed() as plamo3_npu.Npu's: row j's logits depend on the kept tokens and the rows up to j only, so a pass that
    kept a wrong row would change every later choice."""

    def __init__(self, rows, model=next_token):
        self.meta, self.model = {"rows": rows}, model
        self.seq, self.passes = [], 0

    def feed(self, tokens, logits_rows, keep=None):
        assert 0 < len(tokens) <= self.meta["rows"]
        self.passes += 1
        logits = []
        for r in logits_rows:
            lg = np.zeros(V, np.float32)
            lg[self.model(self.seq + list(tokens[: r + 1]))] = 1
            logits.append(lg)
        self.seq += list(tokens[: keep(logits) if keep else len(tokens)])
        return logits


def decode(prompt, rows, spec, max_new=40):
    npu = FakeNpu(rows)
    for at in range(0, len(prompt), rows):
        logits = npu.feed(prompt[at : at + rows], [len(prompt[at : at + rows]) - 1])[0]
    out, times, all_logits, drafted, kept = P.generate(
        npu, prompt, logits, max_new, spec
    )
    assert all(int(np.argmax(lg)) == t for lg, t in zip(all_logits, out))
    assert npu.seq == prompt + out[:-1]  # every token but the last went in, each once
    return out, npu.passes, drafted, kept


def test_draft_tokens():
    assert P.draft_tokens([5, 6, 7, 8, 5, 6], 3) == [7, 8, 5]
    assert P.draft_tokens([1, 2, 3], 2) == []
    assert P.draft_tokens([4, 9, 4], 3) == [
        9,
        4,
    ]  # the latest occurrence, up to the end
    assert P.draft_tokens([3, 1, 3, 2, 3], 1) == [2]


def test_accept():
    one = lambda t: np.eye(V, dtype=np.float32)[t]  # noqa: E731
    assert P.accept([4, 5, 6], [one(4), one(5), one(7), one(9)]) == (3, [4, 5, 7])
    assert P.accept([4], [one(3), one(4)]) == (1, [3])
    assert P.accept([], [one(8)]) == (1, [8])
    assert P.accept([4, 5], [one(4), one(5), one(6)]) == (3, [4, 5, 6])


def test_spec_is_greedy_in_fewer_passes():
    prompt = [3, 4, 5, 6, 7, 3, 4]
    greedy, greedy_passes, _, _ = decode(prompt, 4, False)
    spec, spec_passes, drafted, kept = decode(prompt, 4, True)
    assert spec == greedy and len(greedy) == 40
    assert kept > 0 and spec_passes < greedy_passes
    one_row, _, _, _ = decode(prompt, 1, True)  # one row a pass: no room for drafts
    assert one_row == greedy


def test_stop_token_ends_a_pass():
    npu = FakeNpu(4, lambda seq: P.STOP[1] if len(seq) >= 15 else next_token(seq))
    logits = npu.feed([3, 4, 5, 6], [3])[0]
    out, _, _, _, _ = P.generate(npu, [3, 4, 5, 6], logits, 40, True)
    assert out[-1] == P.STOP[1] and P.STOP[1] not in out[:-1]


def test_drafts_capped_by_head_rows():
    """A one-row head would run once a draft: no drafts then."""
    prompt = [3, 4, 5, 6, 7, 3, 4]
    npu = FakeNpu(4)
    npu.head_rows = 1
    logits = npu.feed(prompt[:4], [3])[0]
    logits = npu.feed(prompt[4:], [2])[0]
    out, times, _, drafted, _ = P.generate(npu, prompt, logits, 20, True)
    assert drafted == 0 and len(times) == len(out) - 1
