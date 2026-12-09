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

    def context(self, tokens, r, parents):
        """The tokens row r sees: the kept ones, then its ancestors in the block and itself."""
        chain = [r]
        while parents is not None and parents[chain[-1]] >= 0:
            chain.append(parents[chain[-1]])
        rows = sorted(chain) if parents is not None else range(r + 1)
        return self.seq + [tokens[j] for j in rows]

    def feed(self, tokens, logits_rows, keep=None, parents=None):
        assert 0 < len(tokens) <= self.meta["rows"]
        self.passes += 1
        logits = []
        for r in logits_rows:
            lg = np.zeros(V, np.float32)
            lg[self.model(self.context(tokens, r, parents))] = 1
            logits.append(lg)
        self.before = list(self.seq)
        m = keep(logits) if keep else len(tokens)
        self.seq += [tokens[j] for j in m] if isinstance(m, list) else list(tokens[:m])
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


class FakeHead:
    """A head graph with K draft heads: logits rows [R * (K + 1), V], the draft rows after the pass's own (the guess
    scored 1, a wrong token 0.5 as the second best)."""

    def __init__(self, rows, k):
        self.med_k, self.y = k, np.zeros((rows * (k + 1), V), np.float32)

    def view(self, name, shape):
        assert name == "logits"
        return self.y.reshape(shape)


class MedusaNpu(FakeNpu):
    """Draft head j after row r guesses the token j + 1 after row r's choice: right when `good(seq)`, else a wrong one
    (and then, when `second(seq)`, right as its second best). `tree`: feed() takes a tree of drafts."""

    def __init__(self, rows, k, good, second=lambda seq: False, tree=False):
        super().__init__(rows)
        self.head, self.head_rows, self.good, self.second, self.tree = (
            FakeHead(rows, k),
            rows,
            good,
            second,
            tree,
        )

    def feed(self, tokens, logits_rows, keep=None, parents=None):
        R, k = self.head_rows, self.head.med_k
        self.head.y[...] = 0
        for j, r in enumerate(logits_rows):
            seq = self.context(tokens, r, parents)
            seq.append(self.model(seq))  # row r's own choice
            for d in range(k):
                seq.append(self.model(seq))
                wrong = seq[-1] % 9 + 2  # never seq[-1]
                best, other = (
                    (seq[-1], wrong)
                    if self.good(seq)
                    else (wrong, seq[-1] if self.second(seq) else wrong % 9 + 2)
                )
                self.head.y[R * (d + 1) + j, other] = 0.5
                self.head.y[R * (d + 1) + j, best] = 1
        return super().feed(tokens, logits_rows, keep, parents)


def medusa_decode(prompt, good, max_new=40, second=lambda seq: False, tree=False):
    npu = MedusaNpu(4, 3, good, second, tree)
    for at in range(0, len(prompt), 4):
        logits = npu.feed(prompt[at : at + 4], [len(prompt[at : at + 4]) - 1])[0]
    first = P.med_drafts(npu.head, npu.head_rows, 0, 2)
    out, times, all_logits, drafted, kept = P.generate(
        npu, prompt, logits, max_new, False, first
    )
    assert all(int(np.argmax(lg)) == t for lg, t in zip(all_logits, out))
    assert npu.seq == prompt + out[:-1]
    return out, npu.passes, kept


def test_medusa_is_greedy():
    prompt = [3, 4, 5, 6, 7, 3, 4]
    greedy, greedy_passes, _, _ = decode(prompt, 4, False)
    right, right_passes, kept = medusa_decode(prompt, lambda seq: True)
    assert right == greedy and kept > 0 and right_passes < greedy_passes / 3
    some, some_passes, _ = medusa_decode(prompt, lambda seq: len(seq) % 3 != 0)
    assert some == greedy and right_passes <= some_passes < greedy_passes
    wrong, wrong_passes, kept = medusa_decode(prompt, lambda seq: False)
    assert wrong == greedy and kept == 0


def test_accept_tree():
    one = lambda t: np.eye(V, dtype=np.float32)[t]  # noqa: E731
    # rows: 0 the next token, 1 (a1, after 0), 2 (a2, after 1), 3 (b1, after 0)
    assert P.accept_tree([4, 5, 6], [0, 1, 0], [one(4), one(5), one(9), one(9)]) == (
        [0, 1, 2],
        [4, 5, 9],
    )
    assert P.accept_tree([4, 5, 6], [0, 1, 0], [one(6), one(9), one(9), one(7)]) == (
        [0, 3],
        [6, 7],
    )
    assert P.accept_tree([4, 5, 6], [0, 1, 0], [one(8), one(9), one(9), one(9)]) == (
        [0],
        [8],
    )
    assert P.med_tree([[4, 6], [5, 7], [8, 9]], 3) == ([4, 5, 6], [0, 1, 0])
    assert P.med_tree([[4, 6], [5, 7], [8, 9]], 2) == ([4, 5], [0, 1])


def test_medusa_tree_is_greedy():
    """A tree [a1, a2 after a1, b1]: the first head's second best keeps a token when its best is wrong."""
    prompt = [3, 4, 5, 6, 7, 3, 4]
    greedy, greedy_passes, _, _ = decode(prompt, 4, False)
    never, always = (
        (lambda seq: False),
        (lambda seq: True),
    )  # every best guess wrong, every second best right
    chain, chain_passes, chain_kept = medusa_decode(prompt, never, second=always)
    tree, tree_passes, tree_kept = medusa_decode(
        prompt, never, second=always, tree=True
    )
    assert chain == greedy and tree == greedy
    assert chain_kept == 0 and chain_passes == greedy_passes
    assert tree_kept > 0 and tree_passes < greedy_passes * 0.6
