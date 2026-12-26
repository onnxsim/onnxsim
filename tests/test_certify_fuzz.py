"""``scripts/certify_fuzz.py`` finds no wrong proof, and would find one."""

import importlib.util
import pathlib
import sys

import pytest

pytest.importorskip("z3", reason="onnxsim.certify needs the 'verify' extra (z3-solver)")
from onnxsim import certify as C  # noqa: E402

_PATH = pathlib.Path(__file__).parent.parent / "scripts" / "certify_fuzz.py"


@pytest.fixture(scope="module")
def fuzz():
    spec = importlib.util.spec_from_file_location("certify_fuzz", _PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # for its dataclasses
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_no_wrong_proof(fuzz):
    cases = list(fuzz.run(seed=0, start=0, cases=100))
    assert [c.number for c in cases if c.wrong] == []
    assert sum(c.excess is not None for c in cases) >= 5


def test_the_search_finds_a_wrong_rule(fuzz, monkeypatch):
    # The rule that certify once had: inputs equal within the tolerance are enough for any
    # operator.
    monkeypatch.setattr(C, "_keeps_close", lambda d: set(range(len(d.inputs))))
    found = next((c for c in fuzz.run(seed=0, start=0, cases=300) if c.wrong), None)
    assert found is not None and found.status == C.PROVED_CONGRUENCE
