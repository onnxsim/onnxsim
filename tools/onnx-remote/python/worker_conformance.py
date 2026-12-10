#!/usr/bin/env python3
"""Check that an onnx-remote worker follows the worker contract (README.md, "Worker contract"). For workers in this
repository and outside it (nfcxx's tools/onnx-remote-workers: the Hexagon cDSP and AXCL workers vendor remote_transport.*).

  worker_conformance.py HOST PORT [--keepalive] [--artifact FILE [--artifact-id ID] [--input DTYPE:ELEMS ...]]

Checks, each printed as `ok` or `FAIL` (exit status 1 on any failure):
  - capabilities: ok; the manifest is JSON with schema_version 1, protocol "onnx-remote-v5" (and protocol_version 5 when it
    is given), a non-empty runner_id, ready true, and supported_ops a list of strings;
  - an op the worker does not know is answered with ok=false and an error (not a dropped connection), and the worker still
    answers capabilities afterwards;
  - with --artifact, when supported_ops lists load_compiled and run_compiled: load_compiled ok; run_compiled of that artifact
    id with the --input tensors (zeros; DTYPE is an ONNX data type number, 1 float32, 7 int64, ...) ok, outputs a list of
    arrays; run_compiled of an unknown artifact id answered with ok=false and an error.
Uses only onnx_remote_client.py (numpy)."""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_remote_client as C  # noqa: E402

PROTOCOL, PROTOCOL_VERSION = "onnx-remote-v5", 5
NP = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64, 10: np.float16, 11: np.float64}

failures = 0


def check(cond, what):
    global failures
    print(("ok   " if cond else "FAIL ") + what)
    failures += 0 if cond else 1
    return cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--keepalive", action="store_true", help="reuse one connection (workers that serve several requests)")
    ap.add_argument("--artifact")
    ap.add_argument("--artifact-id", default="conformance")
    ap.add_argument("--input", action="append", default=[], help="DTYPE:ELEMS, zeros (repeat per input, in order)")
    a = ap.parse_args()
    cli = C.Client(a.host, a.port, keepalive=a.keepalive, io_timeout=600)

    r = cli.request("capabilities", check=False)
    if not check(r.ok, f"capabilities answered ({r.error or 'ok'})"):
        return 1
    try:
        m = json.loads(r.manifest)
    except ValueError as e:
        check(False, f"capabilities manifest is JSON ({e})")
        return 1
    check(m.get("schema_version") == 1, f"schema_version 1 (got {m.get('schema_version')!r})")
    check(m.get("protocol") == PROTOCOL, f"protocol {PROTOCOL} (got {m.get('protocol')!r})")
    if "protocol_version" in m:
        check(m["protocol_version"] == PROTOCOL_VERSION, f"protocol_version {PROTOCOL_VERSION} (got {m['protocol_version']!r})")
    else:
        print("note protocol_version not reported (optional for workers older than the field)")
    check(isinstance(m.get("runner_id"), str) and m["runner_id"], f"runner_id (got {m.get('runner_id')!r})")
    check(m.get("ready") is True, f"ready true (got {m.get('ready')!r})")
    ops = m.get("supported_ops", [])
    check(isinstance(ops, list) and all(isinstance(o, str) for o in ops), f"supported_ops a list of strings (got {ops!r})")

    r = cli.request("no-such-op-conformance", check=False)
    check(not r.ok and bool(r.error), f"unknown op refused with an error ({r.error!r})")
    r = cli.request("capabilities", check=False)
    check(r.ok, "capabilities again after the refusal")

    if a.artifact:
        if not ("load_compiled" in ops and "run_compiled" in ops):
            check(False, "--artifact given, but supported_ops has no load_compiled / run_compiled")
            return 1
        r = cli.request("load_compiled", artifact_id=a.artifact_id, artifact=open(a.artifact, "rb").read(), check=False)
        check(r.ok, f"load_compiled {a.artifact_id} ({r.error or 'ok'})")
        inputs = []
        for spec in a.input:
            dt, n = (int(x) for x in spec.split(":"))
            inputs.append(np.zeros(n, NP[dt]))
        r = cli.request("run_compiled", inputs, artifact_id=a.artifact_id, check=False)
        check(r.ok and isinstance(r.outputs, list), f"run_compiled {a.artifact_id} ({r.error or f'{len(r.outputs)} outputs'})")
        r = cli.request("run_compiled", inputs, artifact_id="conformance-no-such-artifact", check=False)
        check(not r.ok and bool(r.error), f"run_compiled of an unknown artifact refused ({r.error!r})")
    cli.close()
    print(f"{'PASS' if failures == 0 else 'FAIL'}: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
