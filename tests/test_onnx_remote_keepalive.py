"""onnx_remote_client.Client(keepalive=True) against in-process fake workers: a worker that serves several requests on one
connection (onnx-remote-hexagon-worker) gets them all on one socket, and a worker that closes after every response (the
other workers, older hexagon workers) still answers every call, each request processed exactly once."""

import os
import socket
import sys
import threading

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "onnx-remote", "python"))

import onnx_remote_client as rc  # noqa: E402


class FakeWorker:
    """Echoes each request's first input + 1; `per_connection` requests per accepted socket (None: until the client closes)."""

    def __init__(self, per_connection):
        self.per_connection = per_connection
        self.connections = 0
        self.served = []  # request ids, in order
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            self.connections += 1
            with conn:
                n = 0
                while self.per_connection is None or n < self.per_connection:
                    try:
                        req = rc.receive_request(conn)
                    except (rc.ProtocolError, OSError):
                        break
                    self.served.append(req.request_id)
                    out = rc.Response(
                        request_id=req.request_id, outputs=[req.inputs[0] + 1]
                    )
                    conn.sendall(rc.encode_response(out))
                    n += 1

    def close(self):
        self.listener.close()


def _calls(worker, n):
    with rc.Client("127.0.0.1", worker.port, keepalive=True, io_timeout=10) as cli:
        return [cli.run("echo", [np.full(4, i, np.float32)])[0] for i in range(n)]


def test_keepalive_reuses_one_connection():
    w = FakeWorker(per_connection=None)
    try:
        outs = _calls(w, 5)
    finally:
        w.close()
    assert [float(o[0]) for o in outs] == [1, 2, 3, 4, 5]
    assert w.connections == 1 and w.served == [1, 2, 3, 4, 5]


def test_keepalive_reconnects_when_the_worker_closes():
    w = FakeWorker(per_connection=1)
    try:
        outs = _calls(w, 5)
    finally:
        w.close()
    assert [float(o[0]) for o in outs] == [1, 2, 3, 4, 5]
    assert w.served == [
        1,
        2,
        3,
        4,
        5,
    ]  # each request processed once, none resent after being served
