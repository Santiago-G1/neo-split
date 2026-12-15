"""The server's HTTP side: API key, the queue, clients that leave, streams that stay alive during long reads."""
import contextlib
import hmac
import json
import select
import socket
import threading
import time
from collections import deque

PING = 10.0  # seconds of silence after which a stream sends a keepalive, so that clients and proxies do not time out


class Gone(Exception):
    """The client closed the connection."""


def allowed(headers, key):
    """Whether a request carries the API key (always true without one). The comparison takes the same time for any wrong key."""
    if not key:
        return True
    got = headers.get("Authorization") or ""
    scheme, _, tok = got.partition(" ")
    ok = hmac.compare_digest(tok.strip().encode("utf-8", "replace"), key.encode())
    return ok and scheme.lower() == "bearer"


def is_local(host):
    return host in ("localhost", "::1") or host.startswith("127.")


def error(msg, kind="invalid_request_error", code=None, param=None):
    return {"error": {"message": msg, "type": kind, "param": param, "code": code}}


class Queue:
    """One request at a time, in the order they came. A client that leaves while it waits gives up its place."""

    def __init__(self):
        self.cv = threading.Condition()
        self.line = deque()
        self.busy = 0
        self.closed = False

    @contextlib.contextmanager
    def turn(self, client):
        me = object()
        with self.cv:
            self.line.append(me)
            try:
                while self.busy or self.line[0] is not me:
                    self.cv.wait(0.5)
                    if client.gone():
                        raise Gone()
            except BaseException:
                self.line.remove(me)
                self.cv.notify_all()
                raise
            self.line.popleft()
            self.busy = 1
        try:
            yield
        finally:
            with self.cv:
                self.busy = 0
                self.cv.notify_all()

    def waiting(self):
        return len(self.line)

    def drain(self, seconds):
        """Waits for the current answer; no more than `seconds`."""
        end = time.time() + seconds
        with self.cv:
            self.closed = True
            while self.busy and time.time() < end:
                self.cv.wait(0.2)


class Client:
    """One request's connection. While its request runs, a thread watches it: on_gone() once when the client leaves, and for a
    stream a comment after every PING seconds of silence, or progress reports if the request asked for them."""

    def __init__(self, handler, stream=False):
        self.h = handler
        self.stream = stream
        self.lock = threading.Lock()
        self.left = False
        self.last = time.time()
        self.done = threading.Event()
        self.on_gone = None
        self.progress = None  # a function that gives the next progress chunk, or None
        # A keepalive chunk the request sets (an empty delta): SSE comments keep
        # proxies happy but clients that count chunks for their stale detector
        # (Hermes: "SSE pings but no chunks") ignore them and kill the stream.
        self.ping = None

    def gone(self):
        if not self.left:
            try:
                r, _, _ = select.select([self.h.connection], [], [], 0)
                self.left = bool(r) and not self.h.connection.recv(1, socket.MSG_PEEK)
            except (OSError, ValueError):
                self.left = True
        return self.left

    def check(self):
        if self.left:
            raise Gone()

    def __enter__(self):
        if self.stream:
            self.h.send_response(200)
            self.h.send_header("Content-Type", "text/event-stream")
            self.h.send_header("Cache-Control", "no-cache")
            self.h.send_header("X-Accel-Buffering", "no")
            self.h.send_header("Transfer-Encoding", "chunked")
            self.h.end_headers()
            self.write(b": connected\n\n")
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.done.set()

    def _watch(self):
        while not self.done.wait(0.5):
            if self.stream:
                try:
                    c = self.progress() if self.progress else None
                    if c:
                        self.send(c)
                    elif time.time() - self.last > PING:
                        if self.ping:
                            self.send(self.ping())
                        else:
                            self.write(b": waiting\n\n")
                except Gone:
                    pass
            if self.gone():
                if self.on_gone and not self.done.is_set():
                    self.on_gone()
                return

    def write(self, data):
        with self.lock:
            if self.done.is_set():
                return
            try:
                self.h.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.h.wfile.flush()
            except (OSError, ValueError):
                self.left = True
                raise Gone()
            self.last = time.time()

    def send(self, obj):
        self.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

    def end(self):
        self.write(b"data: [DONE]\n\n")
        self.done.set()
        with self.lock:
            try:
                self.h.wfile.write(b"0\r\n\r\n")
                self.h.wfile.flush()
            except (OSError, ValueError):
                raise Gone()
