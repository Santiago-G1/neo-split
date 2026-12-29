#!/usr/bin/env python3
"""Multi-model OpenAI router for Project Neo.

Qwen4 and Project-Muse stay separate engines: this process only owns the HTTP
surface, the model registry and (optionally) the lifecycle of their services.
It never imports either engine and never touches their hot paths.

The design follows Basalt's model/router split: model-specific adapters keep
their own kernels and protocols; the router chooses a backend, queues requests
while a switch is in progress, and swaps the service only when a request asks
for another model. With ``auto_swap`` off, routing is a pure proxy.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import http.client
import http.server
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any, Deque, Dict, List, Optional, Tuple

LOG = logging.getLogger("neo-router")

# Client paths that map to the same upstream endpoint.
UPSTREAM_PATHS = {
    "/v1/chat/completions": "/v1/chat/completions",
    "/chat/completions": "/v1/chat/completions",
    "/v1/completions": "/v1/completions",
    "/completion": "/v1/completions",
}


class ConfigError(RuntimeError):
    pass


class UnknownModel(RuntimeError):
    pass


class BackendUnavailable(RuntimeError):
    pass


class RouterClosed(RuntimeError):
    pass


@dataclasses.dataclass
class Backend:
    name: str
    base_url: str
    health_path: str = "/health"
    service: Optional[str] = None
    start_timeout: float = 300.0
    stop_timeout: float = 60.0

    def __post_init__(self) -> None:
        u = urllib.parse.urlparse(self.base_url)
        if u.scheme != "http" or not u.hostname:
            raise ConfigError(f"backend {self.name}: base_url must be http://host[:port]")
        self.host = u.hostname
        self.port = u.port or 80
        self.path_prefix = u.path.rstrip("/")

    def path(self, suffix: str) -> str:
        if not suffix.startswith("/"):
            suffix = "/" + suffix
        return (self.path_prefix + suffix) or "/"


@dataclasses.dataclass
class ModelEntry:
    id: str
    backend: str
    upstream_model: str
    aliases: List[str] = dataclasses.field(default_factory=list)
    context_length: Optional[int] = None
    capabilities: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Registry:
    backends: Dict[str, Backend]
    models: Dict[str, ModelEntry]
    aliases: Dict[str, str]
    default_model: str

    def resolve(self, model: Optional[str]) -> ModelEntry:
        requested = model if isinstance(model, str) and model.strip() else self.default_model
        key = self.aliases.get(requested, requested)
        entry = self.models.get(key)
        if entry is None:
            raise UnknownModel(f"unknown model {requested!r}; available: {', '.join(sorted(self.models))}")
        return entry


@dataclasses.dataclass
class RouterConfig:
    host: str
    port: int
    api_key: str
    auto_swap: bool
    request_timeout: float
    health_timeout: float
    poll_seconds: float
    registry: Registry
    config_path: str = ""

    @property
    def default_model(self) -> str:
        return self.registry.default_model


def _num(value: Any, name: str, default: float, minimum: float = 0.0) -> float:
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a number")
    if out < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return out


def load_config(path: str) -> RouterConfig:
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError("config root must be an object")

    backends: Dict[str, Backend] = {}
    rb = raw.get("backends")
    if not isinstance(rb, dict) or not rb:
        raise ConfigError("config needs a non-empty backends object")
    for name, item in rb.items():
        if not isinstance(item, dict):
            raise ConfigError(f"backend {name} must be an object")
        base = item.get("base_url")
        if not isinstance(base, str) or not base:
            raise ConfigError(f"backend {name}: missing base_url")
        health_path = item.get("health_path", "/health")
        service = item.get("service")
        if service is not None and (not isinstance(service, str) or not service):
            raise ConfigError(f"backend {name}: invalid service")
        backends[name] = Backend(
            name=name,
            base_url=base,
            health_path=health_path if isinstance(health_path, str) else "/health",
            service=service,
            start_timeout=_num(item.get("start_timeout_seconds"), f"backend {name}.start_timeout_seconds", 300.0, 1.0),
            stop_timeout=_num(item.get("stop_timeout_seconds"), f"backend {name}.stop_timeout_seconds", 60.0, 1.0),
        )

    models: Dict[str, ModelEntry] = {}
    aliases: Dict[str, str] = {}
    rm = raw.get("models")
    if not isinstance(rm, dict) or not rm:
        raise ConfigError("config needs a non-empty models object")
    for name, item in rm.items():
        if not isinstance(item, dict):
            raise ConfigError(f"model {name} must be an object")
        backend = item.get("backend")
        if backend not in backends:
            raise ConfigError(f"model {name}: unknown backend {backend!r}")
        upstream = item.get("upstream_model", name)
        if not isinstance(upstream, str) or not upstream:
            raise ConfigError(f"model {name}: invalid upstream_model")
        al = item.get("aliases", [])
        if not isinstance(al, list) or not all(isinstance(x, str) and x for x in al):
            raise ConfigError(f"model {name}: aliases must be a list of strings")
        ctx = item.get("context_length")
        if ctx is not None and (not isinstance(ctx, int) or ctx <= 0):
            raise ConfigError(f"model {name}: invalid context_length")
        caps = item.get("capabilities", [])
        if not isinstance(caps, list) or not all(isinstance(x, str) for x in caps):
            raise ConfigError(f"model {name}: capabilities must be a list of strings")
        entry = ModelEntry(name, backend, upstream, al, ctx, caps)
        models[name] = entry
        for alias in [name, *al]:
            if alias in aliases and aliases[alias] != name:
                raise ConfigError(f"alias {alias!r} is used by more than one model")
            aliases[alias] = name

    default = raw.get("default_model", next(iter(models)))
    if default not in aliases:
        raise ConfigError(f"default_model {default!r} is not a model or alias")
    auto_swap = raw.get("auto_swap", False)
    if not isinstance(auto_swap, bool):
        raise ConfigError("auto_swap must be true or false")
    if auto_swap:
        for b in backends.values():
            if not b.service:
                raise ConfigError(f"auto_swap needs a service for backend {b.name}")

    return RouterConfig(
        host=str(raw.get("host", "0.0.0.0")),
        port=int(raw.get("port", 8088)),
        api_key=str(raw.get("api_key", "") or ""),
        auto_swap=auto_swap,
        request_timeout=_num(raw.get("request_timeout_seconds"), "request_timeout_seconds", 3600.0, 1.0),
        health_timeout=_num(raw.get("health_timeout_seconds"), "health_timeout_seconds", 2.0, 0.1),
        poll_seconds=_num(raw.get("poll_seconds"), "poll_seconds", 0.5, 0.05),
        registry=Registry(backends, models, aliases, aliases[default]),
        config_path=path,
    )


def check_health(backend: Backend, timeout: float) -> bool:
    conn = None
    try:
        conn = http.client.HTTPConnection(backend.host, backend.port, timeout=timeout)
        conn.request("GET", backend.path(backend.health_path), headers={"Connection": "close"})
        resp = conn.getresponse()
        resp.read()
        return 200 <= resp.status < 300
    except Exception:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class SystemdController:
    """The only place that mutates services. Never called with auto_swap off."""

    def _run(self, *args: str, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["systemctl", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )

    def is_active(self, unit: str) -> bool:
        try:
            return self._run("is-active", "--quiet", unit, timeout=10).returncode == 0
        except Exception:
            return False

    def start(self, unit: str, timeout: float) -> None:
        p = self._run("start", unit, timeout=timeout + 30)
        if p.returncode != 0:
            raise RuntimeError(f"systemctl start {unit} failed: {p.stderr.strip() or p.stdout.strip()}")

    def stop(self, unit: str, timeout: float) -> None:
        p = self._run("stop", unit, timeout=timeout + 10)
        if p.returncode != 0:
            raise RuntimeError(f"systemctl stop {unit} failed: {p.stderr.strip() or p.stdout.strip()}")


@dataclasses.dataclass
class Ticket:
    entry: ModelEntry
    state: str = "waiting"  # waiting | admitted | failed
    error: Optional[str] = None


class Lease:
    def __init__(self, manager: "ModelManager", entry: ModelEntry, ticket: Optional[Ticket]):
        self.manager = manager
        self.entry = entry
        self.ticket = ticket
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self.manager._release(self)


class ModelManager:
    """Admission control and optional service swap for the registered backends.

    ``auto_swap=False``: the router is a pure proxy. A request is served only
    when its backend's health endpoint answers; no service is stopped or
    started. ``auto_swap=True``: requests are queued while a switch runs, a
    switch waits for in-flight requests of the current model to drain, and a
    failed target start restores the previous model when possible. There is no
    idle timer: nothing is unloaded unless another model is requested.
    """

    def __init__(self, config: RouterConfig, controller: Optional[SystemdController] = None,
                 health_checker=None, log: logging.Logger = LOG):
        self.config = config
        self.registry = config.registry
        self.controller = controller if controller is not None else SystemdController()
        self._health = health_checker or (lambda b: check_health(b, config.health_timeout))
        self.log = log
        self._cv = threading.Condition()
        self._queue: Deque[Ticket] = collections.deque()
        self._inflight = 0
        self._switching = False
        self._closed = False
        self._active: Optional[str] = None
        self._worker: Optional[threading.Thread] = None
        self._probe_initial()
        if config.auto_swap:
            self._worker = threading.Thread(target=self._worker_loop, name="neo-router-swap", daemon=True)
            self._worker.start()

    def _probe_initial(self) -> None:
        ready = [name for name, backend in self.registry.backends.items() if self._health(backend)]
        if len(ready) == 1:
            self._active = ready[0]
        elif len(ready) > 1:
            self.log.warning("several backends are healthy at startup: %s; keeping %s as active",
                             ",".join(ready), self.config.default_model)
            # Prefer the configured default model when it is one of the ready backends.
            default_backend = self.registry.resolve(None).backend
            self._active = default_backend if default_backend in ready else ready[0]
        else:
            self._active = None

    def _backend(self, name: str) -> Backend:
        return self.registry.backends[name]

    def _wait_ready(self, backend: Backend, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            if self._closed:
                return False
            if self._health(backend):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self.config.poll_seconds)

    def _wait_absent(self, backend: Backend, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            if not self._health(backend):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self.config.poll_seconds)

    def _switch(self, old: Optional[str], target: str) -> Tuple[bool, Optional[str], Optional[str]]:
        target_backend = self._backend(target)
        old_backend = self._backend(old) if old else None
        try:
            if old and old != target:
                old_unit = old_backend.service  # type: ignore[union-attr]
                if self.controller.is_active(old_unit):
                    self.controller.stop(old_unit, old_backend.stop_timeout)  # type: ignore[union-attr]
                if not self._wait_absent(old_backend, old_backend.stop_timeout):  # type: ignore[arg-type]
                    raise RuntimeError(f"backend {old} still answers after stop")
            target_unit = target_backend.service
            if target_unit and not self.controller.is_active(target_unit):
                self.controller.start(target_unit, target_backend.start_timeout)
            if not self._wait_ready(target_backend, target_backend.start_timeout):
                raise RuntimeError(f"backend {target} did not become ready")
            self.log.info("switched model backend %s -> %s", old or "-", target)
            return True, None, target
        except Exception as exc:
            err = str(exc)
            self.log.error("switch to %s failed: %s", target, err)
            # Best effort: stop a target we may have started, then restore the old model.
            try:
                tunit = target_backend.service
                if tunit and self.controller.is_active(tunit):
                    self.controller.stop(tunit, target_backend.stop_timeout)
            except Exception as cleanup:
                self.log.error("cleanup of failed target %s failed: %s", target, cleanup)
            restored: Optional[str] = None
            if old and old != target and old_backend is not None:
                try:
                    ounit = old_backend.service
                    if ounit and not self.controller.is_active(ounit):
                        self.controller.start(ounit, old_backend.start_timeout)
                    if self._wait_ready(old_backend, old_backend.start_timeout):
                        restored = old
                except Exception as restore:
                    self.log.error("restore of %s failed: %s", old, restore)
            return False, err, restored

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while True:
                    if self._closed:
                        return
                    while self._queue and self._queue[0].state == "failed":
                        self._queue.popleft()
                    if not self._queue:
                        self._cv.wait()
                        continue
                    if self._switching:
                        self._cv.wait()
                        continue
                    head = self._queue[0]
                    if self._active == head.entry.backend:
                        while self._queue and self._queue[0].entry.backend == head.entry.backend:
                            ticket = self._queue.popleft()
                            if ticket.state != "waiting":
                                continue
                            ticket.state = "admitted"
                            self._inflight += 1
                            self._cv.notify_all()
                        continue
                    if self._inflight > 0:
                        self._cv.wait()
                        continue
                    self._switching = True
                    old = self._active
                    target = head.entry.backend
                    break
            ok, err, restored = self._switch(old, target)
            with self._cv:
                self._switching = False
                if ok:
                    self._active = target
                else:
                    self._active = restored
                    for ticket in self._queue:
                        if ticket.entry.backend == target and ticket.state == "waiting":
                            ticket.state = "failed"
                            ticket.error = err
                self._cv.notify_all()

    def acquire(self, entry: ModelEntry) -> Lease:
        backend = entry.backend
        if not self.config.auto_swap:
            if not self._health(self.registry.backends[backend]):
                raise BackendUnavailable(
                    f"backend {backend!r} is not running. With auto_swap disabled, "
                    f"start its service first (muse-on.sh / neo-server.service)."
                )
            with self._cv:
                self._inflight += 1
                self._active = backend
            return Lease(self, entry, None)

        ticket = Ticket(entry)
        with self._cv:
            if self._closed:
                raise RouterClosed("router is shutting down")
            # Fast path: no pending switch, the requested model is already active and
            # nobody is waiting for a different model. Concurrent requests to the
            # same active model stay concurrent.
            if (not self._switching and self._active == backend and not self._queue):
                self._inflight += 1
                return Lease(self, entry, None)
            self._queue.append(ticket)
            self._cv.notify_all()
            while ticket.state == "waiting":
                if self._closed:
                    raise RouterClosed("router is shutting down")
                self._cv.wait()
            if ticket.state == "failed":
                raise BackendUnavailable(ticket.error or f"backend {backend!r} could not start")
            return Lease(self, entry, ticket)

    def _release(self, lease: Lease) -> None:
        with self._cv:
            self._inflight = max(0, self._inflight - 1)
            self._cv.notify_all()

    def health(self, backend: str) -> bool:
        return self._health(self.registry.backends[backend])

    def status(self) -> Dict[str, Any]:
        with self._cv:
            return {
                "auto_swap": self.config.auto_swap,
                "active": self._active,
                "inflight": self._inflight,
                "switching": self._switching,
                "queue": [t.entry.id for t in self._queue if t.state == "waiting"],
            }

    def shutdown(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=8.0)


class RouterState:
    def __init__(self, config: RouterConfig, manager: Optional[ModelManager] = None):
        self.config = config
        self.manager = manager if manager is not None else ModelManager(config)

    def models(self) -> List[Dict[str, Any]]:
        status = self.manager.status()
        ready: Dict[str, bool] = {}
        for name, backend in self.config.registry.backends.items():
            ready[name] = self.manager.health(name)
        out = []
        for entry in self.config.registry.models.values():
            out.append({
                "id": entry.id,
                "object": "model",
                "created": 0,
                "owned_by": "neo-router",
                "status": "ready" if ready.get(entry.backend) else "unloaded",
                "context_length": entry.context_length,
                "capabilities": entry.capabilities,
            })
        return out

    def health(self) -> Dict[str, Any]:
        status = self.manager.status()
        backends = {}
        for name, backend in self.config.registry.backends.items():
            backends[name] = {
                "ready": self.manager.health(name),
                "service": backend.service,
                "base_url": backend.base_url,
            }
        return {
            "status": "ok",
            "router": "neo-router",
            "auto_swap": status["auto_swap"],
            "active": status["active"],
            "backends": backends,
        }


class RouterHandler(http.server.BaseHTTPRequestHandler):
    server_version = "NeoRouter/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)

    @property
    def state(self) -> RouterState:
        return self.server.state  # type: ignore[attr-defined]

    def _authorized(self) -> bool:
        key = self.state.config.api_key
        if not key:
            return True
        return self.headers.get("Authorization", "") == "Bearer " + key

    def _json(self, status: int, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str, err_type: str = "invalid_request_error",
               code: Optional[str] = None) -> None:
        error: Dict[str, Any] = {"message": message, "type": err_type}
        if code:
            error["code"] = code
        self._json(status, {"error": error})

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health" or path == "/v1/health":
            self._json(200, self.state.health())
            return
        if not self._authorized():
            self._error(401, "invalid API key")
            return
        if path in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": self.state.models()})
            return
        if path == "/stats":
            self._json(200, self.state.manager.status())
            return
        self._error(404, "not found", code="not_found")

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        upstream_path = UPSTREAM_PATHS.get(path)
        if upstream_path is None:
            self._error(404, "not found", code="not_found")
            return
        if not self._authorized():
            self._error(401, "invalid API key")
            return

        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self._error(400, "bad Content-Length")
            return
        try:
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._error(400, f"bad JSON body: {exc}")
            return
        if not isinstance(body, dict):
            self._error(400, "JSON body must be an object")
            return

        try:
            entry = self.state.config.registry.resolve(body.get("model"))
        except UnknownModel as exc:
            self._error(404, str(exc), code="model_not_found")
            return

        try:
            lease = self.state.manager.acquire(entry)
        except BackendUnavailable as exc:
            self._error(503, str(exc), err_type="server_error", code="model_not_loaded")
            return
        except RouterClosed:
            self._error(503, "router is shutting down", err_type="server_error")
            return

        try:
            payload = dict(body)
            payload["model"] = entry.upstream_model
            stream = bool(payload.get("stream", False))
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._forward(entry, upstream_path, encoded, stream, body.get("model"))
        except (BrokenPipeError, ConnectionResetError):
            LOG.info("client disconnected during %s", entry.id)
        except Exception as exc:
            LOG.exception("upstream request failed")
            try:
                self._error(502, f"upstream {entry.backend} failed: {exc}", err_type="server_error")
            except Exception:
                pass
        finally:
            lease.release()

    def _forward(self, entry: ModelEntry, upstream_path: str, body: bytes,
                 stream_requested: bool, original_model: Any) -> None:
        backend = self.state.config.registry.backends[entry.backend]
        conn = http.client.HTTPConnection(backend.host, backend.port,
                                          timeout=self.state.config.request_timeout)
        try:
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if stream_requested else "application/json",
                "Connection": "close",
            }
            conn.request("POST", backend.path(upstream_path), body=body, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            ctype = resp.getheader("Content-Type", "application/json")
            is_sse = stream_requested and status == 200 and ctype.lower().startswith("text/event-stream")
            if is_sse:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                reader = getattr(resp, "read1", resp.read)
                try:
                    while True:
                        chunk = reader(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                finally:
                    resp.close()
                return
            data = resp.read()
            resp.close()
            if status == 200 and not stream_requested:
                try:
                    obj = json.loads(data.decode("utf-8"))
                    if isinstance(obj, dict) and "model" in obj and original_model:
                        obj["model"] = original_model
                        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                except Exception:
                    pass
            self.send_response(status)
            if ctype:
                self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        finally:
            conn.close()


class RouterHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, state: RouterState):
        self.state = state
        super().__init__(addr, RouterHandler)


def create_http_server(config: RouterConfig, manager: Optional[ModelManager] = None,
                       host: Optional[str] = None, port: Optional[int] = None) -> RouterHTTPServer:
    state = RouterState(config, manager)
    return RouterHTTPServer((host if host is not None else config.host,
                             port if port is not None else config.port), state)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Project Neo multi-model router (Qwen4 + Muse)")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "router_models.json"))
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--auto-swap", dest="auto_swap", action="store_true", default=None)
    ap.add_argument("--no-auto-swap", dest="auto_swap", action="store_false")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config)
        if args.host is not None:
            cfg.host = args.host
        if args.port is not None:
            cfg.port = args.port
        if args.api_key is not None:
            cfg.api_key = args.api_key
        if args.auto_swap is not None:
            cfg.auto_swap = bool(args.auto_swap)
            if cfg.auto_swap:
                for b in cfg.registry.backends.values():
                    if not b.service:
                        raise ConfigError(f"auto_swap needs a service for backend {b.name}")
        if cfg.auto_swap:
            LOG.warning("auto_swap is on: requests to another model stop/start services from this router")
        httpd = create_http_server(cfg)
    except Exception as exc:
        LOG.error("startup failed: %s", exc)
        return 1

    stop = threading.Event()

    def _signal(signum, _frame):
        LOG.info("signal %s: shutting down", signum)
        stop.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _signal)
    signal.signal(signal.SIGINT, _signal)
    LOG.info("listening on %s:%d (models: %s; auto_swap=%s)", cfg.host, cfg.port,
             ", ".join(cfg.registry.models), cfg.auto_swap)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        httpd.state.manager.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
