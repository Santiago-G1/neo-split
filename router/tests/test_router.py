#!/usr/bin/env python3
"""Unit/integration tests for the Project Neo multi-model router.

No GPU, no production service and no systemctl are touched: HTTP upstreams are
in-process fakes and service swaps use a fake controller.
"""
from __future__ import annotations

import http.client
import http.server
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import neo_router as nr  # noqa: E402


class FakeUpstream:
    def __init__(self, name: str):
        self.name = name
        self.up = True
        self.last_payload: Optional[Dict[str, Any]] = None
        self.requests = 0
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, fmt, *args):
                pass

            def _json(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    self._json(200 if fake.up else 503, {"ok": fake.up})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(n)
                try:
                    req = json.loads(raw)
                except Exception:
                    self._json(400, {"error": "bad json"})
                    return
                fake.requests += 1
                fake.last_payload = req
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for piece in ("one", "two"):
                        event = {"id": "x", "object": "chat.completion.chunk",
                                 "choices": [{"index": 0, "delta": {"content": f"{fake.name}:{piece}"},
                                              "finish_reason": None}]}
                        self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self._json(200, {
                    "id": "x", "object": "chat.completion", "created": 0,
                    "model": req.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                         "content": "ok-" + fake.name},
                                 "finish_reason": "stop"}],
                })

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.httpd.server_address[1]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class FakeController:
    def __init__(self, active=()):
        self.active = set(active)
        self.calls = []
        self.fail_start = set()
        self.lock = threading.Lock()

    def is_active(self, unit):
        with self.lock:
            return unit in self.active

    def start(self, unit, timeout):
        with self.lock:
            self.calls.append(("start", unit))
            if unit in self.fail_start:
                raise RuntimeError("start failed for " + unit)
            self.active.add(unit)

    def stop(self, unit, timeout):
        with self.lock:
            self.calls.append(("stop", unit))
            self.active.discard(unit)


def build_config(qwen_port, muse_port, auto_swap=False, api_key=""):
    bq = nr.Backend("qwen4", f"http://127.0.0.1:{qwen_port}", "/health", "neo-server", 2.0, 2.0)
    bm = nr.Backend("muse", f"http://127.0.0.1:{muse_port}", "/health", "muse-server", 2.0, 2.0)
    reg = nr.Registry(
        backends={"qwen4": bq, "muse": bm},
        models={
            "qwen4": nr.ModelEntry("qwen4", "qwen4", "qwen4-35b-a3b",
                                   ["qwen4", "qwen4-35b-a3b", "Qwen4-Test"], 491520,
                                   ["text", "vision", "tools"]),
            "museglimmer": nr.ModelEntry("museglimmer", "muse", "Muse-Glimmer-1.5-30B",
                                         ["museglimmer", "Muse-Glimmer-1.5-30B", "Muse-Test"], 262144,
                                         ["text", "tools"]),
        },
        aliases={"qwen4": "qwen4", "qwen4-35b-a3b": "qwen4", "Qwen4-Test": "qwen4",
                 "museglimmer": "museglimmer", "Muse-Glimmer-1.5-30B": "museglimmer",
                 "Muse-Test": "museglimmer"},
        default_model="qwen4",
    )
    return nr.RouterConfig("127.0.0.1", 0, api_key, auto_swap, 30.0, 1.0, 0.05, reg)


def http_request(port, method, path, body=None, headers=None, timeout=10.0):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = {"Accept": "application/json"}
    if headers:
        h.update(headers)
    if body is not None:
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body)
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    status, ctype = r.status, r.getheader("Content-Type", "")
    c.close()
    return status, ctype, data


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.q = FakeUpstream("qwen4")
        self.m = FakeUpstream("muse")
        self.addCleanup(self.q.close)
        self.addCleanup(self.m.close)
        self.httpd = None
        self.state = None

    def start_router(self, cfg):
        self.httpd = nr.create_http_server(cfg, port=0)
        self.state = self.httpd.state
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_router)
        return self.httpd.server_address[1]

    def stop_router(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.state.manager.shutdown()
            self.httpd = None

    def test_checked_in_config_loads(self):
        cfg = nr.load_config(str(ROOT / "router_models.json"))
        self.assertEqual(cfg.default_model, "qwen4")
        self.assertFalse(cfg.auto_swap)
        self.assertIn("qwen4", cfg.registry.models)
        self.assertIn("museglimmer", cfg.registry.models)
        self.assertEqual(cfg.registry.resolve("Muse-Glimmer-1.5-30B").id, "museglimmer")
        self.assertEqual(cfg.registry.resolve("local/Muse-Glimmer-1.5-30B").id, "museglimmer")
        self.assertEqual(cfg.registry.resolve("local/Qwen4-35B-A3B-Uncensored-IQ4_XS").id, "qwen4")
        self.assertEqual(cfg.registry.resolve("Qwen4-35B-A3B-UD-IQ4_XS").id, "qwen4")

    def test_models_health_and_routing(self):
        port = self.start_router(build_config(self.q.port, self.m.port))
        st, ct, data = http_request(port, "GET", "/v1/models")
        self.assertEqual(st, 200)
        models = json.loads(data)["data"]
        self.assertEqual({x["id"] for x in models}, {"qwen4", "museglimmer"})
        self.assertTrue(all(x["status"] == "ready" for x in models))
        st, _, data = http_request(port, "GET", "/health")
        self.assertEqual(st, 200)
        h = json.loads(data)
        self.assertTrue(h["backends"]["qwen4"]["ready"])
        self.assertTrue(h["backends"]["muse"]["ready"])

        st, _, data = http_request(port, "POST", "/v1/chat/completions",
                                   {"model": "Qwen4-Test", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 200)
        r = json.loads(data)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok-qwen4")
        self.assertEqual(r["model"], "Qwen4-Test")
        self.assertEqual(self.q.last_payload["model"], "qwen4-35b-a3b")
        self.assertEqual(self.m.requests, 0)

        st, _, data = http_request(port, "POST", "/v1/chat/completions",
                                   {"model": "Muse-Glimmer-1.5-30B",
                                    "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 200)
        r = json.loads(data)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok-muse")
        self.assertEqual(r["model"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(self.m.last_payload["model"], "Muse-Glimmer-1.5-30B")

        st, _, data = http_request(port, "POST", "/v1/chat/completions",
                                   {"model": "nope", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 404)
        self.assertEqual(json.loads(data)["error"]["code"], "model_not_found")

        self.m.up = False
        st, _, data = http_request(port, "POST", "/v1/chat/completions",
                                   {"model": "museglimmer",
                                    "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 503)
        self.assertEqual(json.loads(data)["error"]["code"], "model_not_loaded")

    def test_streaming_forwarding(self):
        port = self.start_router(build_config(self.q.port, self.m.port))
        st, ct, data = http_request(port, "POST", "/v1/chat/completions",
                                    {"model": "qwen4", "stream": True,
                                     "messages": [{"role": "user", "content": "hi"}]},
                                    {"Accept": "text/event-stream"})
        self.assertEqual(st, 200)
        self.assertTrue(ct.startswith("text/event-stream"))
        text = data.decode()
        self.assertIn("qwen4:one", text)
        self.assertIn("qwen4:two", text)
        self.assertIn("[DONE]", text)
        self.assertEqual(self.q.last_payload["model"], "qwen4-35b-a3b")
        self.assertTrue(self.q.last_payload["stream"])

    def test_auth(self):
        port = self.start_router(build_config(self.q.port, self.m.port, api_key="secret"))
        st, _, _ = http_request(port, "GET", "/v1/models")
        self.assertEqual(st, 401)
        st, _, _ = http_request(port, "GET", "/v1/models", headers={"Authorization": "Bearer secret"})
        self.assertEqual(st, 200)
        st, _, _ = http_request(port, "GET", "/health")
        self.assertEqual(st, 200)

    def test_manual_mode_never_calls_service_controller(self):
        ctl = FakeController({"neo-server"})
        cfg = build_config(self.q.port, self.m.port, auto_swap=False)
        mgr = nr.ModelManager(cfg, controller=ctl,
                              health_checker=lambda b: b.service in ctl.active)
        try:
            lease = mgr.acquire(cfg.registry.resolve("qwen4"))
            lease.release()
            self.assertEqual(ctl.calls, [])
            with self.assertRaises(nr.BackendUnavailable):
                mgr.acquire(cfg.registry.resolve("museglimmer"))
            self.assertEqual(ctl.calls, [])
        finally:
            mgr.shutdown()

    def test_auto_swap_waits_for_inflight_and_switches(self):
        ctl = FakeController({"neo-server"})
        cfg = build_config(self.q.port, self.m.port, auto_swap=True)
        mgr = nr.ModelManager(cfg, controller=ctl,
                              health_checker=lambda b: b.service in ctl.active)
        self.addCleanup(mgr.shutdown)
        q = cfg.registry.resolve("qwen4")
        m = cfg.registry.resolve("museglimmer")
        lease_q = mgr.acquire(q)
        result = {}

        def get_muse():
            try:
                result["lease"] = mgr.acquire(m)
            except Exception as exc:  # noqa: BLE001
                result["error"] = exc

        t = threading.Thread(target=get_muse, daemon=True)
        t.start()
        time.sleep(0.15)
        self.assertNotIn("lease", result)
        self.assertNotIn("error", result)
        lease_q.release()
        t.join(3)
        self.assertFalse(t.is_alive())
        self.assertNotIn("error", result)
        self.assertEqual(mgr.status()["active"], "muse")
        self.assertEqual(ctl.calls[:2], [("stop", "neo-server"), ("start", "muse-server")])
        result["lease"].release()
        self.assertEqual(ctl.calls, [("stop", "neo-server"), ("start", "muse-server")])

    def test_auto_swap_queue_is_fifo_and_switches_back(self):
        ctl = FakeController({"neo-server"})
        cfg = build_config(self.q.port, self.m.port, auto_swap=True)
        mgr = nr.ModelManager(cfg, controller=ctl,
                              health_checker=lambda b: b.service in ctl.active)
        self.addCleanup(mgr.shutdown)
        q = cfg.registry.resolve("qwen4")
        m = cfg.registry.resolve("museglimmer")
        lease_q1 = mgr.acquire(q)
        results = {}

        def acquire(name, entry):
            try:
                results[name] = ("ok", mgr.acquire(entry))
            except Exception as exc:  # noqa: BLE001
                results[name] = ("err", exc)

        t_muse = threading.Thread(target=acquire, args=("muse", m), daemon=True)
        t_muse.start()
        for _ in range(100):
            if "museglimmer" in mgr.status()["queue"]:
                break
            time.sleep(0.01)
        t_q2 = threading.Thread(target=acquire, args=("q2", q), daemon=True)
        t_q2.start()
        time.sleep(0.15)
        self.assertNotIn("muse", results)
        lease_q1.release()
        t_muse.join(3)
        self.assertFalse(t_muse.is_alive())
        self.assertEqual(results["muse"][0], "ok")
        self.assertNotIn("q2", results)
        results["muse"][1].release()
        t_q2.join(3)
        self.assertFalse(t_q2.is_alive())
        self.assertEqual(results["q2"][0], "ok")
        self.assertEqual(mgr.status()["active"], "qwen4")
        self.assertEqual(ctl.calls, [
            ("stop", "neo-server"), ("start", "muse-server"),
            ("stop", "muse-server"), ("start", "neo-server"),
        ])
        results["q2"][1].release()

    def test_auto_swap_failed_target_restores_previous(self):
        ctl = FakeController({"neo-server"})
        ctl.fail_start.add("muse-server")
        cfg = build_config(self.q.port, self.m.port, auto_swap=True)
        mgr = nr.ModelManager(cfg, controller=ctl,
                              health_checker=lambda b: b.service in ctl.active)
        self.addCleanup(mgr.shutdown)
        m = cfg.registry.resolve("museglimmer")
        q = cfg.registry.resolve("qwen4")
        with self.assertRaises(nr.BackendUnavailable):
            mgr.acquire(m)
        self.assertEqual(mgr.status()["active"], "qwen4")
        lease = mgr.acquire(q)
        lease.release()
        self.assertEqual(ctl.calls, [
            ("stop", "neo-server"), ("start", "muse-server"),
            ("start", "neo-server"),
        ])

    def test_auto_swap_does_not_unload_on_idle(self):
        ctl = FakeController({"neo-server"})
        cfg = build_config(self.q.port, self.m.port, auto_swap=True)
        mgr = nr.ModelManager(cfg, controller=ctl,
                              health_checker=lambda b: b.service in ctl.active)
        self.addCleanup(mgr.shutdown)
        lease = mgr.acquire(cfg.registry.resolve("qwen4"))
        lease.release()
        time.sleep(0.2)
        self.assertEqual(ctl.calls, [])
        self.assertEqual(mgr.status()["active"], "qwen4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
