#!/usr/bin/env python3
"""OpenAI-compatible chat-completions front-end for the Project-Muse engine.

The C++ engine handles generation (persistent `muse_probe serve` process); this
module owns tokenization/chat-template rendering, output parsing and the HTTP API.
"""
from __future__ import annotations

import argparse
import codecs
import copy
import json
import logging
import math
import re
import secrets
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import jinja2

LOG = logging.getLogger("muse_http")
DRAFT_WINDOW = 2048
DRAFT_SUFFIX = DRAFT_WINDOW + 16


# ---------------------------------------------------------------------------
# Tokenizer helper (llama.cpp vocabulary API; model weights are not loaded)
# ---------------------------------------------------------------------------
class MuseTokenizer:
    def __init__(self, tok_bin: str, model: str, cache_path: Path | None):
        self.tok_bin = tok_bin
        self.model = model
        self.cache_path = cache_path or Path(tok_bin).with_name("vocab_pieces.bin")
        self.pieces: list[bytes] = []
        info = self._run_text(["info"])
        vals: dict[str, str] = {}
        for line in info.splitlines():
            if line.startswith("bos="):
                for item in line.split():
                    if "=" in item:
                        k, v = item.split("=", 1)
                        vals[k] = v
        self.ids = {k: int(v) for k, v in vals.items() if k in {"bos", "eos", "eot", "eom", "start", "message", "n_vocab"}}
        self._load_vocab_cache()

    def _run_text(self, args: list[str]) -> str:
        p = subprocess.run([self.tok_bin, self.model, *args], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, check=False)
        if p.returncode != 0:
            raise RuntimeError(f"muse_tok {args[0]} failed with rc={p.returncode}")
        return p.stdout.decode("utf-8", "replace")

    def template(self) -> str:
        p = subprocess.run([self.tok_bin, self.model, "template"], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, check=False)
        if p.returncode != 0:
            raise RuntimeError(f"muse_tok template failed with rc={p.returncode}")
        return p.stdout.decode("utf-8", "replace")

    def _load_vocab_cache(self) -> None:
        need = not self.cache_path.exists() or self.cache_path.stat().st_size == 0
        if need:
            LOG.info("building token piece cache at %s", self.cache_path)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                p = subprocess.run([self.tok_bin, self.model, "vocab"], stdout=f,
                                   stderr=subprocess.DEVNULL, check=False)
            if p.returncode != 0:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"muse_tok vocab failed with rc={p.returncode}")
            tmp.replace(self.cache_path)
        pieces: list[bytes] = []
        with open(self.cache_path, "rb") as f:
            n = self.ids.get("n_vocab", 0)
            for _ in range(n):
                hdr = f.read(4)
                if len(hdr) != 4:
                    break
                ln = int.from_bytes(hdr, "little")
                pieces.append(f.read(ln))
        self.pieces = pieces
        if len(pieces) != self.ids.get("n_vocab"):
            raise RuntimeError(f"vocab cache has {len(pieces)} entries, expected {self.ids.get('n_vocab')}")
        self.bos_text = pieces[self.ids["bos"]].decode("utf-8", "replace")

    def tokenize(self, text: str) -> list[int]:
        # The chat template starts with bos_token; parse special tokens, don't add BOS twice.
        p = subprocess.run([self.tok_bin, self.model, "tokenize", "0", "1"],
                           input=text.encode("utf-8"), stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, check=False)
        if p.returncode != 0:
            raise RuntimeError(f"muse_tok tokenize failed with rc={p.returncode}")
        return [int(x) for x in p.stdout.split()]

    def detokenize(self, ids: list[int]) -> bytes:
        return b"".join(self.pieces[i] for i in ids if 0 <= i < len(self.pieces))


# ---------------------------------------------------------------------------
# Persistent C++ engine client
# ---------------------------------------------------------------------------
class EngineClient:
    def __init__(self, binary: str, model: str, drafter: str, max_ctx: int,
                 max_chunk: int, n_draft: int):
        self.binary = binary
        self.model = model
        self.drafter = drafter
        self.max_ctx = max_ctx
        self.max_chunk = max_chunk
        self.n_draft = n_draft
        self.proc: subprocess.Popen[str] | None = None
        self.vocab = 0
        self.ready = False

    def start(self) -> None:
        cmd = [self.binary, "serve", self.model, self.drafter, str(self.max_ctx),
               str(self.max_chunk), str(self.n_draft)]
        LOG.info("starting engine: %s", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, text=True, bufsize=1)
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("engine exited before READY")
            if line.startswith("READY "):
                for item in line.split():
                    if item.startswith("vocab="):
                        self.vocab = int(item.split("=", 1)[1])
                self.ready = True
                LOG.info("engine ready: %s", line.strip())
                return
            if line.startswith("ERROR "):
                raise RuntimeError(line.strip())
            LOG.info("engine: %s", line.strip())

    def snap(self, prefix_ids: list[int]) -> None:
        if not self.proc or not self.ready or self.proc.poll() is not None:
            raise RuntimeError("engine is not running")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = ["SNAP", str(len(prefix_ids))] + [str(x) for x in prefix_ids]
        self.proc.stdin.write(" ".join(req) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self.ready = False
                raise RuntimeError("engine process exited during snap")
            line = line.rstrip("\n")
            if line.startswith("SNAP OK"):
                return
            if line.startswith("ERROR "):
                raise RuntimeError(line[6:])

    def generate(self, prompt_ids: list[int], max_new: int, stops: list[int],
                 on_token=None, sampler: dict | None = None,
                 snap_ids: list[int] | None = None):
        if not self.proc or not self.ready or self.proc.poll() is not None:
            raise RuntimeError("engine is not running")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if snap_ids:
            self.snap(snap_ids)
        if sampler is None:
            req = ["GEN", str(len(prompt_ids)), str(max_new), str(len(stops))]
        else:
            req = [
                "GEN2", str(len(prompt_ids)), str(max_new), str(len(stops)),
                str(int(sampler["seed"]) & 0xFFFFFFFFFFFFFFFF),
                repr(float(sampler["temperature"])), repr(float(sampler["top_p"])),
                str(int(sampler["top_k"])),
            ]
        req += [str(x) for x in stops]
        req += [str(x) for x in prompt_ids]
        self.proc.stdin.write(" ".join(req) + "\n")
        self.proc.stdin.flush()
        out_ids: list[int] = []
        meta = {}
        callback_error: Exception | None = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self.ready = False
                raise RuntimeError("engine process exited during generation")
            line = line.rstrip("\n")
            if line.startswith("BEGIN"):
                continue
            if line.startswith("TOK "):
                tid = int(line[4:].strip())
                out_ids.append(tid)
                if on_token is not None and callback_error is None:
                    try:
                        on_token(tid)
                    except Exception as e:
                        # Keep draining the engine so its request protocol and KV state
                        # stay consistent, then surface the callback error to the caller.
                        callback_error = e
                continue
            if line.startswith("END "):
                parts = line.split()
                meta = {"reason": parts[1] if len(parts) > 1 else "stop"}
                break
            if line.startswith("ERROR "):
                raise RuntimeError(line[6:])
            # ignore unexpected progress lines
        if callback_error is not None:
            raise callback_error
        return out_ids, meta


# ---------------------------------------------------------------------------
# Prompt rendering and response parsing
# ---------------------------------------------------------------------------
class ChatFrontend:
    def __init__(self, tokenizer: MuseTokenizer, reasoning_effort: str = "high"):
        self.tok = tokenizer
        self.reasoning_effort = reasoning_effort
        src = self.tok.template()
        src = src.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
        env.globals["raise_exception"] = self._raise
        env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
        self.template = env.from_string(src)
        self.control = {self.tok.ids["start"], self.tok.ids["message"],
                        self.tok.ids["eom"], self.tok.ids["eot"], self.tok.ids["eos"]}

    @staticmethod
    def _raise(msg: Any) -> None:
        raise ValueError(str(msg))

    def _normalize_messages(self, messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            msg = copy.deepcopy(m)
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in {
                        "image", "image_url", "input_image", "video", "video_url", "input_video",
                    }:
                        raise ValueError("Project-Muse server is text-only")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        args = {}
                    else:
                        try:
                            args = json.loads(s)
                        except Exception as e:
                            raise ValueError("invalid tool_call arguments JSON") from e
                if not isinstance(args, dict):
                    raise ValueError("tool_call arguments must be a JSON object")
                fn["arguments"] = args
                tc["function"] = fn
            out.append(msg)
        return out

    def render(self, messages: list[dict], tools: list[dict] | None,
               tool_choice: Any = None, response_format: Any = None,
               reasoning_effort: str | None = None,
               add_generation_prompt: bool = True) -> str:
        msgs = self._normalize_messages(messages)
        ts = tools
        if tool_choice == "none":
            ts = None
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            name = (tool_choice.get("function") or {}).get("name")
            if name and tools:
                ts = [t for t in tools if (t.get("function") or {}).get("name") == name]
        effort = reasoning_effort or self.reasoning_effort
        if effort not in ("low", "medium", "high", "xhigh"):
            effort = "high"
        ctx = {
            "messages": msgs,
            "tools": ts,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": self.tok.bos_text,
            "reasoning_effort": effort,
            "cutoff_date": "2026-02-28",
            "current_date": datetime.now().strftime("%Y-%m-%d"),
        }
        if response_format is not None:
            ctx["response_format"] = response_format
        return self.template.render(**ctx)

    def _tool_schema(self, tools: list[dict] | None, name: str) -> dict | None:
        if not tools:
            return None
        for t in tools:
            fn = t.get("function")
            if not fn:
                continue
            if fn.get("name") == name:
                return fn
        # tolerate a namespace prefix emitted by the model
        for t in tools:
            fn = t.get("function")
            if fn and str(fn.get("name", "")).split(".")[-1] == name.split(".")[-1]:
                return fn
        return None

    @staticmethod
    def _coerce_value(value: str, schema: dict | None) -> Any:
        if schema is None:
            if value[:1] in "{[" or value in ("true", "false", "null"):
                try:
                    return json.loads(value)
                except Exception:
                    return value
            return value
        t = schema.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), None)
        if t == "string":
            return value
        if t in ("integer", "number", "boolean", "object", "array", "null"):
            try:
                return json.loads(value)
            except Exception:
                return value
        return value

    def parse_atem_tool_calls(self, text: str, recipient: str,
                              tools: list[dict] | None) -> list[dict]:
        calls = []
        invoke_re = re.compile(r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>', re.S)
        param_re = re.compile(r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>', re.S)
        for inv in invoke_re.finditer(text):
            name = inv.group(1) or recipient
            fn = self._tool_schema(tools, name)
            props = ((fn or {}).get("parameters") or {}).get("properties") or {}
            args: dict[str, Any] = {}
            for p in param_re.finditer(inv.group(2)):
                pname = p.group(1)
                args[pname] = self._coerce_value(p.group(2), props.get(pname))
            calls.append({
                "id": "call_" + secrets.token_hex(12),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
        return calls

    def parse_output(self, token_ids: list[int], tools: list[dict] | None) -> dict:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict] = []
        saw_tool = False
        state = "header"
        header = bytearray()
        body = bytearray()
        mode: str | None = None
        recipient: str | None = None

        def close_message() -> None:
            nonlocal mode, recipient, body, saw_tool
            if mode is None:
                return
            text = body.decode("utf-8", "replace")
            if mode == "tool":
                calls = self.parse_atem_tool_calls(text, recipient or "", tools)
                if calls:
                    tool_calls.extend(calls)
                    saw_tool = True
                elif text.strip():
                    # malformed tool turn: keep the text visible instead of dropping it
                    content_parts.append(text)
            elif mode == "reasoning":
                if text.strip():
                    reasoning_parts.append(text)
            elif mode == "content":
                if text:
                    content_parts.append(text)
            mode = None
            recipient = None
            body = bytearray()

        for tid in token_ids:
            if tid == self.tok.ids["message"]:
                h = header.decode("utf-8", "replace").strip()
                header = bytearray()
                if h.startswith("assistant"):
                    h = h[len("assistant"):].strip()
                m = re.match(r"^to=(\S+)", h)
                if m:
                    recipient = m.group(1)
                    if recipient == "self":
                        new_mode = "reasoning"
                    elif recipient in ("user", "commentary"):
                        new_mode = "content"
                    else:
                        new_mode = "tool"
                else:
                    recipient = "user"
                    new_mode = "content"
                    body = bytearray(h.encode("utf-8"))
                    # A header without to= is treated as direct content; fall through.
                if mode is not None:
                    close_message()
                mode = new_mode
                body = bytearray() if m is not None else bytearray(h.encode("utf-8"))
                state = "content"
                continue
            if tid in (self.tok.ids["eom"], self.tok.ids["eot"], self.tok.ids["eos"]):
                close_message()
                header = bytearray()
                state = "header"
                continue
            if tid == self.tok.ids["start"]:
                if mode is not None:
                    close_message()
                header = bytearray()
                state = "header"
                continue
            if tid in self.control:
                continue
            piece = self.tok.pieces[tid] if 0 <= tid < len(self.tok.pieces) else b""
            if state == "header":
                header += piece
            elif mode is not None:
                if saw_tool and mode != "tool":
                    # After a tool call, ignore any generated trailing prose.
                    pass
                else:
                    body += piece

        if mode is not None:
            close_message()

        content = "\n".join(content_parts) if content_parts else ""
        reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else ""
        if not content and not reasoning and not tool_calls:
            # Fallback for a model that emits plain text without the channel header.
            raw = self.tok.detokenize([t for t in token_ids if t not in self.control])
            content = raw.decode("utf-8", "replace")
        return {"content": content, "reasoning_content": reasoning, "tool_calls": tool_calls}


class StreamingOutputParser:
    """Incremental counterpart of ChatFrontend.parse_output for live deltas."""

    def __init__(self, frontend: ChatFrontend, tools: list[dict] | None,
                 on_delta, on_tool_call) -> None:
        self.frontend = frontend
        self.tools = tools
        self.on_delta = on_delta
        self.on_tool_call = on_tool_call
        self.content_out = ""
        self.reasoning_out = ""
        self.content_count = 0
        self.reasoning_count = 0
        self.tool_calls: list[dict] = []
        self.saw_tool = False
        self.all_ids: list[int] = []
        self.state = "header"
        self.header = bytearray()
        self.body = bytearray()
        self.mode: str | None = None
        self.recipient: str | None = None
        self.decoder = None
        self.part_nonempty = False
        self.reasoning_pending = ""

    def _append_final(self, kind: str, text: str) -> None:
        if kind == "reasoning":
            self.reasoning_out += text
        else:
            self.content_out += text

    def _emit_text(self, kind: str, text: str) -> None:
        if kind == "reasoning":
            if not self.part_nonempty:
                self.reasoning_pending += text
                if not self.reasoning_pending.strip():
                    return
                prefix = "\n\n" if self.reasoning_count > 0 else ""
                out = prefix + self.reasoning_pending
                self.reasoning_pending = ""
                self.part_nonempty = True
            else:
                out = text
        else:
            if not self.part_nonempty:
                prefix = "\n" if self.content_count > 0 else ""
                self.part_nonempty = True
            else:
                prefix = ""
            out = prefix + text
        self._append_final(kind, out)
        self.on_delta(kind, out)

    def _close_message(self) -> None:
        if self.mode is None:
            return
        kind = self.mode
        if kind in ("content", "reasoning") and self.decoder is not None:
            tail = self.decoder.decode(b"", final=True)
            if tail:
                self._emit_text(kind, tail)
            if self.part_nonempty:
                if kind == "reasoning":
                    self.reasoning_count += 1
                else:
                    self.content_count += 1
        elif kind == "tool":
            text = self.body.decode("utf-8", "replace")
            calls = self.frontend.parse_atem_tool_calls(text, self.recipient or "", self.tools)
            if calls:
                for tc in calls:
                    index = len(self.tool_calls)
                    self.tool_calls.append(tc)
                    self.on_tool_call(index, tc)
                self.saw_tool = True
            elif text.strip():
                # malformed tool turn: keep the text visible instead of dropping it
                self.part_nonempty = False
                self.decoder = None
                self._emit_text("content", text)
                if self.part_nonempty:
                    self.content_count += 1
        self.mode = None
        self.recipient = None
        self.body = bytearray()
        self.decoder = None
        self.part_nonempty = False
        self.reasoning_pending = ""

    def process(self, tid: int) -> None:
        ids = self.frontend.tok.ids
        self.all_ids.append(tid)
        if tid == ids["message"]:
            h = self.header.decode("utf-8", "replace").strip()
            self.header = bytearray()
            if h.startswith("assistant"):
                h = h[len("assistant"):].strip()
            m = re.match(r"^to=(\S+)", h)
            if m:
                recipient = m.group(1)
                if recipient == "self":
                    new_mode = "reasoning"
                elif recipient in ("user", "commentary"):
                    new_mode = "content"
                else:
                    new_mode = "tool"
            else:
                recipient = "user"
                new_mode = "content"
            if self.mode is not None:
                self._close_message()
            self.mode = new_mode
            self.recipient = recipient
            self.body = bytearray() if m is not None else bytearray(h.encode("utf-8"))
            self.decoder = (codecs.getincrementaldecoder("utf-8")("replace")
                            if new_mode in ("content", "reasoning") else None)
            self.part_nonempty = False
            self.reasoning_pending = ""
            if m is None and self.body and self.decoder is not None:
                text = self.decoder.decode(bytes(self.body))
                if text:
                    self._emit_text(new_mode, text)
            self.state = "content"
            return
        if tid in (ids["eom"], ids["eot"], ids["eos"]):
            self._close_message()
            self.header = bytearray()
            self.state = "header"
            return
        if tid == ids["start"]:
            if self.mode is not None:
                self._close_message()
            self.header = bytearray()
            self.state = "header"
            return
        if tid in self.frontend.control:
            return
        piece = self.frontend.tok.pieces[tid] if 0 <= tid < len(self.frontend.tok.pieces) else b""
        if self.state == "header":
            self.header += piece
        elif self.mode is not None:
            if self.saw_tool and self.mode != "tool":
                return
            self.body += piece
            if self.mode in ("content", "reasoning") and self.decoder is not None:
                text = self.decoder.decode(piece)
                if text:
                    self._emit_text(self.mode, text)

    def finish(self) -> dict:
        if self.mode is not None:
            self._close_message()
        if not self.content_out and not self.reasoning_out and not self.tool_calls:
            raw = self.frontend.tok.detokenize(
                [t for t in self.all_ids if t not in self.frontend.control])
            content = raw.decode("utf-8", "replace")
            if content:
                self.content_out = content
                self.on_delta("content", content)
        return {"content": self.content_out,
                "reasoning_content": self.reasoning_out,
                "tool_calls": self.tool_calls}


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------
class ServerState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.tokenizer = MuseTokenizer(args.muse_tok, args.model, Path(args.tok_cache) if args.tok_cache else None)
        self.frontend = ChatFrontend(self.tokenizer, args.reasoning_effort)
        self.engine = EngineClient(args.binary, args.model, args.drafter,
                                   args.max_ctx, args.max_chunk, args.n_draft)
        self.lock = threading.Lock()
        self.snap_cache: dict[str, list[int]] = {}
        self.model_id = args.model_id
        self.created = int(time.time())
        self.start()

    def start(self) -> None:
        self.engine.start()

    @property
    def ids(self) -> dict[str, int]:
        return self.tokenizer.ids

    def defaults(self) -> dict[str, Any]:
        return {
            "bos": self.ids["bos"],
            "eos": self.ids["eos"],
            "eot": self.ids["eot"],
            "eom": self.ids["eom"],
        }


def maybe_auth(handler: BaseHTTPRequestHandler, args: argparse.Namespace) -> bool:
    if not args.api_key:
        return True
    auth = handler.headers.get("Authorization", "")
    return auth == f"Bearer {args.api_key}"


class Handler(BaseHTTPRequestHandler):
    server_version = "ProjectMuse/1.0"
    protocol_version = "HTTP/1.1"
    state: ServerState

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)

    def _json(self, status: int, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message, "type": "invalid_request_error"}})

    @staticmethod
    def _sampler_params(req: dict) -> dict[str, Any]:
        extra = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}

        def get_value(name: str, default: Any) -> Any:
            return req[name] if name in req else extra.get(name, default)

        try:
            temperature = float(get_value("temperature", 0.0))
        except (TypeError, ValueError):
            temperature = 0.0
        if not math.isfinite(temperature) or temperature < 0:
            temperature = 0.0
        try:
            top_p = float(get_value("top_p", 1.0))
        except (TypeError, ValueError):
            top_p = 1.0
        if not math.isfinite(top_p) or top_p <= 0 or top_p > 1:
            top_p = 1.0
        try:
            top_k = max(0, int(get_value("top_k", 0)))
        except (TypeError, ValueError):
            top_k = 0
        seed = get_value("seed", None)
        if seed is None:
            seed = secrets.randbits(63)
        else:
            try:
                seed = int(seed)
            except (TypeError, ValueError):
                seed = secrets.randbits(63)
        return {"seed": seed, "temperature": temperature, "top_p": top_p, "top_k": top_k,
                "greedy": temperature == 0.0 or top_k == 1}

    def do_GET(self) -> None:  # noqa: N802
        if not maybe_auth(self, self.state.args):
            self._error(401, "invalid API key")
            return
        if self.path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "model": self.state.model_id,
                             "ready": self.state.engine.ready})
            return
        if self.path in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{
                "id": self.state.model_id, "object": "model", "created": self.state.created,
                "owned_by": "project-muse", "context_length": self.state.args.max_ctx,
            }]})
            return
        self._error(404, "not found")

    def do_POST(self) -> None:  # noqa: N802
        if not maybe_auth(self, self.state.args):
            self._error(401, "invalid API key")
            return
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self._error(404, "not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._error(400, f"bad JSON request: {e}")
            return
        try:
            self._chat_completions(req)
        except Exception as e:
            LOG.exception("chat request failed")
            try:
                self._error(500, str(e))
            except Exception:
                pass

    def _chat_completions(self, req: dict) -> None:
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(400, "messages must be a non-empty array")
            return
        tools = req.get("tools") if isinstance(req.get("tools"), list) else None
        n_choice = req.get("n", 1)
        if n_choice != 1:
            self._error(400, "only n=1 is supported")
            return
        effort = req.get("reasoning_effort")
        if effort is None:
            effort = (req.get("extra_body") or {}).get("reasoning_effort")
        try:
            prompt = self.state.frontend.render(
                messages, tools, tool_choice=req.get("tool_choice"),
                response_format=req.get("response_format"), reasoning_effort=effort,
            )
            prompt_ids = self.state.tokenizer.tokenize(prompt)
        except Exception as e:
            self._error(400, f"chat template/tokenization failed: {e}")
            return
        if not prompt_ids:
            self._error(400, "empty prompt")
            return
        snap_ids = None
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
            try:
                sys_text = self.state.frontend.render(
                    messages[:1], tools, tool_choice=req.get("tool_choice"),
                    response_format=req.get("response_format"),
                    reasoning_effort=effort, add_generation_prompt=False)
                cand = self.state.snap_cache.get(sys_text)
                if cand is None:
                    cand = self.state.tokenizer.tokenize(sys_text)
                    if len(self.state.snap_cache) >= 8:
                        self.state.snap_cache.pop(next(iter(self.state.snap_cache)))
                    self.state.snap_cache[sys_text] = cand
                if 256 <= len(cand) < len(prompt_ids) and prompt_ids[:len(cand)] == cand:
                    snap_ids = cand
            except Exception:
                snap_ids = None
        if len(prompt_ids) >= self.state.args.max_ctx:
            self._error(400, f"prompt is {len(prompt_ids)} tokens; max_ctx is {self.state.args.max_ctx}")
            return
        if len(prompt_ids) > self.state.args.max_prompt_tokens:
            self._error(400, f"prompt is {len(prompt_ids)} tokens; server limit is {self.state.args.max_prompt_tokens}")
            return

        requested = req.get("max_completion_tokens")
        if requested is None:
            requested = req.get("max_tokens")
        try:
            max_new = int(requested) if requested is not None else self.state.args.default_max_tokens
        except Exception:
            max_new = self.state.args.default_max_tokens
        room = self.state.args.max_ctx - len(prompt_ids) - 16
        if room < 1:
            self._error(400, "prompt leaves no room for generation")
            return
        max_new = max(1, min(max_new, room))
        stops = [self.state.ids["eos"], self.state.ids["eot"]]
        sampler = self._sampler_params(req)
        engine_sampler = None if sampler["greedy"] else sampler
        stream = bool(req.get("stream", False))
        start = time.time()
        LOG.info("request model=%s messages=%d prompt_tokens=%d max_new=%d stream=%s temp=%g top_p=%g top_k=%d greedy=%s",
                 req.get("model"), len(messages), len(prompt_ids), max_new, stream,
                 sampler["temperature"], sampler["top_p"], sampler["top_k"], sampler["greedy"])
        if stream:
            self._stream_chat_completions(req, tools, prompt_ids, max_new, stops, sampler, start,
                                          snap_ids)
            return
        with self.state.lock:
            try:
                out_ids, meta = self.state.engine.generate(prompt_ids, max_new, stops,
                                                           sampler=engine_sampler,
                                                           snap_ids=snap_ids)
            except Exception as e:
                self._error(503, f"engine generation failed: {e}")
                return
        parsed = self.state.frontend.parse_output(out_ids, tools)
        finish = "tool_calls" if parsed["tool_calls"] else (
            "length" if meta.get("reason") in ("max_new", "ctx") else "stop")
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(out_ids),
                 "total_tokens": len(prompt_ids) + len(out_ids)}
        LOG.info("done prompt_tokens=%d completion_tokens=%d finish=%s ms=%d",
                 len(prompt_ids), len(out_ids), finish, int((time.time() - start) * 1000))
        msg = {"role": "assistant", "content": parsed["content"]}
        if parsed["reasoning_content"]:
            msg["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]:
            msg["tool_calls"] = parsed["tool_calls"]
        resp = {
            "id": "chatcmpl-" + secrets.token_hex(12),
            "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model") or self.state.model_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage,
        }
        self._json(200, resp)

    def _stream_chat_completions(self, req: dict, tools: list[dict] | None,
                                 prompt_ids: list[int], max_new: int, stops: list[int],
                                 sampler: dict[str, Any], start: float,
                                 snap_ids: list[int] | None = None) -> None:
        engine_sampler = None if sampler["greedy"] else sampler
        response_id = "chatcmpl-" + secrets.token_hex(12)
        created = int(time.time())
        model = req.get("model") or self.state.model_id
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        disconnected = False

        def emit(obj: Any) -> None:
            nonlocal disconnected
            if disconnected:
                return
            data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
            try:
                self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                disconnected = True

        base = {"id": response_id, "object": "chat.completion.chunk",
                "created": created, "model": model}
        emit({**base, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                    "finish_reason": None}]})

        def on_delta(kind: str, text: str) -> None:
            if not text:
                return
            field = "reasoning_content" if kind == "reasoning" else "content"
            emit({**base, "choices": [{"index": 0, "delta": {field: text},
                                        "finish_reason": None}]})

        def on_tool_call(index: int, tc: dict) -> None:
            emit({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": index, "id": tc["id"], "type": "function",
                "function": {"name": tc["function"]["name"],
                             "arguments": tc["function"]["arguments"]},
            }]}, "finish_reason": None}]})

        parser = StreamingOutputParser(self.state.frontend, tools, on_delta, on_tool_call)
        try:
            with self.state.lock:
                out_ids, meta = self.state.engine.generate(
                    prompt_ids, max_new, stops, on_token=parser.process,
                    sampler=engine_sampler, snap_ids=snap_ids)
            parsed = parser.finish()
        except Exception as e:
            LOG.exception("stream generation failed")
            emit({"error": {"message": f"engine generation failed: {e}",
                            "type": "server_error"}})
            if not disconnected:
                try:
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(done):X}\r\n".encode("ascii") + done + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            return

        finish = "tool_calls" if parsed["tool_calls"] else (
            "length" if meta.get("reason") in ("max_new", "ctx") else "stop")
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(out_ids),
                 "total_tokens": len(prompt_ids) + len(out_ids)}
        LOG.info("done prompt_tokens=%d completion_tokens=%d finish=%s ms=%d stream=1",
                 len(prompt_ids), len(out_ids), finish, int((time.time() - start) * 1000))
        emit({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if (req.get("stream_options") or {}).get("include_usage"):
            emit({**base, "choices": [], "usage": usage})
        if not disconnected:
            try:
                done = b"data: [DONE]\n\n"
                self.wfile.write(f"{len(done):X}\r\n".encode("ascii") + done + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/opt/muse-models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    ap.add_argument("--drafter", default="/opt/muse-models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    ap.add_argument("--binary", default="/root/neo/Project-Muse/build/muse_probe")
    ap.add_argument("--muse-tok", default="/root/neo/Project-Muse/server/muse_tok")
    ap.add_argument("--tok-cache", default="")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-ctx", type=int, default=1048576)
    ap.add_argument("--max-chunk", type=int, default=128)
    ap.add_argument("--n-draft", type=int, default=15)
    ap.add_argument("--max-prompt-tokens", type=int, default=1048576)
    ap.add_argument("--default-max-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--stream-chunk-chars", type=int, default=256)
    ap.add_argument("--model-id", default="Muse-Glimmer-1.5-30B")
    ap.add_argument("--api-key", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOG.info("initializing Project-Muse server")
    state = ServerState(args)
    Handler.state = state
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    LOG.info("listening on %s:%d model=%s", args.host, args.port, args.model_id)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state.engine.proc and state.engine.proc.poll() is None:
            try:
                state.engine.proc.stdin.write("QUIT\n")  # type: ignore[union-attr]
                state.engine.proc.stdin.flush()  # type: ignore[union-attr]
            except Exception:
                pass
            time.sleep(1)
            if state.engine.proc.poll() is None:
                state.engine.proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
