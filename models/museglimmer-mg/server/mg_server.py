#!/usr/bin/env python3
"""mg_server.py --port N [--host H] [--alias A] --model GLIMMER.gguf [-c CTX] --engine mg --tok m5n_tok   (20 Dec 2026)

An OpenAI-compatible HTTP server for Meta's Muse Glimmer 1.5 30B on engine-mg, also answering what a llama-server client (our
node and bridge) asks: /health (loaded: false while the engine loads), /props, /slots, /tokenize, /apply-template, /metrics,
/v1/models and /v1/chat/completions with and without "stream". Made from engine-m5n's m5n_server.py by make_mg_server.py.

- The engine is `mg --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout (q4e_serve.hpp): token
  ids only. It keeps one conversation and goes on from the longest prefix a new prompt shares with it.
- The prompt is the GGUF's own Jinja chat template (Glimmer's: <|start|>ROLE<|message|>...<|eot|>, the system part with the
  reasoning strength low / medium / high / xhigh, tools as JSON schemas and atem calls), rendered as transformers does (sandboxed,
  trim_blocks, lstrip_blocks, tojson without ASCII escapes; the {% generation %} tags dropped) with an empty bos_token: the
  tokenizer adds <|begin_of_text|>.
- Tokens come from m5n_tok (llama.cpp's tokenizer, the vocabulary only, a process that stays up); text back from the GGUF's
  vocabulary (GPT-2 byte level).
- The reply is a run of messages <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>: to=self streams as reasoning_content,
  to=commentary and to=user as content, any other recipient is a tool call (an <atem:function_calls> block: its parameters typed
  by the tool's schema). <|eot|> or <|end_of_text|> ends the turn.
- Effort: reasoning_effort or chat_template_kwargs.reasoning_effort; none / minimal / low -> low, medium -> medium, high -> high,
  xhigh / max -> xhigh; none given: MG_EFFORT (high; the template's own default is xhigh).
- Date: chat_template_kwargs.current_date, else MG_CURRENT_DATE (YYYY-MM-DD) for the whole server; none given: the template's
  strftime_now (today's local date, re-stamped on every render).
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: the GGUF's (temperature 1.0, top_p 0.95,
  top_k 64; MG_TEMP, MG_TOP_P, MG_TOP_K).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
- Pictures (--mmproj): mg_vis encodes them on the CPU (llama.cpp's mtmd, Glimmer's projector); the engine reads the rows as
  GENI. SIGTERM stops the engine, the tokenizer and the encoder.
"""
import argparse
import array
import base64
import codecs
import collections
import ctypes
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import hashlib
import tempfile
import mmap
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="muse-glimmer-1.5")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=int, default=262144)
ap.add_argument("--engine", required=True, help="engine-mg's mg")
ap.add_argument("--tok", required=True, help="m5n_tok (the tokenizer that stays up)")
ap.add_argument("--drafter", default=os.environ.get("MG_DRAFTER", ""), help="the model's DFlash 2 drafter (GGUF): drafts checked in windows, the replies stay the same")
ap.add_argument("--lookup", type=int, default=int(os.environ.get("MG_LOOKUP", "16")),
                help="prompt-lookup drafts (engine --lookup): exact context repeats are drafted directly; 0 off (default 16)")
ap.add_argument("--lookup-min", type=int, default=int(os.environ.get("MG_LOOKUP_MIN", os.environ.get("Q4E_LOOKUP_MIN", "12"))),
                help="a context match of at least this many tokens uses prompt lookup instead of the draft layer (Q4E_LOOKUP_MIN)")
ap.add_argument("--mmproj", default="", help="the model's vision projector (mmproj GGUF): pictures, encoded by mg_vis (CPU by default; --vis-gpu puts the projector on a third GPU (CUDA device 2))")
ap.add_argument("--vis", default="", help="mg_vis (default: beside this server; mg_vis-gpu with --vis-gpu)")
ap.add_argument("--vis-gpu", action="store_true", default=os.environ.get("MG_VIS_GPU", "").lower() in ("1", "true", "yes", "on"),
                help="encode pictures on a third GPU (CUDA device 2) with mg_vis-gpu (CUDA sm_60 build, CUDA_VISIBLE_DEVICES=2); default: CPU mg_vis")
ap.add_argument("--vis-gpu-borrow", type=int, default=int(os.environ.get("MG_VIS_GPU_BORROW", "-1")),
                help="encode pictures with mg_vis-gpu on this card of the engine itself (27 Dec 2026): the engine lends the K/V past the "
                     "conversation for the encode (VRAM <mib> gpu=N; the engine needs MG_VRAM_ELASTIC=1) and takes it back after; "
                     "the CPU encoder when it cannot. -1: off")
ap.add_argument("--vis-gpu-mib", type=int, default=int(os.environ.get("MG_VIS_GPU_MIB", "2560")),
                help="MiB free that --vis-gpu-borrow asks the engine for (the projector, its work buffers and a CUDA context)")
ap.add_argument("--vis-pin", action="store_true", default=os.environ.get("MG_VIS_PIN", "").lower() in ("1", "true", "yes", "on"),
                help="keep the projector file (--mmproj) locked in RAM (mlock), so every encoder start reads its weights from memory instead of "
                     "the disk; costs the file's size in locked RAM (1.7 GB for Glimmer's). Off: the page cache may drop it between pictures")
ap.add_argument("--vis-threads", type=int, default=int(os.environ.get("MG_VIS_THREADS", "14")))
ap.add_argument("--vis-max-tokens", type=int, default=int(os.environ.get("MG_VIS_MAX_TOKENS", "1024")),
                help="a picture's most encoder rows (a bigger one is scaled down: the CPU encode takes about 112 ms a row)")
ap.add_argument("--no-webui", action="store_true")
A, _unknown = ap.parse_known_args()

import gguf  # noqa: E402  (llama.cpp's gguf-py, in the venv that runs this)
import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402

EOS, T_EOM, T_EOT, T_START, T_MESSAGE = 200001, 200007, 200008, 200022, 200023
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh"}
EFFORT_DEFAULT = os.environ.get("MG_EFFORT", "high")
CURRENT_DATE_DEFAULT = os.environ.get("MG_CURRENT_DATE", "")
TEMP_DEFAULT = float(os.environ.get("MG_TEMP", "1.0"))
TOP_P_DEFAULT = float(os.environ.get("MG_TOP_P", "0.95"))
TOP_K_DEFAULT = int(os.environ.get("MG_TOP_K", "64"))
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400 (#74).
ENGINE_SPARE = 8

def fast_gguf_meta(path):
    """Read only the tokenizer metadata of a GGUF (tokens, token_type, chat_template).

    GGUFReader walks every array element through numpy views; for this model's 202k-token arrays that costs ~26 s of
    server startup. This scans the same little-endian v2/v3 metadata with mmap; callers fall back to GGUFReader on any
    unexpected field/type."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        u32 = lambda o: struct.unpack_from("<I", mm, o)[0]
        u64 = lambda o: struct.unpack_from("<Q", mm, o)[0]
        if u32(0) != 0x46554747 or u32(4) < 2:
            raise ValueError("not a little-endian GGUF v2+")
        off = 8
        n_kv = u64(off + 8)
        off += 16
        tokens = types = template = None

        def get_str(o):
            n = u64(o)
            o += 8
            if o + n > len(mm):
                raise ValueError("string past EOF")
            return mm[o:o + n].decode("utf-8"), o + n

        for _ in range(n_kv):
            key, off = get_str(off)
            t = u32(off)
            off += 4
            if t == 8:
                val, off = get_str(off)
                if key == "tokenizer.chat_template":
                    template = val
            elif t == 9:
                at = u32(off)
                off += 4
                n = u64(off)
                off += 8
                if at == 8:
                    if key == "tokenizer.ggml.tokens":
                        toks = []
                        for _i in range(n):
                            ln = u64(off)
                            off += 8
                            if off + ln > len(mm):
                                raise ValueError("token past EOF")
                            toks.append(mm[off:off + ln].decode("utf-8"))
                            off += ln
                        tokens = toks
                    else:
                        for _i in range(n):
                            ln = u64(off)
                            off += 8 + ln
                elif at in sizes:
                    if key == "tokenizer.ggml.token_type":
                        if at != 5:
                            raise ValueError("token_type is not i32")
                        a = array.array("i")
                        a.frombytes(mm[off:off + 4 * n])
                        types = a.tolist()
                    off += sizes[at] * n
                else:
                    raise ValueError("unsupported array type")
            elif t in sizes:
                off += sizes[t]
            else:
                raise ValueError("unsupported field type")
            if off > len(mm):
                raise ValueError("metadata past EOF")
        if tokens is None or types is None or template is None or len(tokens) != len(types):
            raise ValueError("missing tokenizer metadata")
        return tokens, types, template
    finally:
        mm.close()


def read_model_meta(path):
    try:
        return fast_gguf_meta(path)
    except Exception:
        pass
    r = gguf.GGUFReader(path)
    f = r.fields["tokenizer.ggml.tokens"]
    toks = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
    tt = r.fields["tokenizer.ggml.token_type"]
    types = [int(tt.parts[i][0]) for i in tt.data]
    tf = r.fields.get("tokenizer.chat_template")
    template = bytes(tf.parts[tf.data[0]]).decode("utf-8")
    return toks, types, template


TOKS, TYPES, TEMPLATE = read_model_meta(A.model)
TEMPLATE = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", TEMPLATE)   # transformers' assistant-mask tags: no output
CONTROL = {i for i, t in enumerate(TYPES) if t == 3}
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in CONTROL else bytes(BYTEDEC.get(ch, ord("?")) for ch in t)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = _tojson
_env.globals["raise_exception"] = _raise
_env.globals["strftime_now"] = lambda f: time.strftime(f)
TMPL = _env.from_string(TEMPLATE)


def _part_text(p):
    if not isinstance(p, dict):
        return {"type": "text", "text": str(p)}
    ty = p.get("type")
    if ty in ("text", "input_text", "output_text"):
        return {"type": "text", "text": p.get("text") or ""}
    if ty in ("image_url", "image", "input_image"):
        return {"type": "text", "text": "[image: this server was started without --mmproj]"}
    if ty == "thinking":
        return {"type": "thinking", "thinking": p.get("thinking") or ""}
    return {"type": "text", "text": p.get("text") or json.dumps(p, ensure_ascii=False)}


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        m = dict(m)
        role = m.get("role") or "user"
        if role == "developer":
            role = "system"
        m["role"] = role
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [_part_text(p) for p in c]
            if role != "assistant":   # thinking parts only in the assistant's messages
                m["content"] = [p if p["type"] == "text" else {"type": "text", "text": p.get("thinking", "")} for p in m["content"]]
        elif c is not None and not isinstance(c, str):
            m["content"] = json.dumps(c, ensure_ascii=False)
        if role == "assistant":
            calls = []
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = (tc or {}).get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"arguments": args}
                if not isinstance(args, dict):
                    args = {"value": args}
                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": args}})
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return out


def effort_of(body):
    v = body.get("reasoning_effort")
    if v is None:
        v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")


def date_of(body):
    v = (body.get("chat_template_kwargs") or {}).get("current_date")
    return v if isinstance(v, str) and v.strip() else None


def render(messages, tools, effort, bos="", response_format=None, current_date=None):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    if current_date is None:
        current_date = CURRENT_DATE_DEFAULT
    kw = {"response_format": response_format} if isinstance(response_format, dict) else {}
    if isinstance(current_date, str) and current_date.strip():
        kw["current_date"] = current_date.strip()
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       add_generation_prompt=True, **kw)


# ------------------------------------------------------------------ the tokenizer (m5n_tok, kept up)
def _pdeath():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: this server gone, the child goes
    except Exception:
        pass


class Tok:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def ids(self, text, bos):
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                # no PR_SET_PDEATHSIG here: it fires when the THREAD that started the child ends (a request's), and the next
                # request found the tokenizer killed under it (19 Dec). m5n_tok ends by itself when its stdin closes.
                self.p = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    raise RuntimeError("m5n_tok did not start")
            self.p.stdin.write(f"{len(b)} {1 if bos else 0}\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
        if not ans or ans[0] != b"ok":
            raise RuntimeError("m5n_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return [int(x) for x in ans[1:]]


TOK = Tok()

IMG_MARKERS = None

def img_marker_tokens():
    """(pre, post) token ids of the model's image markers from the tokenizer, or None if unknown; the encoder then scans the GGUF."""
    global IMG_MARKERS
    if IMG_MARKERS is None:
        try:
            a = TOK.ids("<|image_start|>", False)
            b = TOK.ids("<|image_end|>", False)
        except Exception:
            return None
        if len(a) != 1 or len(b) != 1 or a[0] < 0 or b[0] < 0:
            return None
        IMG_MARKERS = (a[0], b[0])
    return IMG_MARKERS


# ------------------------------------------------------------------ pictures (--mmproj; 22 Dec): mg_vis kept up, the engine's GENI
IMG_PAD = 202047                   # < |reserved_special_token_2047|>: the engine's image_pad; a picture is a run of them (never
                                   # emitted for text: a run of a real byte token like 10 could hide in ordinary text). The engine
                                   # gives each cell its row from the encoder's file.
IMG_RE = re.compile("(\\d+)")   # a picture's place in the rendered prompt (private-use characters around its index)


def _as_stb_friendly(data):
    """JPEGs re-encoded as PNG before mg_vis sees them. mg_vis's mtmd tries stb_image first; stb rejects some JPEGs
    (a progressive gd-jpeg: 'bad huffman code'), and its ffmpeg/video fallback then drops a still image under
    -vf fps=4 (0 frames) so mtmd_tokenize yields only a 'Video:' text chunk -> 'no picture chunk'. PNG re-encode
    keeps the decoded pixels losslessly and stb decodes PNG fine. Non-JPEGs pass through; a Pillow failure passes
    the original through too."""
    if len(data) < 3 or data[:3] != b"\xff\xd8\xff":
        return data
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        elif im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, "PNG")
        return out.getvalue()
    except Exception:
        return data


def _img_source(p):
    v = p.get("image_url", p.get("image", p.get("url")))
    if isinstance(v, dict):
        v = v.get("url", v.get("data"))
    if not isinstance(v, str) or not v:
        raise ValueError("an image part without a url")
    if v.startswith("data:"):
        head, _, b64 = v.partition(",")
        if ";base64" not in head:
            raise ValueError("an image data: URL that is not base64")
        return base64.b64decode(b64)
    raise ValueError("images are taken as data: URLs only")


def take_images(messages):
    """The messages with each picture replaced by a text marker (its index), and the pictures' bytes in that order."""
    pics, out = [], []
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                    pics.append(_img_source(p))
                    parts.append({"type": "text", "text": f"{len(pics) - 1}"})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out, pics


def pin_in_ram(path):
    """--vis-pin: the file copied into locked anonymous memory (memfd + mlock), so every encoder start reads it at RAM speed. A model
    folder on a FUSE share (Unraid's /mnt/user) reads at ~1.4 GB/s even from its cache: 1.4 s of the encoder's 2.1 s start for Glimmer's
    1.7 GB projector. If mlock is not permitted (an unprivileged container's RLIMIT_MEMLOCK can stay at 8 MiB), the memfd copy is kept
    unlocked and still read at RAM speed while resident. MG_VIS_RAM names a ramfs mount: the copy there is unswappable without mlock.
    -> (path, seconds, locked, mlock error). PIN keeps the copy for the server's life."""
    import ctypes, mmap
    t0 = time.monotonic()
    size = os.path.getsize(path)
    ram = os.environ.get("MG_VIS_RAM", "")
    if ram:
        if not os.path.ismount(ram):
            raise OSError(f"MG_VIS_RAM {ram} is not a mount point")
        dst = os.path.join(ram, os.path.basename(path))
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            return dst, time.monotonic() - t0, True, "ramfs"
        tmp = dst + ".tmp"
        try:
            sfd = os.open(path, os.O_RDONLY)
            dfd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                size = os.fstat(sfd).st_size
                off = 0
                while off < size:
                    n = os.sendfile(dfd, sfd, off, min(64 << 20, size - off))
                    if n <= 0:
                        raise OSError("sendfile returned %d" % n)
                    off += n
            finally:
                os.close(sfd)
                os.close(dfd)
        except OSError:
            with open(path, "rb") as src, open(tmp, "wb") as out:
                while True:
                    b = src.read(64 << 20)
                    if not b:
                        break
                    out.write(b)
                out.flush()
        os.replace(tmp, dst)
        try:
            f = os.open(path, os.O_RDONLY)
            os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(f)
        except OSError:
            pass
        return dst, time.monotonic() - t0, True, "ramfs"
    fd = os.memfd_create("mg-vis-" + os.path.basename(path), 0)
    with open(path, "rb") as src:
        while True:
            b = src.read(64 << 20)
            if not b:
                break
            off = 0
            while off < len(b):
                n = os.write(fd, b[off:])
                if n <= 0:
                    raise OSError("short write to the projector memfd")
                off += n
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    view = ctypes.c_char.from_buffer(mm)
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    locked, why = True, None
    if libc.mlock(ctypes.addressof(view), size) != 0:
        locked, why = False, f"mlock {size >> 20} MiB failed: {os.strerror(ctypes.get_errno())}"
    PIN.append((fd, mm, view))
    return f"/proc/{os.getpid()}/fd/{fd}", time.monotonic() - t0, locked, why


PIN = []   # --vis-pin's memfd, mapping and view: kept for the server's life
PIN_LOCK = threading.Lock()
PIN_EARLY_STARTED = False


class Vis:
    """mg_vis (the picture encoder), kept up; a picture's rows cached by its bytes' hash (a conversation's next turn
    sends the same picture again: no second encode). CPU mg_vis by default; --vis-gpu uses mg_vis-gpu on a third GPU (CUDA device 2)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.p = None
        self.dir = tempfile.mkdtemp(prefix="m5n-vis-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.cache = {}   # sha -> (path, n, post ids); insertion order = age
        self.exe = A.vis or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "mg_vis-gpu" if A.vis_gpu else "mg_vis")
        # GPU encodes measured <=3.8 s; CPU encodes took 113 s once. A hung
        # encode (26 Dec: 76th picture, froze in mtmd_encode_chunk) must not
        # wedge the request forever -- see _line/_drop below.
        self.timeout = float(os.environ.get("MG_VIS_TIMEOUT", "30" if A.vis_gpu else "300"))
        self.mmproj = A.mmproj   # --vis-pin: the copy in locked RAM

    def _line(self, timeout, p=None):
        # One line from the encoder, or None on timeout/EOF. Raw-fd read:
        # a select() timeout on the buffered stdout would strand bytes
        # already pulled into Python's buffer.
        buf = b""
        end = time.monotonic() + timeout
        while b"\n" not in buf:
            left = end - time.monotonic()
            if left <= 0:
                return None
            src = p or self.p
            if not select.select([src.stdout], [], [], left)[0]:
                return None
            try:
                chunk = os.read(src.stdout.fileno(), 4096)
            except OSError:
                return None
            if not chunk:
                return None
            buf += chunk
        return buf.split(b"\n", 1)[0]

    def _drop(self):
        # Kill a hung/dead encoder child; the next encode spawns fresh.
        if self.p is not None:
            try:
                self.p.terminate()
                self.p.wait(timeout=5)
            except Exception:
                try:
                    self.p.kill()
                except Exception:
                    pass
            self.p = None

    def _engine_vram(self, line):
        # one VRAM line to the engine and its answer (the caller holds LOCK, so no request reads the engine's lines meanwhile)
        ENGINE.send(line)
        end = time.monotonic() + 120
        while time.monotonic() < end:
            ans = ENGINE.line(1.0)
            if ans is None:
                continue
            if ans.startswith("VRAM ") or ans.startswith("ERR "):
                return ans
            print(f"mg_server: a stray engine line before the VRAM answer: {ans[:80]}", file=sys.stderr, flush=True)
        return None

    def _borrowed(self, jobs):
        # --vis-gpu-borrow N: the engine lends VRAM on card N once, one mg_vis-gpu runs there for all of `jobs` ([(rows, pic)]: a turn's
        # new pictures) and ends, the engine takes the VRAM back. Under LOCK, so the engine is between requests all the while.
        # -> each job's answer words (None for a picture the encoder failed); raises if the lending or the encoder's start fails (CPU then)
        card, exe = A.vis_gpu_borrow, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mg_vis-gpu")
        if not LOCK.acquire(timeout=QUEUE_SECONDS):
            raise RuntimeError("timed out waiting for the engine")
        t0 = time.monotonic()
        try:
            ans = self._engine_vram(f"VRAM {A.vis_gpu_mib} gpu={card}")
            if not ans or not ans.startswith("VRAM ok"):
                raise RuntimeError(f"the engine did not lend VRAM: {ans}")
            t_lend = time.monotonic() - t0
            mk = img_marker_tokens()
            extra = ["--pre-token", str(mk[0]), "--post-token", str(mk[1])] if mk else []
            p = subprocess.Popen([exe, "--model", A.model, "--mmproj", self.mmproj, "--threads", str(A.vis_threads),
                                  "--max-tokens", str(A.vis_max_tokens), "--gpu"] + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(card)))
            out = []
            try:
                if self._line(120, p) != b"ready":
                    raise RuntimeError("mg_vis-gpu did not start")
                for rows, pic in jobs:
                    p.stdin.write(f"{rows}\t{pic}\n".encode())
                    p.stdin.flush()
                    line = self._line(60, p)
                    if line is None:   # a hung encode: the rest go to the CPU
                        out += [None] * (len(jobs) - len(out))
                        break
                    out.append(line.decode("utf-8", "replace").split())
            finally:
                try:
                    p.stdin.close()
                    p.terminate()
                    p.wait(timeout=10)
                except Exception:
                    p.kill()
            print(f"mg_server: {len(jobs)} picture(s) on card {card}: VRAM lent in {t_lend:.1f} s ({ans[8:]}), encoder start + encode "
                  f"{time.monotonic() - t0 - t_lend:.1f} s", file=sys.stderr, flush=True)
            return out
        finally:
            back = self._engine_vram("VRAM 0")
            if not back or not back.startswith("VRAM ok"):
                print(f"mg_server: taking VRAM back: {back} (the engine takes it back before the next request itself)", file=sys.stderr, flush=True)
            LOCK.release()

    def encode_many(self, datas):
        """A turn's pictures in order -> [(sha, entry)]. With --vis-gpu-borrow the ones not cached are encoded together: one lending,
        one encoder start; any that fail there go through encode() (the CPU encoder)."""
        if A.vis_gpu_borrow >= 0:
            with self.lock:
                todo = {}
                for d in datas:
                    sha = hashlib.sha256(d).hexdigest()
                    if sha not in self.cache and sha not in todo:
                        todo[sha] = d
                if todo:
                    jobs = []
                    for sha, d in todo.items():
                        pic, rows = os.path.join(self.dir, sha + ".img"), os.path.join(self.dir, sha + ".sve")
                        with open(pic, "wb") as f:
                            f.write(_as_stb_friendly(d))
                        jobs.append((sha, rows, pic))
                    try:
                        for (sha, rows, pic), ans in zip(jobs, self._borrowed([(r, pc) for _, r, pc in jobs])):
                            if ans and ans[0] == "ok":
                                self._keep(sha, rows, ans)
                            else:
                                print(f"mg_server: a picture on card {A.vis_gpu_borrow} failed ({' '.join((ans or ['no answer'])[:8])}); the CPU encoder "
                                      "takes it", file=sys.stderr, flush=True)
                    except Exception as ex:
                        print(f"mg_server: pictures on card {A.vis_gpu_borrow} failed ({ex}); the CPU encoder takes them", file=sys.stderr, flush=True)
                    for _, _, pic in jobs:
                        try:
                            os.unlink(pic)
                        except OSError:
                            pass
        return [self.encode(d) for d in datas]   # the ones just encoded come from the cache

    def encode(self, data):
        sha = hashlib.sha256(data).hexdigest()
        with self.lock:
            if sha in self.cache:
                self.cache[sha] = self.cache.pop(sha)
                return sha, self.cache[sha]
            if self.p is None or self.p.poll() is not None:
                cmd = [self.exe, "--model", A.model, "--mmproj", self.mmproj, "--threads", str(A.vis_threads),
                       "--max-tokens", str(A.vis_max_tokens)]
                if A.vis_gpu:
                    cmd.append("--gpu")
                self.p = subprocess.Popen(cmd,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="2" if A.vis_gpu else ""))
                if self._line(120) != b"ready":
                    self._drop()
                    raise RuntimeError("mg_vis did not start")
            pic = os.path.join(self.dir, sha + ".img")
            rows = os.path.join(self.dir, sha + ".sve")
            with open(pic, "wb") as f:
                f.write(_as_stb_friendly(data))
            try:
                self.p.stdin.write(f"{rows}\t{pic}\n".encode())
                self.p.stdin.flush()
            except (BrokenPipeError, OSError):
                self._drop()
                raise RuntimeError("mg_vis died")
            line = self._line(self.timeout)
            if line is None:
                self._drop()
                raise RuntimeError(f"mg_vis gave no answer within {self.timeout:g}s")
            ans = line.decode("utf-8", "replace").split()
            os.unlink(pic)
            if not ans or ans[0] != "ok":
                raise RuntimeError("mg_vis: " + " ".join(ans[1:12]))
            return sha, self._keep(sha, rows, ans)

    def _keep(self, sha, rows, ans):
        # ok N MS NPRE PRE... POST... : the tokens mtmd puts before and after the picture
        npre = int(ans[3])
        ent = (rows, int(ans[1]), [int(x) for x in ans[4:4 + npre]], [int(x) for x in ans[4 + npre:]])
        print(f"mg_server: a picture, {ent[1]} rows in {ans[2]} ms", file=sys.stderr, flush=True)
        self.cache[sha] = ent
        while len(self.cache) > 32:
            old = next(iter(self.cache))
            try:
                os.unlink(self.cache.pop(old)[0])
            except OSError:
                pass
        return ent


VIS = None


def drop_file_cache(path):
    if not path:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def pin_vis():
    """--vis-pin: copy the projector to a memfd and keep it resident. READY waits for this; an unlocked container
    (RLIMIT_MEMLOCK 8 MiB) keeps the memfd in RAM; touching its pages every MG_VIS_PIN_TOUCH seconds keeps them off the
    inactive list before the first picture."""
    global VIS
    with PIN_LOCK:
        if VIS is None or not A.vis_pin or getattr(VIS, "pinned", False):
            return
        drop_file_cache(A.model)
        try:
            pinned, secs, locked, why = pin_in_ram(A.mmproj)
        except OSError as ex:
            print(f"mg_server: --vis-pin failed ({ex}); the encoder reads the projector from its file", file=sys.stderr, flush=True)
            return
        how = "locked RAM" if locked else f"RAM, {why}"
        print(f"mg_server: --vis-pin: {os.path.getsize(A.mmproj) / 1e9:.2f} GB of {os.path.basename(A.mmproj)} copied into {how} "
              f"in {secs:.1f} s ({pinned})", file=sys.stderr, flush=True)
        VIS.mmproj = pinned
        VIS.pinned = True
        interval = float(os.environ.get("MG_VIS_PIN_TOUCH", "60"))
        if not locked and interval > 0 and PIN:
            mm = PIN[-1][1]

            def keeper():
                while True:
                    time.sleep(interval)
                    for i in range(0, len(mm), 4096):
                        mm[i]

            threading.Thread(target=keeper, name="vis-pin-keep", daemon=True).start()


def start_pin_early():
    global PIN_EARLY_STARTED
    if VIS is None or not A.vis_pin:
        return
    with PIN_LOCK:
        if PIN_EARLY_STARTED or getattr(VIS, "pinned", False):
            return
        PIN_EARLY_STARTED = True
    threading.Thread(target=pin_vis, name="vis-pin-early", daemon=True).start()


def prompt_ids(text, pics):
    """The rendered prompt's token ids; with pictures also the embeddings file for GENI (their records in prompt order) and
    their keys (img_keys: a hash of each picture's bytes, so a later turn's prefix matches without its rows)."""
    if not pics:
        return TOK.ids(text, True), None, None
    if VIS is None:
        raise ValueError("this server was started without --mmproj: no pictures")
    pieces = IMG_RE.split(text)
    ids, files, keys = [], [], []
    enc = iter(VIS.encode_many([pics[int(pieces[j])] for j in range(1, len(pieces), 2)]))   # all of them first: one lending for a turn's pictures
    for j, piece in enumerate(pieces):
        if j % 2 == 0:
            if piece or j == 0:
                ids += TOK.ids(piece, j == 0)
        else:
            sha, (rows, n, pre, post) = next(enc)
            ids += pre + [IMG_PAD] * n + post
            files.append(rows)
            keys.append(sha[:16])
    emb = tempfile.NamedTemporaryFile(prefix="geni-", suffix=".sve", dir=VIS.dir, delete=False)
    with emb:
        for f in files:
            with open(f, "rb") as g:
                emb.write(g.read())
    return ids, emb.name, keys

# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0,
         "draft_accepted": 0, "draft_offered": 0}
LOCK = threading.Lock()

# Speed-graph history, copied from Strata's serve/telemetry.py + server.py (_tok_s / _prefill_tok_s_mean):
# sampled server-side once a second, last 60 samples, so the graphs survive a browser refresh like qwen4's.
# Decode is a 2 s sliding-window rate; prefill is the cumulative mean over newly read tokens (n_done
# excludes the cached prefix), frozen for the rest of the request while generating, 0.0 when idle.
HISTORY = 60
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25
SPEED_KEPT = 500
MON_HIST = {"tok_s": collections.deque(maxlen=HISTORY), "prefill_tok_s_mean": collections.deque(maxlen=HISTORY),
            "disk_read_mb": collections.deque(maxlen=HISTORY), "disk": {}}  # MiB/s, as Strata's telemetry._disk(); "disk": name -> deque of read rates
SPEED_WIN = collections.deque(maxlen=SPEED_KEPT)  # completed requests: {"decode": tok/s, "prefill": tok/s}
LIVE_RATE = {"tok_s": None, "prefill_tok_s_mean": None, "disk_read_mb": None, "disk_write_mb": None, "disks": {}}
_DISK_PREV = None  # (time, {name: (read sectors, write sectors)}) from /proc/diskstats, whole disks only
_DISK_SKIP = re.compile(r"(?:^|[a-z])\dp\d+$|^sd[a-z]+\d+$|^vd[a-z]+\d+$|^hd[a-z]+\d+$|^dm-\d+$|^loop\d+$|^ram\d+$")  # partitions (sda1, nvme0n1p1), device-mapper mirrors (dm-0) and loop/ram devices: counting them would double-count the whole disk
_RATE_WIN = collections.deque()  # (time, n_decoded) samples while generating


def _monitor_sample():
    now = time.time()
    st = dict(STATE)
    generating = bool(st.get("busy")) and st.get("n_decoded", 0) > 0
    reading = bool(st.get("busy")) and not st.get("n_decoded")
    if generating:
        _RATE_WIN.append((now, st["n_decoded"]))
        while _RATE_WIN and now - _RATE_WIN[0][0] > RATE_WINDOW_S:
            _RATE_WIN.popleft()
        if len(_RATE_WIN) >= 2 and _RATE_WIN[-1][0] - _RATE_WIN[0][0] >= RATE_MIN_SPAN_S:
            rate = (_RATE_WIN[-1][1] - _RATE_WIN[0][1]) / (_RATE_WIN[-1][0] - _RATE_WIN[0][0])
        else:
            rate = st["n_decoded"] / max(RATE_MIN_SPAN_S, now - st["t_start"]) if st.get("t_start") else 0.0
        LIVE_RATE["tok_s"] = round(rate, 1)
        MON_HIST["tok_s"].append(round(rate, 2))
    else:
        LIVE_RATE["tok_s"] = None
        _RATE_WIN.clear()
        MON_HIST["tok_s"].append(0.0)
    if reading:
        elapsed = now - st["t_start"] if st.get("t_start") else 0.0
        LIVE_RATE["prefill_tok_s_mean"] = round(st["n_done"] / elapsed, 1) if st.get("n_done") and elapsed > 0 else None
        MON_HIST["prefill_tok_s_mean"].append(round(st["n_done"] / elapsed, 2) if st.get("n_done") and elapsed > 0 else 0.0)
    elif st.get("busy"):
        # generating: the engine's prefill mean stays as it was when reading ended; the graph records 0.0
        MON_HIST["prefill_tok_s_mean"].append(0.0)
    else:
        LIVE_RATE["prefill_tok_s_mean"] = None
        MON_HIST["prefill_tok_s_mean"].append(0.0)
    _disk_sample(now)


def _disk_totals():
    # {whole-disk name: (sectors read, sectors written)} from /proc/diskstats fields 6 / 10.
    out = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if len(p) >= 10 and not _DISK_SKIP.search(p[2]):
                out[p[2]] = (int(p[5]), int(p[9]))
    return out


def _disk_zero():
    LIVE_RATE["disk_read_mb"] = LIVE_RATE["disk_write_mb"] = None
    LIVE_RATE["disks"] = {}
    MON_HIST["disk_read_mb"].append(0.0)
    for dq in MON_HIST["disk"].values():
        dq.append(0.0)


def _disk_sample(now):
    # Disk read/write rates (MiB/s, as Strata's telemetry), per whole disk from /proc/diskstats.
    # The legacy disk_read_mb / disk_write_mb are the totals over all whole disks.
    global _DISK_PREV
    try:
        totals = _disk_totals()
    except (OSError, ValueError):
        _disk_zero()
        return
    prev, _DISK_PREV = _DISK_PREV, (now, totals)
    if prev is None or now <= prev[0]:
        _disk_zero()
        return
    dt = now - prev[0]
    disks, read, write = {}, 0.0, 0.0
    for name, (r, w) in totals.items():
        pr, pw = prev[1].get(name, (r, w))
        rr, rw = round((r - pr) * 512 / dt / 2 ** 20, 2), round((w - pw) * 512 / dt / 2 ** 20, 2)
        disks[name] = {"read": rr, "write": rw}
        read += rr; write += rw
        dq = MON_HIST["disk"].setdefault(name, collections.deque(maxlen=HISTORY))
        dq.append(rr)
    for name in list(MON_HIST["disk"]):
        if name not in totals: del MON_HIST["disk"][name]  # a drive that disappeared: stop serialising its stale history every poll
    LIVE_RATE["disks"] = disks
    LIVE_RATE["disk_read_mb"] = round(read, 2)
    LIVE_RATE["disk_write_mb"] = round(write, 2)
    MON_HIST["disk_read_mb"].append(LIVE_RATE["disk_read_mb"])


def _monitor_loop():
    while True:
        try:
            _monitor_sample()
        except Exception:  # a monitor must never take the server down
            pass
        time.sleep(1.0)


def _speed_stats():
    # One pass over SPEED_WIN (last SPEED_KEPT completed requests) for both the min/max window and the
    # plain mean of the per-request t/s values -- the latter is not the token-weighted
    # total-tokens/total-seconds the idle Speed card shows, so About's averages differ from the main
    # card's idle numbers instead of repeating them to the decimal.
    rng, mean = {}, {}
    for key in ("decode", "prefill"):
        v = [r[key] for r in list(SPEED_WIN) if r.get(key) not in (None, 0) and r[key] > 0]
        rng[key] = {"min": min(v), "max": max(v), "n": len(v)} if v else None
        mean[key] = round(sum(v) / len(v), 2) if v else None
    return {"range": rng, "mean": mean}


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)] + (["--vision"] if A.mmproj else [])
        if A.drafter:   # the DFlash 2 drafter (21 Dec): the same replies, faster
            cmd += ["--mtp", A.drafter, "--spec", os.environ.get("MG_SPEC", "7")]
        env = dict(os.environ)
        if A.lookup > 0:
            cmd += ["--lookup", str(A.lookup)]
            env["Q4E_LOOKUP_MIN"] = str(A.lookup_min)
        print("mg_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, preexec_fn=_pdeath)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read_err(self):
        for line in self.p.stderr:
            try:
                sys.stderr.write(line.decode("utf-8", "replace"))
                sys.stderr.flush()
            except Exception:
                pass
            if b"mg: loaded in" in line:
                start_pin_early()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                pin_vis()
                STATE["ready"] = True
                print(f"mg_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        print(f"mg_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


def gen_line(ids, mx, body, emb=None, keys=None):
    kv = [f"img_keys={','.join(keys)}"] if emb else []

    def num(key, name, conv=float):
        v = body.get(key)
        if v is not None:
            try:
                kv.append(f"{name}={conv(v)}")
            except (TypeError, ValueError):
                pass

    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
        if body.get("top_k") is None:
            kv.append(f"top_k={TOP_K_DEFAULT}")
    num("temperature", "temperature")
    num("top_p", "top_p")
    num("top_k", "top_k", int)
    num("min_p", "min_p")
    num("repeat_penalty", "penalty_repeat")
    num("frequency_penalty", "penalty_freq")
    num("presence_penalty", "penalty_present")
    num("repeat_last_n", "penalty_last_n", int)
    num("seed", "seed", int)
    if emb:
        return f"GENI {mx} {' '.join(kv)} {emb} {','.join(map(str, ids))}".replace("  ", " ")
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}".replace("  ", " ")


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
INVOKE_RE = re.compile(r'<atem:invoke name="([^"]*)">')
PARAM_RE = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)


def _unattr(s):
    return s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def tool_types(tools):
    """name -> {parameter: its JSON schema type} from the request's tools (arguments are typed by them)."""
    out = {}
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function", t)
            props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, dict) else {}
            out[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return out


class Parts:
    """Glimmer's reply: <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|> messages, <|eot|> at the turn's end. The generation
    prompt ends with <|start|>assistant, so the reply begins with ' to=RECIPIENT'. self: reasoning; commentary, user: content;
    any other recipient: a tool call (an atem block, parsed when its message ends)."""

    def __init__(self, tools=None):
        self.mode = "hdr"        # hdr: a header's text; r, c: a message's body; tool: a call's body; wait: between messages
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.hdr, self.body = [], []
        self.recipient = ""
        self.calls = 0
        self.content_started = False
        self.types = tool_types(tools)

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        if t:
            self._text(t, out)

    def _text(self, t, out):
        if self.mode == "hdr":
            self.hdr.append(t)
        elif self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            if not self.content_started:   # no leading blank lines
                t = t.lstrip("\n")
                if not t:
                    return
                self.content_started = True
            out.append(("c", t))
        elif self.mode == "tool":
            self.body.append(t)

    def _begin(self, out):
        m = re.search(r"to=(\S+)", "".join(self.hdr))
        self.hdr = []
        self.recipient = m.group(1) if m else "user"
        if self.recipient == "self":
            self.mode = "r"
        elif self.recipient in ("user", "commentary", "all"):
            if self.content_started:
                out.append(("c", "\n\n"))
            self.mode = "c"
        else:
            self.mode = "tool"
            self.body = []

    def _value(self, name, key, raw):
        ty = self.types.get(name, {}).get(key)
        if ty == "string":
            return raw
        try:
            return json.loads(raw)
        except ValueError:
            return raw

    def _end(self, out):
        if self.mode == "tool":
            body = "".join(self.body)
            m = INVOKE_RE.search(body)
            name = _unattr(m.group(1)) if m else self.recipient
            args = {_unattr(k): self._value(name, _unattr(k), v) for k, v in PARAM_RE.findall(body)}
            if name:
                out.append(("tool", {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}))
                self.calls += 1
            self.body = []
        self.mode = "wait"

    def feed(self, tok):
        out = []
        if tok in CONTROL:
            self._flush(out)
            if tok == T_MESSAGE:
                self._begin(out)
            elif tok == T_START:
                if self.mode != "wait":
                    self._end(out)
                self.mode = "hdr"
                self.hdr = []
            elif tok in (T_EOM, T_EOT, EOS):
                self._end(out)
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._flush(out)
        if self.mode in ("r", "c", "tool"):
            self._end(out)
        return out


# ------------------------------------------------------------------ HTTP
class ClientDisconnected(Exception):
    pass


class ChatStream:
    def __init__(self, handler, cid, created):
        self.h = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last = time.monotonic()
        self.calls = 0

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                    "function": {"name": val["name"], "arguments": val["arguments"]}}]})
        self.calls += 1


def monitor_data():
    # The mini page's feed: STATE + TOTALS + identity, one JSON object per poll.
    st, tot, ss = dict(STATE), dict(TOTALS), _speed_stats()
    return {"ready": st.get("ready", False), "busy": st.get("busy", False),
            "n_total": st.get("n_total", 0), "n_cache": st.get("n_cache", 0),
            "n_done": st.get("n_done", 0), "n_decoded": st.get("n_decoded", 0),
            "requests": st.get("requests", 0), "info": st.get("info", ""),
            "alias": A.alias, "model": A.model, "ctx": A.ctx,
            "drafter": A.drafter, "vision": bool(A.mmproj),
            "prompt_tokens": tot.get("prompt_tokens", 0), "prompt_seconds": tot.get("prompt_seconds", 0.0),
            "cached_tokens": tot.get("cached_tokens", 0), "predicted": tot.get("predicted", 0),
            "draft_accepted": tot.get("draft_accepted", 0), "draft_offered": tot.get("draft_offered", 0),
            "predicted_seconds": tot.get("predicted_seconds", 0.0),
            "tok_s": LIVE_RATE["tok_s"], "prefill_tok_s_mean": LIVE_RATE["prefill_tok_s_mean"],
            "disk_read_mb": LIVE_RATE["disk_read_mb"], "disk_write_mb": LIVE_RATE["disk_write_mb"],
            "disks": LIVE_RATE.get("disks", {}),
            "history": {"tok_s": list(MON_HIST["tok_s"]), "prefill_tok_s_mean": list(MON_HIST["prefill_tok_s_mean"]),
                        "disk_read_mb": list(MON_HIST["disk_read_mb"]),
                        "disk": {name: list(dq) for name, dq in list(MON_HIST["disk"].items())}},
            "speed_range": ss["range"], "speed_mean": ss["mean"]}


_MONITOR_HTML = None
_MONITOR_MTIME = None


def render_monitor():
    """The monitor page, read from monitor.html beside this server (re-read when its mtime changes, so editing
    the page needs no restart: the server keeps running, the browser just refreshes)."""
    global _MONITOR_HTML, _MONITOR_MTIME
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor.html")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return _MONITOR_HTML or ""
    if _MONITOR_HTML is None or mtime != _MONITOR_MTIME:
        with open(path, encoding="utf-8") as f:
            _MONITOR_HTML = f.read()
        _MONITOR_MTIME = mtime
    return _MONITOR_HTML


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except ConnectionError:
            self.close_connection = True

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _gone(self, streaming):
        poller = select.poll()
        poller.register(self.connection, 0 if streaming else select.POLLIN)
        for _, events in poller.poll(0):
            if events & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if events & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/monitor/data" and not A.no_webui:
            return self._send(200, monitor_data())
        if path in ("/", "/monitor") and not A.no_webui:
            return self._send(200, render_monitor(), "text/html; charset=utf-8")
        if path == "/health":
            if not STATE["ready"]:
                return self._send(503, {"status": "loading", "loaded": False, "error": {"message": "Loading model", "code": 503}})
            return self._send(200, {"status": "ok"})
        if path == "/props":
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": {"temperature": TEMP_DEFAULT}},
                                    "total_slots": 1, "model_path": A.model, "model_alias": A.alias, "chat_template": TEMPLATE,
                                    "build_info": "mg", "modalities": {"vision": bool(A.mmproj), "audio": False}})
        if path == "/slots":
            st = STATE
            reading = st["busy"] and not st["n_decoded"]
            return self._send(200, [{"id": 0, "id_task": st["requests"], "n_ctx": A.ctx, "is_processing": st["busy"],
                                     "n_prompt_tokens": st["n_cache"] + st["n_done"] if reading else st["n_total"],
                                     "n_prompt_tokens_processed": st["n_done"], "n_prompt_tokens_cache": st["n_cache"],
                                     "n_prompt_tokens_total": st["n_total"],
                                     "next_token": [{"n_decoded": st["n_decoded"], "has_next_token": st["busy"]}]}])
        if path == "/metrics":
            m = [("requests_processing", "gauge", 1 if STATE["busy"] else 0),
                 ("prompt_tokens_total", "counter", TOTALS["prompt_tokens"]),
                 ("prompt_seconds_total", "counter", round(TOTALS["prompt_seconds"], 6)),
                 ("prompt_tokens_cached_total", "counter", TOTALS["cached_tokens"]),
                 ("tokens_predicted_total", "counter", TOTALS["predicted"]),
                 ("tokens_predicted_seconds_total", "counter", round(TOTALS["predicted_seconds"], 6))]
            return self._send(200, "".join(f"# TYPE llamacpp:{k} {t}\nllamacpp:{k} {v}\n" for k, t, v in m), "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "mg",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = self._body()
        except Exception as ex:
            return self._send(400, {"error": f"bad json: {ex}"})
        try:
            if path == "/tokenize":
                return self._send(200, {"tokens": TOK.ids(body.get("content") or "", bool(body.get("add_special")))})
            if path == "/apply-template":
                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body), "<|begin_of_text|>", body.get("response_format"), date_of(body))})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        return self._send(404, {"error": "not found"})

    def chat(self, body):
        t0 = time.time()
        if not STATE["ready"]:
            return self._send(503, {"error": {"message": "Loading model", "code": 503}})
        try:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            msgs, pics = take_images(body.get("messages") or [])
            ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body), "", body.get("response_format"), date_of(body)), pics)
        except jinja2.exceptions.TemplateError as ex:
            return self._send(400, {"error": {"message": f"chat template: {ex}"}})
        except ValueError as ex:
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        t_tok = time.time() - t0
        room = A.ctx - len(ids) - 1 - ENGINE_SPARE
        if room < 1:
            return self._send(400, {"error": {"message": f"prompt of {len(ids)} tokens exceeds the context of {A.ctx}",
                                              "type": "exceed_context_size_error"}})
        try:
            mx = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
        except (TypeError, ValueError):
            return self._send(400, {"error": {"message": "invalid max_tokens"}})
        mx = max(1, min(mx or A.ctx, room))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        stream = ChatStream(self, cid, created) if body.get("stream") else None

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        acquired = False
        done = None
        try:
            if stream:
                stream.start()
            service()
            acquired = LOCK.acquire(blocking=False)
            limit = time.monotonic() + QUEUE_SECONDS
            while not acquired:
                if time.monotonic() > limit:
                    raise TimeoutError("timed out waiting for the engine")
                service()
                acquired = LOCK.acquire(timeout=1)
            STATE.update(busy=True, n_total=len(ids), n_cache=0, n_done=0, n_decoded=0, t_start=time.time())
            STATE["requests"] += 1
            ENGINE.send(gen_line(ids, mx, body, emb, keys))
            pp = Parts(tools)
            think, content, calls = [], [], []
            out = []
            stopped = False
            while done is None:
                line = ENGINE.line(1.0)
                if line is None:
                    try:
                        service()
                    except ClientDisconnected:
                        if not stopped:
                            ENGINE.send("STOP")
                            stopped = True
                        if not stream:
                            raise
                    continue
                if line.startswith("T "):
                    tok = int(line[2:])
                    out.append(tok)
                    STATE["n_decoded"] = len(out)
                    for kind, val in pp.feed(tok):
                        if stream and not stopped:
                            try:
                                stream.part(kind, val)
                            except ClientDisconnected:
                                ENGINE.send("STOP")
                                stopped = True
                        if kind == "tool":
                            calls.append(val)
                        else:
                            (think if kind == "r" else content).append(val)
                elif line.startswith("RESUME "):
                    STATE["n_cache"] = int(line.split()[1])
                elif line.startswith("PP "):
                    p = line.split()
                    STATE["n_done"] = int(p[1]) - STATE["n_cache"]
                    if stream and not stopped:
                        try:
                            stream.keepalive()
                        except ClientDisconnected:
                            ENGINE.send("STOP")
                            stopped = True
                    elif not stopped and self._gone(False):
                        ENGINE.send("STOP")
                        stopped = True
                elif line.startswith("DONE "):
                    done = line.split()
                elif line.startswith("ERR "):
                    raise RuntimeError("engine: " + line[4:])
            for kind, val in pp.finish():
                if stream and not stopped:
                    stream.part(kind, val)
                if kind == "tool":
                    calls.append(val)
                else:
                    (think if kind == "r" else content).append(val)
            if stopped:
                raise ClientDisconnected
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
            n, prompt_ms, decode_ms, fin, reused = int(done[1]), float(done[3]), float(done[4]), done[5], int(done[8])
            draft_acc, draft_off = int(done[6]), int(done[7])  # the engine's drafts accepted / offered
            finish = "tool_calls" if calls else ("stop" if fin == "stop" else "length" if fin == "length" else "stop")
            read = len(ids) - reused
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": draft_off, "draft_n_accepted": draft_acc}
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            TOTALS["prompt_tokens"] += read
            TOTALS["prompt_seconds"] += prompt_ms / 1000
            TOTALS["cached_tokens"] += reused
            TOTALS["predicted"] += n
            TOTALS["predicted_seconds"] += decode_ms / 1000
            TOTALS["draft_accepted"] += draft_acc
            TOTALS["draft_offered"] += draft_off
            # the Speed card's min/max window (#4968, as in qwen4): the slowest and fastest of the last
            # SPEED_KEPT completed requests, decode = written/decode_ms, prefill = read/prompt_ms.
            SPEED_WIN.append({"decode": n / (decode_ms / 1000) if decode_ms > 0 and n > 0 else None,
                              "prefill": read / (prompt_ms / 1000) if prompt_ms > 0 and read > 0 else None})
            print(f"mg_server: request: prompt {len(ids)} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
                  f"tokenize {1000 * t_tok:.0f} ms, {n} written in {decode_ms / 1000:.1f} s ({timings['predicted_per_second']:.1f} tok/s), "
                  f"{len(calls)} tool calls, {fin}", file=sys.stderr, flush=True)
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings})
        except ClientDisconnected:
            self.close_connection = True
            print("mg_server: the client left", file=sys.stderr, flush=True)
            if acquired and done is None:   # the engine's reply to the STOP, so the next request starts clean
                t_end = time.monotonic() + 600
                while time.monotonic() < t_end:
                    line = ENGINE.line(1.0)
                    if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                        break
        except Exception as ex:
            print(f"mg_server: failed: {ex}", file=sys.stderr, flush=True)
            if stream:
                try:
                    stream.data({"error": {"message": str(ex)}})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": str(ex)}})
        finally:
            if acquired:
                STATE.update(busy=False)
                LOCK.release()
            if emb:
                try:
                    os.unlink(emb)
                except OSError:
                    pass


def _stop(*_):
    try:
        if ENGINE:
            ENGINE.p.terminate()
        if VIS is not None and VIS.p:
            VIS.p.terminate()
        if TOK.p:
            TOK.p.terminate()
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    ENGINE = Engine()
    if A.mmproj:
        VIS = Vis()   # the picture encoder, kept up beside the engine (its first encode starts it)
    def _warm():
        try:
            TOK.ids("", False)
            img_marker_tokens()
        except Exception:
            pass
    threading.Thread(target=_warm, daemon=True).start()   # the tokenizer up before the first request
    if not A.no_webui:  # the Speed graphs' 1 s history, as in Strata's telemetry; --no-webui turns the whole monitor off
        threading.Thread(target=_monitor_loop, daemon=True).start()
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    print(f"mg_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}", file=sys.stderr, flush=True)
    srv.serve_forever()
