#!/usr/bin/env python3
"""Project Neo OpenAI-compatible server: /v1/chat/completions (streaming and not), /v1/completions, /v1/models,
/health. One request at a time on one P100.

The tokenizer and the chat template come from the GGUF itself: GPT-2 byte-level BPE built from the file's vocab and
merges with the qwen35 split pattern (what llama.cpp uses for pre-tokenizer 'qwen4'), and the file's Jinja template
rendered with reasoning_effort (off / low / high / xhigh).

usage: solo_server.py MODEL.gguf [--port 8094] [--ctx 65536] [--reasoning-effort xhigh] [--no-mtp] [--no-lookup]
"""
import argparse
import base64
import ctypes
import hashlib
import io
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.nodes
import pool
import serving
import tool_calls
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

QWEN35_SPLIT = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
                r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def read_gguf_kv(path):
    """The key/value section of a GGUF (tensor infos are not needed here)."""
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t in sz:
                return struct.unpack("<" + fm[t], f.read(sz[t]))[0]
            if t == 8:
                return rstr()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in sz:
                    return list(struct.unpack("<" + fm[et] * n, f.read(sz[et] * n)))
                return [rval(et) for _ in range(n)]
            raise ValueError(t)

        assert f.read(4) == b"GGUF"
        _, _, nkv = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(nkv):
            k = rstr()
            kv[k] = rval(struct.unpack("<I", f.read(4))[0])
        return kv


def build_tokenizer(kv, control=True):
    """control=False: the same tokenizer without its control tokens; text that spells one is then only text."""
    toks = kv["tokenizer.ggml.tokens"]
    types = kv["tokenizer.ggml.token_type"]
    vocab = {t: i for i, t in enumerate(toks)}
    merges = [tuple(m.split(" ", 1)) for m in kv["tokenizer.ggml.merges"]]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN35_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    # control (3) and user-defined (4) tokens are matched whole in text, as llama.cpp does with parse_special
    if control:
        tk.add_special_tokens([AddedToken(toks[i], special=True, normalized=False) for i, t in enumerate(types) if t in (3, 4)])
    eog = set()
    for name in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
        if name in vocab:
            eog.add(vocab[name])
    eog.add(kv.get("tokenizer.ggml.eos_token_id", -1))
    return tk, toks, eog


def prompt_encoder(kv):
    toks, types = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"]
    return tool_calls.PromptEncoder({toks[i]: i for i, t in enumerate(types) if t in (3, 4)}, build_tokenizer(kv, control=False)[0])


class GenerationTag(jinja2.ext.Extension):
    """HF chat templates mark assistant text with {% generation %}...{% endgeneration %}; render it as is."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def make_template(kv):
    env = jinja2.Environment(loader=jinja2.BaseLoader(), extensions=["jinja2.ext.loopcontrols", GenerationTag])

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, indent=None, **k: json.dumps(v, ensure_ascii=False, indent=indent)
    return env.from_string(kv["tokenizer.chat_template"])


class EngineError(RuntimeError):
    pass


class Cancelled(Exception):
    """The client closed the connection while its prompt was being read."""


class RequestError(ValueError):
    """The request cannot be served as sent (HTTP 400)."""
    def __init__(self, msg, code="invalid_request"):
        super().__init__(msg)
        self.code = code


CTX_RESERVE = 20  # positions kept free at the end of the context (a draft window is up to 16 tokens)


class Engine:
    def __init__(self, lib, model, ctx, batch, mtp, lookup, device=0, store=None):
        self.L = ctypes.CDLL(lib)
        L = self.L
        L.solo_open.restype = ctypes.c_void_p
        L.solo_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # several cards: a card of its own, and the store every card shares (docs/UNITY-PLAN.md)
        self.can_share = hasattr(L, "solo_open_dev")
        if self.can_share:
            L.solo_open_dev.restype = ctypes.c_void_p
            L.solo_open_dev.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_void_p]
        L.solo_prefill.restype = ctypes.c_int
        L.solo_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
                                   ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong,
                                   ctypes.POINTER(ctypes.c_int)]
        L.solo_step.restype = ctypes.c_int
        L.solo_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.solo_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_n_ctx.argtypes = [ctypes.c_void_p]
        L.solo_n_batch.argtypes = [ctypes.c_void_p]
        L.solo_open_error.restype = ctypes.c_char_p
        L.solo_vram.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_sys_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_park_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_drop_parked.argtypes = [ctypes.c_void_p]
        L.solo_disk_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_close.argtypes = [ctypes.c_void_p]
        L.solo_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_draft.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_request.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                   ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.solo_loop_config.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        L.solo_loop_status.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_force.restype = ctypes.c_int
        L.solo_force.argtypes = [ctypes.c_void_p, ctypes.c_int]
        # several cards (docs/UNITY-PLAN.md); absent in an engine from before 0.5.0
        self.can_handover = hasattr(L, "solo_conv_export")
        if self.can_handover:
            L.solo_set_device.argtypes = [ctypes.c_void_p]
            L.solo_conv_export.restype = ctypes.c_void_p
            L.solo_conv_export.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.solo_conv_import.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.solo_conv_tokens.argtypes = [ctypes.c_void_p]
            L.solo_conv_free.argtypes = [ctypes.c_void_p]
        if self.can_share and (device or store):
            self.h = L.solo_open_dev(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0, device, store)
        else:
            self.h = L.solo_open(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0)
        if not self.h:
            raise EngineError(L.solo_open_error().decode("utf-8", "replace"))
        self.n_ctx = L.solo_n_ctx(self.h)
        self.n_batch = L.solo_n_batch(self.h)
        self.out = (ctypes.c_int * 64)()
        # only in newer libraries: stop a prompt read from another thread, and see how far it is
        self.can_cancel = hasattr(L, "solo_cancel")
        self.can_progress = hasattr(L, "solo_progress")
        if self.can_cancel:
            L.solo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if self.can_progress:
            L.solo_progress.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]

    def request(self, stop, budget, mark):
        """Before prefill: where the answer will stop, and the tokens that start a reply."""
        s = sorted(t for t in stop if t >= 0)
        self.L.solo_request(self.h, (ctypes.c_int * max(1, len(s)))(*s), len(s), budget, (ctypes.c_int * max(1, len(mark)))(*mark),
                            len(mark))

    def prefill(self, ids, temp, top_k, top_p, min_p, seed):
        arr = (ctypes.c_int * len(ids))(*ids)
        comp = ctypes.c_int(0)
        t = self.L.solo_prefill(self.h, arr, len(ids), temp, top_k, top_p, min_p, seed, ctypes.byref(comp))
        return t, comp.value

    def cancel(self, on):
        if self.can_cancel:
            self.L.solo_cancel(self.h, 1 if on else 0)

    def progress(self):
        """(prompt tokens read so far, prompt tokens) of the running read, or None."""
        if not self.can_progress:
            return None
        v = (ctypes.c_long * 2)()
        self.L.solo_progress(self.h, v)
        return v[0], v[1]

    def step(self):
        """The next tokens, or None when the context is full."""
        n = self.L.solo_step(self.h, self.out, 64)
        if n < -1:
            raise EngineError("decode step failed (see the server log)")
        return list(self.out[:n]) if n > 0 else None

    def kv(self):
        s = (ctypes.c_long * 7)()
        self.L.solo_kv_stats(self.h, s)
        return dict(zip(("window", "newest", "pinned_bytes", "fetched", "unslotted", "hits", "staged"), s)) if s[0] else None

    def parked(self):
        s = (ctypes.c_long * 12)()
        self.L.solo_park_stats(self.h, s)
        return dict(zip(("parked", "tokens", "bytes_used", "bytes_pinned", "bytes_budget", "hits", "partial_hits", "misses", "parkings", "evictions",
                         "last_park_us", "last_resume_us"), s))

    def stored(self):
        s = (ctypes.c_long * 12)()
        self.L.solo_disk_stats(self.h, s)
        return dict(zip(("stored", "bytes", "bytes_limit", "bytes_written", "bytes_read", "writes", "reads", "evictions", "refused", "damaged",
                         "last_write_ms", "last_read_ms"), s)) if s[2] else None

    def close(self):
        self.L.solo_close(self.h)

    def vram(self):
        s = (ctypes.c_long * 2)()
        self.L.solo_vram(self.h, s)
        return list(s)

    def loop_config(self, mode, g):
        self.L.solo_loop_config(self.h, mode, g["span"], g["min_rep"], g["window"], g["mult"], g["base"],
                                g["allowed"], g["decay"])

    def loop_status(self):
        s = (ctypes.c_long * 9)()
        self.L.solo_loop_status(self.h, s)
        return list(s)

    def force(self, tok):
        return self.L.solo_force(self.h, tok)

    def draft(self, on):
        self.L.solo_draft(self.h, 1 if on else 0)

    def sys_end(self, n):
        self.L.solo_sys_end(self.h, int(n))

    def stats(self):
        s = (ctypes.c_long * 4)()
        self.L.solo_stats(self.h, s)
        return list(s)

    # ---- several cards (docs/UNITY-PLAN.md) ---------------------------------------------------

    def set_device(self):
        """Make this context's card and scratch current for the calling thread. Every request starts with it."""
        self.L.solo_set_device(self.h)

    def conv_export(self, prompt_ids):
        """Detach the parked conversation that shares the longest start with this prompt: an opaque handle, or None."""
        ids = [int(t) for t in prompt_ids]  # the engine matches token ids, not the routing key
        arr = (ctypes.c_int * max(1, len(ids)))(*ids)
        return self.L.solo_conv_export(self.h, arr, len(ids)) or None

    def conv_tokens(self, handle):
        """How many tokens the exported conversation holds (for the log)."""
        return self.L.solo_conv_tokens(handle)

    def conv_import(self, handle):
        """Take a handle from conv_export over. False: refused, and the handle is still the caller's to free."""
        return self.L.solo_conv_import(self.h, handle) == 0

    def conv_free(self, handle):
        self.L.solo_conv_free(handle)


class SplitEngine:
    """Two cards, one sequence: trunk layers 0..split on card 0, split..40 and the head on card 1.
    No MTP, no drafting, no parking and no prefix reuse; the API is the subset solo_server uses."""

    def __init__(self, lib, model, ctx, batch, split, base=None, slot=0):
        self.L = base.L if base is not None else ctypes.CDLL(lib)
        L = self.L
        L.solo_split_open.restype = ctypes.c_void_p
        L.solo_split_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        if hasattr(L, "solo_split_open_sibling"):
            L.solo_split_open_sibling.restype = ctypes.c_void_p
            L.solo_split_open_sibling.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_split_prefill.restype = ctypes.c_int
        L.solo_split_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
                                         ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong,
                                         ctypes.POINTER(ctypes.c_int)]
        L.solo_split_step.restype = ctypes.c_int
        L.solo_split_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.solo_split_force.restype = ctypes.c_int
        L.solo_split_force.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_split_request.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        L.solo_split_draft.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_split_draft_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_split_reset.argtypes = [ctypes.c_void_p]
        L.solo_split_close.argtypes = [ctypes.c_void_p]
        L.solo_split_ctx.restype = ctypes.c_int
        L.solo_split_ctx.argtypes = [ctypes.c_void_p]
        L.solo_split_batch.restype = ctypes.c_int
        L.solo_split_batch.argtypes = [ctypes.c_void_p]
        if base is None:
            self.h = L.solo_split_open(model.encode(), ctx, batch, split)
        else:
            if not hasattr(L, "solo_split_open_sibling"):
                raise EngineError("this engine library does not support multiple split workers")
            self.h = L.solo_split_open_sibling(base.h, slot)
        if not self.h:
            raise EngineError("the two-card layer split could not be opened (see the server log)")
        self.n_ctx = L.solo_split_ctx(self.h)
        self.n_batch = L.solo_split_batch(self.h)
        L.solo_split_vision_open.restype = ctypes.c_int
        L.solo_split_vision_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.solo_split_vision_tokens.restype = ctypes.c_int
        L.solo_split_vision_tokens.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.solo_split_vision_encode.restype = ctypes.c_int
        L.solo_split_vision_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                               ctypes.c_void_p]
        L.solo_split_set_image.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        L.solo_split_clear_image.argtypes = [ctypes.c_void_p]
        L.solo_split_set_salt.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]
        L.solo_split_clear_salt.argtypes = [ctypes.c_void_p]
        self.out = (ctypes.c_int * 64)()
        self.can_share = False
        self.can_handover = False
        self.can_cancel = hasattr(L, "solo_split_cancel")
        if self.can_cancel:
            L.solo_split_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.can_snap_stats = hasattr(L, "solo_split_snap_stats")
        if self.can_snap_stats:
            L.solo_split_snap_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        self.can_snap_dedup = hasattr(L, "solo_split_snap_dedup_stats")
        if self.can_snap_dedup:
            L.solo_split_snap_dedup_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        self.can_progress = False
        self.n_embd_vis = 0

    def vision_open(self, mmproj):
        r = self.L.solo_split_vision_open(self.h, mmproj.encode())
        if r <= 0:
            raise EngineError("the projector could not be loaded (see the server log)")
        self.n_embd_vis = r
        return r

    def vision_tokens(self, nx, ny):
        return self.L.solo_split_vision_tokens(self.h, nx, ny)

    def vision_encode(self, planar, nx, ny, n_tok):
        buf = (ctypes.c_float * (n_tok * self.n_embd_vis))()
        r = self.L.solo_split_vision_encode(self.h, planar.ctypes.data_as(ctypes.c_void_p), nx, ny,
                                            ctypes.cast(buf, ctypes.c_void_p))
        if r != n_tok:
            raise EngineError("the projector failed (see the server log)")
        return buf

    def set_image(self, pos, n, rows):
        self.L.solo_split_set_image(self.h, pos, n, ctypes.cast(rows, ctypes.c_void_p))

    def clear_image(self):
        self.L.solo_split_clear_image(self.h)

    def set_salt(self, hi, lo):
        self.L.solo_split_set_salt(self.h, hi, lo)

    def clear_salt(self):
        self.L.solo_split_clear_salt(self.h)

    def request(self, stop, budget, mark):
        s = sorted(t for t in stop if t >= 0)
        self.L.solo_split_request(self.h, (ctypes.c_int * max(1, len(s)))(*s), len(s), budget)

    def prefill(self, ids, temp, top_k, top_p, min_p, seed):
        arr = (ctypes.c_int * len(ids))(*ids)
        comp = ctypes.c_int(0)
        t = self.L.solo_split_prefill(self.h, arr, len(ids), temp, top_k, top_p, min_p, seed, ctypes.byref(comp))
        return t, comp.value

    def step(self):
        n = self.L.solo_split_step(self.h, self.out, 64)
        if n < -1:
            raise EngineError("decode step failed (see the server log)")
        return list(self.out[:n]) if n > 0 else None

    def force(self, tok):
        return self.L.solo_split_force(self.h, tok)

    def draft(self, on):
        self.L.solo_split_draft(self.h, 1 if on else 0)

    def sys_end(self, n):
        pass

    def set_device(self):
        pass

    def cancel(self, on):
        if self.can_cancel:
            self.L.solo_split_cancel(self.h, 1 if on else 0)

    def progress(self):
        return None

    def loop_config(self, mode, g):
        pass

    def loop_status(self):
        return [0] * 9

    def stats(self):
        s = (ctypes.c_long * 4)()
        self.L.solo_split_draft_stats(self.h, s)
        return list(s)

    def snap_stats(self):
        if not self.can_snap_stats:
            return {}
        s = (ctypes.c_long * 9)()
        self.L.solo_split_snap_stats(self.h, s)
        out = dict(zip(("requests", "seq_hits", "snapshot_hits", "periodic_hits", "misses",
                        "evictions", "periodic_evictions", "end_evictions", "reused_tokens"),
                       (int(x) for x in s)))
        if self.can_snap_dedup:
            d = (ctypes.c_long * 20)()
            self.L.solo_split_snap_dedup_stats(self.h, d)
            out["dedup"] = dict(zip(("saves", "save_hits", "save_misses", "hash_dups", "materialize",
                                     "materialize_merges", "allocs", "alloc_fails", "frees", "bytes_live",
                                     "bytes_alloc_total", "bytes_free_total", "live_buffers",
                                     "kv_share_hits", "kv_share_misses", "kv_evicts",
                                     "kv_bytes_live_a", "kv_bytes_live_b", "cross_hits", "cross_bytes"),
                                    (int(x) for x in d)))
        return out

    def kv(self):
        return None

    def parked(self):
        return dict.fromkeys(("parked", "tokens", "bytes_used", "bytes_pinned", "bytes_budget", "hits", "partial_hits",
                              "misses", "parkings", "evictions", "last_park_us", "last_resume_us"), 0)

    def stored(self):
        return None

    def vram(self):
        return [0, 0]

    def close(self):
        self.L.solo_split_close(self.h)

    def conv_export(self, prompt_ids):
        return None

    def conv_tokens(self, handle):
        return 0

    def conv_import(self, handle):
        return False

    def conv_free(self, handle):
        pass


ARGS = None
POOL = None   # pool.Pool: the cards, one worker each; one card is a pool of one
WORKER = None  # the only worker, for the paths that do not route (a single card)
ENCODE = None  # rendered template text to ids (tool_calls.PromptEncoder)
MARKS = {}  # the ids of <tool_call> and </tool_call>: how the tool parser sees them
TOK = None
THINK_END = None
VOCAB = None
EOG = set()
TEMPLATE = None
DEFAULTS = {}
IMG_TOK = None   # the model's image placeholder id (qwen4exp.ple.image_token_id)
VISION_OK = False  # the projector of the layer-split engine is loaded
# Encoded images by sha256 of the bytes (plus the token budget): a chat that keeps its image in the history
# would otherwise re-encode it on every turn (the layer split has no prefix reuse). Small LRU, ~5 MB each.
VISION_CACHE = {}
VISION_CACHE_MAX = 8


def render(messages, effort, tools=None, add_generation_prompt=True):
    kw = dict(messages=messages, add_generation_prompt=add_generation_prompt, bos_token="", eos_token="<|im_end|>")
    if effort is not None:
        kw["reasoning_effort"] = effort
    if tools:
        kw["tools"] = tools
    return TEMPLATE.render(**kw)


# Loop guard (see engine/src/gen.h for the detector). Modes: off (nothing runs; the plain engine), report (flag
# only: loop_detected + loop_stats in the response), nudge (DRY-style penalty on the token that would extend the
# detected loop, decaying after it breaks; with escalate > 0, a loop still going `escalate` tokens after detection,
# or detected again, ends the reasoning block, or the answer with finish_reason "loop" outside reasoning),
# end_reasoning (inside reasoning: emit the end-of-thinking token at detection; outside: stop), stop (finish_reason
# "loop"). Per request: "loop_guard": "mode" or {"mode": ..., "escalate": ..., and any detector field}.
LOOP_MODES = {"off": 0, "report": 1, "nudge": 2, "end_reasoning": 1, "stop": 1}
LOOP_DEFAULTS = {"span": 32, "min_rep": 256, "window": 8192, "mult": 1.0, "base": 1.75, "allowed": 4, "decay": 512}


def loop_settings(p):
    g = dict(LOOP_DEFAULTS, mode=ARGS.loop_guard, escalate=ARGS.loop_escalate)
    v = p.get("loop_guard")
    if isinstance(v, str):
        g["mode"] = v
    elif isinstance(v, dict):
        g.update({k: v[k] for k in v if k in g})
    if g["mode"] not in LOOP_MODES:
        raise RequestError("loop_guard: mode must be one of " + ", ".join(LOOP_MODES))
    return g


def conversation_key(prompt_ids, sys_end, header=None):
    """Which conversation a request belongs to, for routing only (docs/UNITY-PLAN.md section 7).

    A harness reuses one system prompt across all its conversations, so hashing from the start would put every one of them
    on one card. The key is the first 512 tokens after the system prompt, which is the first user turn. It is only a hint:
    the engine still matches conversations by their longest common token prefix, so a wrong key costs one handover, never a
    wrong answer. A client that knows its own id can send X-Conversation-Id and that is used instead.
    """
    if header:
        return "id:" + header[:128]
    start = min(sys_end, len(prompt_ids))
    part = prompt_ids[start:start + 512]
    if not part:
        part = prompt_ids[:512]
    return hashlib.blake2b(b"".join(t.to_bytes(4, "little") for t in part), digest_size=8).hexdigest()


def check_length(prompt_ids, n_ctx):
    room = n_ctx - len(prompt_ids) - CTX_RESERVE
    if room <= 0:
        raise RequestError(f"the prompt has {len(prompt_ids)} tokens; the context of {n_ctx} tokens takes at most "
                           f"{n_ctx - CTX_RESERVE - 1}", "context_length_exceeded")
    if not prompt_ids:
        raise RequestError("the prompt is empty")
    return room


def detok(ids, marks):
    """The text of ids; with marks, the tool-call tokens become the parser's marks instead of text."""
    if not marks or not any(t in marks for t in ids):
        return TOK.decode(ids, skip_special_tokens=False)
    out, run = [], []
    for t in ids:
        if t in marks:
            out += [TOK.decode(run, skip_special_tokens=False) if run else "", marks[t]]
            run = []
        else:
            run.append(t)
    return "".join(out) + (TOK.decode(run, skip_special_tokens=False) if run else "")


def generate(prompt_ids, p, on_text=None, client=None, worker=None):
    """Runs one request on `worker`'s card (the pool's choice; None: the only card). on_text(kind, text) takes the
    'reasoning'/'content' pieces and may return True to stop. client: a serving.Client; when it leaves, the request ends
    with serving.Gone. Returns the result dict."""
    client = client or NOBODY
    ENGINE = (worker.engine if worker is not None else WORKER.engine)
    max_tokens = int(p.get("max_tokens") or p.get("max_completion_tokens") or p.get("n_predict") or 1 << 30)
    temp = float(p["temperature"]) if p.get("temperature") is not None else DEFAULTS["temp"]
    top_p = float(p["top_p"]) if p.get("top_p") is not None else DEFAULTS["top_p"]
    top_k = int(p["top_k"]) if p.get("top_k") is not None else DEFAULTS["top_k"]
    min_p = float(p["min_p"]) if p.get("min_p") is not None else 0.0
    seed = int(p["seed"]) if p.get("seed") is not None else int.from_bytes(os.urandom(8), "little")
    stops = p.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    in_think = p.get("_in_think", False)
    eog = set() if p.get("ignore_eos") else EOG
    ends = p.get("_ends") or ()  # ids that end this part of the answer with finish "mark"
    # the reasoning ends at the token </think>, not at text that spells it
    marks = {**(p.get("_marks") or {}), **({THINK_END: tool_calls.THINK} if in_think else {})}
    for t, m in tool_calls.MARKED.items():
        stops = stops + [s.replace(t, m) for s in stops if t in s]
    max_tokens = min(max_tokens, check_length(prompt_ids, ENGINE.n_ctx))
    lg = loop_settings(p)
    lmode = lg["mode"]
    loop_info = {"mode": lmode, "action": None, "action_token": None}
    with (worker.queue if worker is not None else WORKER.queue).turn(client):
        ENGINE.set_device()
        ENGINE.cancel(False)
        ENGINE.draft(p.get("draft") is not False)  # "draft": false: one token per step
        ENGINE.sys_end(p.get("_sys_end") or 0)
        ENGINE.request(set(eog) | set(ends), max_tokens, p.get("_mark") or [])
        client.on_gone = lambda: ENGINE.cancel(True)
        ENGINE.loop_config(LOOP_MODES[lmode], lg)
        s0 = ENGINE.stats()
        t0 = time.time()
        if p.get("_progress"):
            client.progress = p["_progress"](t0)
        ENGINE.clear_image()
        if p.get("_img"):
            for im in p["_img"]:
                ENGINE.set_image(im["pos"], im["n"], im["rows"])
            salt = p.get("_img_salt")
            if salt:
                ENGINE.set_salt(*salt)
            else:
                ENGINE.clear_salt()
        else:
            ENGINE.clear_salt()
        if os.environ.get("SOLO_TIMING_LOG", "1") != "0":
            images = len(p.get("_img") or [])
            print("solo: request: prompt %d tokens, max_tokens %d, stream=%s%s"
                  % (len(prompt_ids), max_tokens, bool(p.get("stream")),
                     ", images=%d" % images if images else ""),
                  file=sys.stderr, flush=True)
        first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed)
        total_computed = max(0, computed or 0)
        client.progress = None
        while first == -3:
            client.check()
            ENGINE.cancel(False)  # meant for an earlier request; what was read is kept
            ENGINE.clear_image()
            if p.get("_img"):
                for im in p["_img"]:
                    ENGINE.set_image(im["pos"], im["n"], im["rows"])
                salt = p.get("_img_salt")
                if salt:
                    ENGINE.set_salt(*salt)
                else:
                    ENGINE.clear_salt()
            else:
                ENGINE.clear_salt()
            first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed)
            total_computed += max(0, computed or 0)
        if first < 0:
            raise EngineError("reading the prompt failed (see the server log)")
        computed = total_computed
        t1 = time.time()
        ids = []
        done = 0
        maxstop = max([len(s) for s in stops] + [0])
        full = ""
        reasoning, content = "", ""
        finish = "length"
        pending = [first]
        while True:
            client.check()
            stop_now = False
            for t in pending:
                if t in eog:
                    finish = "stop"
                    stop_now = True
                    break
                if t in ends:
                    finish = "mark"
                    stop_now = True
                    break
                ids.append(t)
                if len(ids) >= max_tokens:
                    stop_now = True
                    break
            # new text: decode only the tokens not yet emitted; the cut advances at whole characters only
            tail = detok(ids[done:], marks) if done < len(ids) else ""
            if tail.endswith("�") and not stop_now:
                new = ""
            else:
                done = len(ids)
                if stops:
                    window = full[-maxstop:] + tail
                    hit = None
                    for s in stops:
                        k = window.find(s)
                        if k >= 0 and (hit is None or k < hit):
                            hit = k
                    if hit is not None:
                        cut = hit - len(full[-maxstop:])
                        tail = tail[:max(cut, 0)]
                        finish = "stop"
                        stop_now = True
                full += tail
                new = tail
            if new:
                # split reasoning / content at </think>
                while new:
                    if in_think:
                        k = new.find(tool_calls.THINK)
                        if k < 0:
                            reasoning += new
                            if on_text:
                                on_text("reasoning", new)
                            new = ""
                        else:
                            if k and on_text:
                                on_text("reasoning", new[:k])
                            reasoning += new[:k]
                            in_think = False
                            new = new[k + 1:].lstrip("\n")
                    else:
                        new = new.replace(tool_calls.THINK, tool_calls.T_THINK)
                        content += new
                        if on_text and on_text("content", new) and not stop_now:
                            finish = "stop"
                            stop_now = True
                        new = ""
            if stop_now:
                break
            if lmode != "off":
                ls = ENGINE.loop_status()
                act = None
                if ls[4] > 0 and loop_info["action"] is None:
                    if lmode == "stop":
                        act = "stop"
                    elif lmode == "end_reasoning":
                        act = "end_reasoning" if in_think else "stop"
                    elif lmode == "nudge" and lg["escalate"] > 0 and ls[0] and \
                            (ls[4] >= 2 or len(ids) - 1 - ls[2] >= lg["escalate"]):
                        act = "end_reasoning" if in_think else "stop"
                if act == "stop":
                    loop_info.update(action="stop", action_token=len(ids))
                    finish = "loop"
                    break
                if act == "end_reasoning" and THINK_END is not None and ENGINE.force(THINK_END) == 0:
                    loop_info.update(action="end_reasoning", action_token=len(ids))
                    pending = [THINK_END]
                    continue
            pending = ENGINE.step()
            if pending is None:
                finish = "length"
                break
        client.on_gone = None
        t2 = time.time()
        s1 = ENGINE.stats()
        if lmode != "off":
            ls = ENGINE.loop_status()
            loop_info.update(detected=ls[4] > 0, first_detect_token=ls[2] if ls[4] > 0 else None,
                             period=ls[3] if ls[4] > 0 else None, detections=ls[4], nudged_tokens=ls[6],
                             positions_checked=ls[7], guard_us=round(ls[8] / 1e3, 1))
    n_gen = len(ids)
    prompt_ms, predicted_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3
    draft_n, draft_accepted = s1[1] - s0[1], s1[2] - s0[2]
    timings = {
        "prompt_n": computed, "prompt_ms": prompt_ms,
        "prompt_per_second": computed / max(t1 - t0, 1e-9),
        "predicted_n": n_gen, "predicted_ms": predicted_ms,
        "predicted_per_second": max(n_gen - 1, 0) / max(t2 - t1, 1e-9),
        "draft_n": draft_n, "draft_n_accepted": draft_accepted, "steps": s1[0] - s0[0],
    }
    # One llama.cpp-style block per request: prompt read, decode and how much the lookup draft helped.
    if os.environ.get("SOLO_TIMING_LOG", "1") != "0":
        print("solo: prompt eval time = %8.1f ms / %6d tokens (%7.2f ms per token, %8.1f tokens per second)"
              % (prompt_ms, computed, prompt_ms / max(computed, 1), computed / max(prompt_ms, 1e-9) * 1e3),
              file=sys.stderr, flush=True)
        print("solo:        eval time = %8.1f ms / %6d tokens (%7.2f ms per token, %8.1f tokens per second)"
              % (predicted_ms, n_gen, predicted_ms / max(n_gen, 1), n_gen / max(predicted_ms, 1e-9) * 1e3),
              file=sys.stderr, flush=True)
        print("solo:       total time = %8.1f ms / %6d tokens"
              % (prompt_ms + predicted_ms, computed + n_gen),
              file=sys.stderr, flush=True)
        if draft_n > 0:
            print("solo: draft %d drafted, %d accepted (%.1f%%)"
                  % (draft_n, draft_accepted, draft_accepted / draft_n * 100),
                  file=sys.stderr, flush=True)
    return {
        "loop": loop_info,
        "reasoning": reasoning, "content": content, "finish": finish, "n_prompt": len(prompt_ids), "n_gen": n_gen,
        "ids": list(ids),
        "timings": timings,
    }


# ---------------------------------------------------------------- vision (mmproj qwen3vl_merger)

def image_parts(messages):
    """The image parts of the request, in the order the template renders them."""
    out = []
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list):
            for item in c:
                if isinstance(item, dict) and str(item.get("type", "")).startswith("image"):
                    out.append(item)
    return out


def image_bytes(part):
    u = part.get("image_url", part.get("image"))
    if isinstance(u, (dict, str)) and isinstance(u, dict):
        u = u.get("url")
    if not isinstance(u, str):
        raise RequestError("image: the part has no url")
    if not u.startswith("data:"):
        raise RequestError("image: only data: URLs are accepted (Neo does not fetch remote images)")
    b64 = u.partition(",")[2]
    try:
        return base64.b64decode(b64)
    except Exception:
        raise RequestError("image: the base64 payload is invalid")


def vision_rows(engine, data):
    """Encode one image: (rows buffer, n_tok). The preprocess matches llama.cpp's mtmd."""
    budget = os.environ.get("SOLO_IMAGE_MAX_TOKENS", "1024")
    key = hashlib.sha256(data).hexdigest() + ":" + budget
    hit = VISION_CACHE.pop(key, None)
    if hit is not None:
        VISION_CACHE[key] = hit  # refresh the LRU position
        rows, n_tok = hit
        print("vision: cache hit, %d tokens, encode skipped" % n_tok, file=sys.stderr, flush=True)
        return rows, n_tok
    import numpy as np
    import vision_pre
    from PIL import Image
    try:
        img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    except Exception as e:
        raise RequestError(f"image: cannot decode ({e})")
    # pixel key: the same picture re-saved (other compression, other container) still hits
    pkey = "px:" + hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest() + ":" + budget
    hit = VISION_CACHE.pop(pkey, None)
    if hit is not None:
        VISION_CACHE[pkey] = hit
        VISION_CACHE[key] = hit
        rows, n_tok = hit
        print("vision: cache hit (same pixels), %d tokens, encode skipped" % n_tok, file=sys.stderr, flush=True)
        return rows, n_tok
    max_tokens = int(os.environ.get("SOLO_IMAGE_MAX_TOKENS", "1024"))
    t0 = time.time()
    planar, nx, ny = vision_pre.preprocess(img, max_pixels=max_tokens * 32 * 32)
    t1 = time.time()
    n_tok = engine.vision_tokens(nx, ny)
    if n_tok <= 0:
        raise RequestError(f"image: {nx}x{ny} is not a size the projector accepts")
    rows = engine.vision_encode(planar, nx, ny, n_tok)
    print("vision: %dx%d -> %d tokens, preprocess %.0f ms, encode %.0f ms" %
          (nx, ny, n_tok, (t1 - t0) * 1e3, (time.time() - t1) * 1e3), file=sys.stderr, flush=True)
    VISION_CACHE[key] = (rows, n_tok)
    VISION_CACHE[pkey] = (rows, n_tok)
    while len(VISION_CACHE) > VISION_CACHE_MAX:
        VISION_CACHE.pop(next(iter(VISION_CACHE)))
    return rows, n_tok


MAX_IMAGES = 4


def inject_images(p, ids):
    """Expand each image marker into its n_tok rows' worth of ids (in render order) and remember the rows."""
    parts = image_parts(p.get("messages"))
    if not parts:
        return ids
    if not VISION_OK or IMG_TOK is None:
        raise RequestError("vision: no projector is loaded (or the model has no image marker)")
    if len(parts) > MAX_IMAGES:
        raise RequestError(f"vision: at most {MAX_IMAGES} images per request, got {len(parts)}")
    marks = [i for i, t in enumerate(ids) if t == IMG_TOK]
    if len(marks) != len(parts):
        raise RequestError(f"vision: the prompt has {len(marks)} image markers for {len(parts)} image parts")
    raws = [image_bytes(part) for part in parts]
    salt = hashlib.blake2b(digest_size=16)
    for data in raws:
        salt.update(len(data).to_bytes(8, "little"))
        salt.update(data)
    dg = salt.digest()
    p["_img_salt"] = (int.from_bytes(dg[:8], "little"), int.from_bytes(dg[8:], "little"))
    out, imgs, prev = [], [], 0
    for data, at in zip(raws, marks):
        rows, n_tok = vision_rows(WORKER.engine, data)
        out += ids[prev:at]
        imgs.append({"pos": len(out), "n": n_tok, "rows": rows})
        out += [IMG_TOK] * n_tok
        prev = at + 1
    out += ids[prev:]
    p["_img"] = imgs
    return out


def find_mmproj(model):
    d = os.path.dirname(os.path.abspath(model))
    cand = sorted(f for f in os.listdir(d) if f.startswith("mmproj") and f.endswith(".gguf"))
    return os.path.join(d, cand[0]) if cand else None


def chat_prompt(p):
    """(prompt ids, whether the answer starts inside the reasoning, tools or None, tool choice)"""
    effort = p.get("reasoning_effort")
    ctk = p.get("chat_template_kwargs") or {}
    if effort is None:
        effort = ctk.get("reasoning_effort")
    if effort is None and ctk.get("enable_thinking") is False:
        effort = "off"
    if effort is None:
        effort = ARGS.reasoning_effort
    effort = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}.get(effort, effort)
    if effort not in ("off", "low", "high", "xhigh"):
        raise RequestError(f"reasoning_effort: '{effort}' is not one of off, low, high, xhigh")
    try:
        tools, choice = tool_calls.read_request(p)
        messages = tool_calls.history(p.get("messages"))
        if choice == "none":
            tools = None  # the model does not see the tools, so it cannot call them
        text = render(messages, effort, tool_calls.guard(tools))
    except tool_calls.ToolError as e:
        raise RequestError(str(e))
    except jinja2.TemplateError as e:
        raise RequestError(f"messages: {e}")
    ids = ENCODE(text)
    ids = inject_images(p, ids)
    # how this prompt asks for a reply: the same tokens end every earlier prompt of the conversation
    k = text.rfind("<|im_start|>")
    p["_mark"] = ENCODE(text[k:]) if k >= 0 else []
    # the end of the system messages (tools included), for conversations that share them
    u = text.find("<|im_start|>user")
    p["_sys_end"] = len(ENCODE(text[:u])) if u > 8000 else 0
    return ids, text.endswith("<think>"), tools, choice


def check_fields(p):
    """Clear errors for values that cannot work, before anything is queued."""
    for k, lo, hi in (("temperature", 0, 100), ("top_p", 0, 1), ("min_p", 0, 1), ("top_k", -1, 1 << 30), ("seed", -(1 << 63), (1 << 64) - 1),
                      ("max_tokens", -1, 1 << 30), ("max_completion_tokens", -1, 1 << 30), ("n_predict", -1, 1 << 30)):
        v = p.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not lo <= v <= hi:
            raise RequestError(f"{k}: must be a number from {lo} to {hi}")
        if k in ("max_tokens", "max_completion_tokens", "n_predict") and v < 0:
            p[k] = None  # llama.cpp's -1: no limit
        elif k == "seed":
            p[k] = int(v) % (1 << 64)
        elif k == "top_k":
            p[k] = max(0, int(v))
    v = p.get("stop")
    if v is not None and not isinstance(v, str) and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
        raise RequestError("stop: must be a string or a list of strings")
    if p.get("n") not in (None, 1):
        raise RequestError("n: only one answer per request is supported")
    if p.get("logprobs"):
        raise RequestError("logprobs are not supported")


def merge(a, b, prompt_n):
    """The result of an answer that was generated in two parts."""
    t, u = a["timings"], b["timings"]
    for k in ("prompt_ms", "predicted_n", "predicted_ms", "draft_n", "draft_n_accepted", "steps"):
        u[k] += t[k]
    u["reread_n"] = u["prompt_n"]
    u["prompt_n"], u["prompt_per_second"] = t["prompt_n"], t["prompt_per_second"]
    u["predicted_per_second"] = max(u["predicted_n"] - 1, 0) / max(u["predicted_ms"] / 1e3, 1e-9)
    b.update(ids=a["ids"] + b["ids"], n_gen=a["n_gen"] + b["n_gen"], n_prompt=prompt_n)
    if a["loop"].get("detected"):
        b["loop"] = a["loop"]
    return b


def pick_tool(ids, p, names, client, worker=None):
    """tool_choice 'required' with several tools: the model starts to write a tool's name, and the tool is the one whose name
    shares the longest beginning with it (the model nearly always writes a name that exists)."""
    got = [""]

    def text(kind, t):
        got[0] += t
        return ">" in got[0] or "\n" in got[0] or not any(n.startswith(got[0]) for n in names)
    r = generate(ids, dict(p, _in_think=False, _marks=None, _progress=None, max_tokens=48), text, client, worker)
    wrote = got[0].split(">")[0].strip()
    return (wrote if wrote in names else max(names, key=lambda n: len(os.path.commonprefix([n, wrote])))), r


def forced_call(ids, p, reply, client, names, worker=None):
    """tool_choice 'required' or a named tool: the model thinks as it likes, and its answer then starts with the opening of a
    call to one of the named tools, written by the server. The model fills in the rest."""
    n, parts = len(ids), []
    if p["_in_think"]:
        a = generate(ids, dict(p, _ends={THINK_END}), reply.text, client, worker)
        if a["finish"] != "mark":
            return a
        parts.append(a)
        ids = ids + a["ids"] + [THINK_END]
    opening = [t for t, m in MARKS.items() if m == tool_calls.OPEN]
    name = names[0]
    if len(names) > 1:
        name, r = pick_tool(ids + opening + TOK.encode("\n<function=", add_special_tokens=False).ids, p, names, client)
        parts.append(r)
    start = f"\n<function={name}>\n"
    reply.text("content", tool_calls.OPEN + start)
    q = dict(p, _in_think=False)
    limit = p.get("max_tokens") or p.get("max_completion_tokens") or p.get("n_predict")
    if limit:
        q.update(max_tokens=max(1, int(limit) - (parts[0]["n_gen"] if p["_in_think"] else 0)))
    r = generate(ids + opening + TOK.encode(start, add_special_tokens=False).ids, q, reply.text, client, worker)
    for a in reversed(parts):
        r = merge(a, r, n)
    return dict(r, n_prompt=n)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    timeout = 300  # a client that neither sends nor reads for this long is dropped

    def log_request(self, code="-", size="-"):
        path = (self.path.split("?", 1)[0]).rstrip("/")
        # Health probes and the model list are polled every few seconds: no access line for them.
        if path not in ("/health", "/v1/models", "/models"):
            super().log_request(code, size)

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError, socket.timeout):
            # The client closed an idle keep-alive socket (normal, not a server error).
            self.close_connection = True

    def alive(self):
        """False once the client has closed its side of the connection."""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return not r or bool(self.connection.recv(1, socket.MSG_PEEK))
        except OSError:
            return False

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if code == 503:
            self.send_header("Retry-After", "5")
        self.end_headers()
        self.wfile.write(b)

    def _fail(self, code, msg, kind="invalid_request_error", what=None):
        self.log_message("%d: %s", code, msg)
        return self._json(code, serving.error(msg, kind, what))

    def _allowed(self):
        if serving.allowed(self.headers, ARGS.api_key):
            return True
        self.close_connection = True  # the body, if any, is not read
        self._fail(401, "This server needs an API key: send the header 'Authorization: Bearer KEY'.", what="invalid_api_key")
        return False

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            if not ready():
                return self._json(503, {"status": "loading", "loaded": False})
            return self._json(200, {"status": "ok", "loaded": True, "busy": POOL.busy, "waiting": POOL.waiting()})
        if not self._allowed():
            return None
        if path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [{"id": ARGS.alias, "object": "model", "created": 0,
                                                                 "owned_by": "solo-p100"}]})
        if path == "/stats":  # cumulative decode steps, drafted, accepted, emitted tokens
            if not ready():
                return self._fail(503, "The model is still loading.", "server_error", "model_loading")
            # the first card's counters, as before, plus every card's own line (docs/UNITY-PLAN.md)
            w = POOL.workers[0]
            e = w.engine
            s = e.stats()
            v = e.vram()
            return self._json(200, {"steps": s[0], "drafted": s[1], "accepted": s[2], "emitted": s[3],
                                    "n_ctx": e.n_ctx, "batch": e.n_batch,
                                    "vram_free": v[0], "vram_free_at_start": v[1], "kv_stream": e.kv(),
                                    "conversations": e.parked(), "storage": e.stored(),
                                    "snapshots": e.snap_stats(), "cards": POOL.stats()})
        return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")

    def do_POST(self):
        t_start = time.perf_counter()
        if not self._allowed():
            return None
        try:
            n = int(self.headers["Content-Length"])
            if not 0 <= n <= 1 << 28:
                raise ValueError
        except (TypeError, ValueError):
            self.close_connection = True
            return self._fail(411, "The request needs a valid Content-Length header.")
        try:
            body = self.rfile.read(n)
            try:
                p = json.loads(body or b"{}")
            except (ValueError, RecursionError) as e:
                return self._fail(400, f"The request body is not valid JSON: {e}", what="invalid_json")
            if not isinstance(p, dict):
                return self._fail(400, "The request body must be a JSON object.", what="invalid_json")
            p = {k: v for k, v in p.items() if not k.startswith("_")}
            path = self.path.split("?")[0].rstrip("/")
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if not chat and path not in ("/v1/completions", "/completions", "/completion"):
                return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")
            if not ready():
                return self._fail(503, "The model is still loading; try again in a moment.", "server_error", "model_loading")
            if POOL.closed:
                return self._fail(503, "The server is stopping.", "server_error", "stopping")
            check_fields(p)
            key = None
            if chat:
                ids, p["_in_think"], tools, choice = chat_prompt(p)
                key = conversation_key(ids, p.get("_sys_end") or 0, self.headers.get("X-Conversation-Id"))
                return self.respond(p, ids, True, tools, choice, key, t_start)
            if not isinstance(p.get("prompt", ""), str):
                raise RequestError("prompt: must be a string")
            ids = TOK.encode(p.get("prompt", ""), add_special_tokens=False).ids
            key = conversation_key(ids, 0, self.headers.get("X-Conversation-Id"))
            return self.respond(p, ids, False, key=key, t_start=t_start)
        except RequestError as e:
            return self._fail(400, str(e), what=e.code)
        except (serving.Gone, BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
            return self.log_message("the client closed the connection")
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            return self._json(500, serving.error(str(e), "server_error"))

    def respond(self, p, ids, chat, tools=None, choice="auto", key=None, t_start=None):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        check_length(ids, POOL.workers[0].engine.n_ctx)  # before any byte of a stream is sent
        loop_settings(p)
        stream = bool(p.get("stream"))
        base = {"id": rid, "object": ("chat.completion.chunk" if chat else "text_completion") if stream else
                ("chat.completion" if chat else "text_completion"), "created": created, "model": ARGS.alias}
        client = serving.Client(self, stream)

        def chunk(delta, finish=None):
            return dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish} if chat else
                                       {"index": 0, "text": delta, "finish_reason": finish}])

        # keepalive while the request waits for the card or the prompt is read
        if stream:
            client.ping = (lambda: chunk({})) if chat else (lambda: chunk(""))

        def emit(kind, *v):
            if kind == "call":
                client.send(chunk({"tool_calls": [dict(v[1], index=v[0])]}))
            elif v[0]:
                client.send(chunk({"reasoning_content" if kind == "reasoning" else "content": v[0]} if chat else v[0]))

        def progress(t0):
            """return_progress, as llama-server has it: chunks with prompt_progress while the prompt is read."""
            state = {"last": -1, "cache": None, "t": 0.0}

            def get():
                v = (worker.engine if worker is not None else WORKER.engine).progress()
                if v is None or v[1] != len(ids) or v[0] == state["last"] or time.time() - state["t"] < 0.9:
                    return None
                if state["cache"] is None:
                    state["cache"] = v[0] if v[0] < v[1] else 0
                state.update(last=v[0], t=time.time())
                return dict(chunk({} if chat else ""), prompt_progress={"total": v[1], "cache": state["cache"], "processed": v[0],
                                                                       "time_ms": round((time.time() - t0) * 1e3)})
            return get

        one = p.get("parallel_tool_calls") is False
        forced = chat and (choice == "required" or isinstance(choice, dict))
        names = [t["function"]["name"] for t in tools] if forced else []
        if isinstance(choice, dict):
            names = [choice["name"]]
            one = one or not choice.get("more")
        reply = tool_calls.Reply(tools, emit if stream else None, one)
        if tools:
            p["_marks"] = MARKS
        if stream and p.get("return_progress"):
            p["_progress"] = progress
        t_wait0 = time.perf_counter()
        if t_start is None:
            t_start = t_wait0
        prep_ms = (t_wait0 - t_start) * 1000.0
        with client, POOL.turn(key or "", client, ids) as worker:
            t_acquired = time.perf_counter()
            queue_ms = (t_acquired - t_wait0) * 1000.0
            if stream and chat:
                client.send(chunk({"role": "assistant", "content": ""}))
            try:
                r = forced_call(ids, p, reply, client, names, worker) if forced else generate(ids, p, reply.text, client, worker)
                finish = reply.finish(r["finish"])
                if forced and not reply.calls and finish != "length":
                    raise EngineError("tool_choice asked for a tool call, but the model did not write a valid one")
            except serving.Gone:
                raise
            except Exception as e:  # noqa
                if not stream:
                    raise
                import traceback
                traceback.print_exc()  # the headers are out, so the error goes into the stream
                client.send(serving.error(str(e), "server_error"))
                return client.end()
            t_done = time.perf_counter()
            total_ms = (t_done - t_start) * 1000.0
            other_ms = max(0.0, total_ms - prep_ms - queue_ms
                           - float(r["timings"].get("prompt_ms", 0.0))
                           - float(r["timings"].get("predicted_ms", 0.0)))
            r["timings"].update({"prep_ms": round(prep_ms, 2), "queue_ms": round(queue_ms, 2),
                                 "other_ms": round(other_ms, 2), "total_ms": round(total_ms, 2)})
            if os.environ.get("SOLO_TIMING_LOG", "1") != "0":
                print("solo: phases: prep %.1f ms, queue %.1f ms, prefill %.1f ms, decode %.1f ms, other %.1f ms, total %.1f ms"
                      % (prep_ms, queue_ms, float(r["timings"].get("prompt_ms", 0.0)),
                         float(r["timings"].get("predicted_ms", 0.0)), other_ms, total_ms),
                      file=sys.stderr, flush=True)

            usage = {"prompt_tokens": r["n_prompt"], "completion_tokens": r["n_gen"], "total_tokens": r["n_prompt"] + r["n_gen"],
                     "prompt_tokens_details": {"cached_tokens": max(0, r["n_prompt"] - r["timings"]["prompt_n"])}}
            more = {"usage": usage, "timings": r["timings"]}
            if r["loop"]["mode"] != "off":
                more["loop_detected"] = bool(r["loop"].get("detected"))
                more["loop_stats"] = r["loop"]
            if p.get("return_token_ids"):  # generated token ids (draft-vocabulary building)
                more["token_ids"] = r["ids"]
            if stream:
                client.send(dict(chunk({} if chat else "", finish), **more))
                if (p.get("stream_options") or {}).get("include_usage"):
                    client.send(dict(base, choices=[], usage=usage))
                return client.end()
        if chat:
            choice = {"index": 0, "message": reply.message(), "finish_reason": finish}
        else:
            choice = {"index": 0, "text": reply.reasoning + reply.content, "finish_reason": finish}
        return self._json(200, dict(base, choices=[choice], **more))


class Nobody:
    """The client of a request that comes from no connection."""
    on_gone = progress = None

    def check(self):
        pass

    def gone(self):
        return False


NOBODY = Nobody()


def stopper(grace):
    """SIGTERM: new requests are refused, the current answer gets `grace` seconds, then the process ends."""
    def run():
        POOL.drain(grace)
        try:
            for w in POOL.workers:
                if w.engine is not None and w.engine.stored():  # parked conversations survive a restart when storage is on
                    w.engine.close()
        finally:
            os._exit(0)

    def handle(sig, frame):
        if POOL is None or POOL.closed:
            os._exit(0)
        threading.Thread(target=run, daemon=True).start()
    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
    address_family = socket.AF_INET

    def __init__(self, addr, handler):
        if ":" in addr[0]:
            self.address_family = socket.AF_INET6
        super().__init__(addr, handler)

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
            return  # the client closed its socket: journal noise, not a server error
        print("solo: error serving %s: %s: %s" % (client_address, type(exc).__name__, exc),
              file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(limit=8)


def ready():
    """Whether every card has its model (before that, requests get 503)."""
    return POOL is not None and POOL.loaded()


def conf_gpu():
    """The card this process was given, as nvidia-smi numbers it (CUDA_VISIBLE_DEVICES is set by the launcher)."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return int(v) if v.isdigit() else 0


def make_store(cards, args):
    """The one conversation store every card shares, or None for one card (which makes its own).

    The slab sizes come from the model file, not from a loaded model: the store has to exist before the first card loads
    (engine/src/model.h, Model::store_sizes). The model checks them again when it attaches, so a disagreement fails at load.
    """
    if len(cards) < 2:
        return None
    L = ctypes.CDLL(args.lib)
    if not hasattr(L, "solo_store_sizes"):
        raise EngineError("this engine library cannot share a conversation store between cards (it is older than 0.5.0); "
                          "run ./neo setup, or build it again with engine/build.sh")
    L.solo_store_sizes.restype = ctypes.c_int
    L.solo_store_sizes.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
    L.solo_store_new.restype = ctypes.c_void_p
    L.solo_store_new.argtypes = [ctypes.c_long, ctypes.c_long]
    L.solo_store_budget.argtypes = [ctypes.c_void_p, ctypes.c_long]
    L.solo_open_error.restype = ctypes.c_char_p
    s = (ctypes.c_long * 3)()
    if L.solo_store_sizes(args.model.encode(), 0 if args.no_mtp else 1, s) != 0:
        raise EngineError(L.solo_open_error().decode("utf-8", "replace"))
    store = L.solo_store_new(s[0], s[1])
    if not store:
        raise EngineError("cannot make the shared conversation store")
    budget = park_budget()
    L.solo_store_budget(store, budget)
    print(f"solo: one conversation store for {len(cards)} cards: pages of {s[0] / 1048576:.1f} MiB, snapshots of "
          f"{s[1] / 1048576:.1f} MiB, up to {budget / 1e9:.1f} GB", flush=True)
    return store


def park_budget():
    """System memory for parked conversations, one budget for all cards (the same rule as one card, engine/src/api.cpp).
    SOLO_PARK_GB overrides it; 0 turns parking off, and with it handover between cards."""
    GB = 1e9
    v = os.environ.get("SOLO_PARK_GB")
    if v:
        return max(0, int(float(v) * GB))
    table = 2 if os.environ.get("SOLO_NGRAM") == "ssd" else 43
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
            else:
                return 0
    except OSError:
        return 0
    b = max(0.0, (free / GB - table - 8) / 2)
    return int(b * GB) if b >= 2 else 0


def main(gpus=None):
    """Serve. gpus: the cards to use (None: the one this process was given, as 0.4.0 did). Several cards share one
    conversation store and one port (docs/UNITY-PLAN.md); multi_gpu_server.py passes the list."""
    global ARGS, POOL, WORKER, TOK, VOCAB, EOG, TEMPLATE
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--ctx", type=int, default=65536, help="context size in tokens (default 65536, up to 786432)")
    ap.add_argument("--batch", type=int, default=int(os.environ.get("SOLO_BATCH") or 0),
                    help="prompt tokens per forward call (env SOLO_BATCH); unset or 0: 2048, or 1024 or 512 if VRAM is short")
    ap.add_argument("--kv-window", type=int, default=0,
                    help="tokens of K/V per layer kept in VRAM, the rest in system memory (env SOLO_KV_WINDOW); unset: the whole context if it "
                    "fits, else as many as fit")
    ap.add_argument("--layer-split", type=int, default=0,
                    help="two cards, one sequence: trunk layers 0..N on card 0 and N..40 plus the head on card 1 (0: off)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SOLO_SPLIT_WORKERS", "1")),
                    help="layer-split: concurrent sequence slots on the shared split model (1 or 2)")
    ap.add_argument("--alias", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="xhigh", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--loop-guard", default=os.environ.get("SOLO_LOOP_GUARD", "nudge"), choices=list(LOOP_MODES),
                    help="loop guard default (per request: loop_guard); env SOLO_LOOP_GUARD")
    ap.add_argument("--loop-escalate", type=int, default=int(os.environ.get("SOLO_LOOP_ESCALATE", 8192)),
                    help="nudge: end reasoning if the loop persists this many tokens after detection (0: never)")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-lookup", action="store_true")
    ap.add_argument("--api-key", default=os.environ.get("NEO_API_KEY", ""),
                    help="clients must send 'Authorization: Bearer KEY' (better: env NEO_API_KEY, which ps does not show)")
    ap.add_argument("--no-key-on-network", action="store_true",
                    help="allow --host with a network address without an API key: anyone who reaches the port can use the server")
    ap.add_argument("--stop-grace", type=float, default=8, help="seconds the current answer gets when the server is stopped")
    ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "../engine/build/libsolo_api.so"))
    ARGS = ap.parse_args()
    if not serving.is_local(ARGS.host) and not ARGS.api_key and not ARGS.no_key_on_network:
        sys.exit(f"solo: cannot start: --host {ARGS.host} opens the server to the network, and there is no API key. Set NEO_API_KEY "
                 "(or --api-key), or add --no-key-on-network if that is really what you want.")
    stopper(ARGS.stop_grace)
    try:  # first, so that a taken port shows before the model is loaded; requests get 503 until it is
        srv = Server((ARGS.host, ARGS.port), Handler)
    except OSError as e:
        sys.exit(f"solo: cannot start: cannot listen on {ARGS.host}:{ARGS.port}: {e.strerror}")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    kv = read_gguf_kv(ARGS.model)
    TOK, VOCAB, EOG = build_tokenizer(kv)
    global THINK_END, ENCODE
    THINK_END = TOK.token_to_id("</think>")
    ENCODE = prompt_encoder(kv)
    MARKS.update({TOK.token_to_id(t): m for t, m in ((tool_calls.T_OPEN, tool_calls.OPEN), (tool_calls.T_CLOSE, tool_calls.CLOSE))
                  if TOK.token_to_id(t) is not None})
    TEMPLATE = make_template(kv)
    DEFAULTS["temp"] = float(kv.get("general.sampling.temp", 1.0))
    DEFAULTS["top_p"] = float(kv.get("general.sampling.top_p", 1.0))
    DEFAULTS["top_k"] = int(kv.get("general.sampling.top_k", 0))
    global IMG_TOK, VISION_OK
    IMG_TOK = kv.get("qwen4exp.ple.image_token_id", kv.get("clip.vision.image_token_id"))
    if ARGS.layer_split:
        # Find the projector first so the VRAM planner can reserve room for it on card 0 when the stages load.
        mmproj = os.environ.get("SOLO_MMPROJ") or find_mmproj(ARGS.model)
        if mmproj and IMG_TOK is not None:
            os.environ.setdefault("SOLO_VISION_RESERVE_MB", "1280")
        if ARGS.workers not in (1, 2):
            sys.exit(f"solo: --workers must be 1 or 2 (got {ARGS.workers})")
        slots_env = os.environ.get("SOLO_SPLIT_SLOTS")
        if slots_env is not None and slots_env != str(ARGS.workers):
            sys.exit(f"solo: SOLO_SPLIT_SLOTS={slots_env} conflicts with --workers {ARGS.workers}")
        os.environ["SOLO_SPLIT_SLOTS"] = str(ARGS.workers)
        eng = SplitEngine(ARGS.lib, ARGS.model, ARGS.ctx, ARGS.batch, ARGS.layer_split)
        engines = [eng]
        for i in range(1, ARGS.workers):
            engines.append(SplitEngine(ARGS.lib, ARGS.model, ARGS.ctx, ARGS.batch, ARGS.layer_split,
                                       base=eng, slot=i))
        # Open the projector before publishing the worker: /health keeps answering 503 until VISION_OK is
        # known, so an image request cannot race the warm-up and fail with "no projector is loaded".
        if mmproj and IMG_TOK is not None:
            try:
                n = eng.vision_open(mmproj)
                VISION_OK = True
                print(f"solo: vision tower {os.path.basename(mmproj)} ({n} row dims)", flush=True)
            except Exception as e:
                print(f"solo: vision disabled: {e}", flush=True)
        workers = [pool.Worker(i, 0, engines[i]) for i in range(ARGS.workers)]
        POOL = pool.Pool(workers, None)
        WORKER = workers[0]
    else:
        cards = list(gpus) if gpus else [conf_gpu()]
        store = make_store(cards, ARGS)  # one store for every card, so a conversation can move between them
        got = [None] * len(cards)

        def load(i):  # not in the main thread, which has to stay free for signals
            try:
                got[i] = Engine(ARGS.lib, ARGS.model, ARGS.ctx, ARGS.batch, not ARGS.no_mtp, not ARGS.no_lookup,
                                device=cards[i], store=store)
            except AttributeError as e:  # a function is missing
                got[i] = f"the engine library belongs to another version ({str(e).split(':')[-1].strip()} is missing). Run ./neo setup, or build "                      "it again with engine/build.sh"
            except (EngineError, OSError) as e:
                got[i] = e
        # one card after another: the engine loads one model at a time (api.cpp), and the log stays readable
        for i in range(len(cards)):
            loader = threading.Thread(target=load, args=(i,), daemon=True)
            loader.start()
            while loader.is_alive():
                loader.join(0.5)
            if not isinstance(got[i], Engine):
                # a half-working pool would silently halve the throughput: name the card and stop
                print(f"solo: cannot start: card {cards[i]}: {got[i]}", file=sys.stderr, flush=True)
                os._exit(1)
        workers = [pool.Worker(i, cards[i], got[i]) for i in range(len(cards))]
        POOL = pool.Pool(workers, store)
        WORKER = workers[0]  # the paths that do not route (one card)
    print(f"solo-p100 server on {ARGS.host}:{ARGS.port} (ctx {WORKER.engine.n_ctx}, batch {WORKER.engine.n_batch}, "
          f"workers {len(POOL.workers)}, effort {ARGS.reasoning_effort})", flush=True)
    while True:
        th.join(3600)


if __name__ == "__main__":
    main()
