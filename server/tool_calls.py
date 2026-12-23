"""Tool calls for the OpenAI-compatible server: the model's call text to `tool_calls`, and back into the prompt.

The format is the one the model's own chat template asks for:

    <tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>

<tool_call> and </tool_call> are single special tokens. The server decodes them to OPEN and CLOSE (lone surrogates, which no
decoded text can contain), so a call starts only where the model produced the token, never where ordinary text spells it.
A call counts if it is complete, follows the format, names a tool of the request and does not stand inside a code block or
inline code. Everything else comes back as the text it is."""
import json
import os
import re
import threading
import uuid
from collections import OrderedDict

OPEN, CLOSE, THINK = "\udc01", "\udc02", "\udc04"
T_OPEN, T_CLOSE, T_THINK = "<tool_call>", "</tool_call>", "</think>"
MARKED = {T_OPEN: OPEN, T_CLOSE: CLOSE, T_THINK: THINK}

# Control tokens (<|im_end|>, <tool_call>, ...) may come only from the chat template. All text a request brings - messages, tool
# results, tool descriptions, arguments, reasoning - gets GUARD after every "<", with which every control token starts, before
# the template puts it into the prompt. encode_prompt() takes as control tokens only those without a guard in them, removes the
# guards, and tokenizes the rest as plain text. So a file that holds "<|im_end|>" is read as those ten characters.
GUARD = "\udc03"
SURROGATE = re.compile("[\ud800-\udfff]")


def plain(s):
    return s.replace(OPEN, T_OPEN).replace(CLOSE, T_CLOSE).replace(THINK, T_THINK)


def guard(v):
    """Text, or any JSON value with text in it, as data for the template."""
    if isinstance(v, str):
        if not v.isascii():  # half characters cannot be tokenized, and the marks above are made of them
            v = SURROGATE.sub("\ufffd", v)
        return v.replace("<", "<" + GUARD)
    if isinstance(v, list):
        return [guard(x) for x in v]
    if isinstance(v, dict):
        return {guard(k): guard(x) for k, x in v.items()}
    return v


class PromptEncoder:
    """Rendered template text to token ids. special: {text: id} of the control tokens; tokenizer: with them, as for raw prompts;
    plain_tokenizer: the same without them."""

    def __init__(self, special, plain_tokenizer):
        if not all(t.startswith("<") for t in special):
            raise ValueError("a control token does not start with '<'; guard() has to be extended")
        self.special = special
        self.tok = plain_tokenizer
        self.find = re.compile("|".join(re.escape(t) for t in sorted(special, key=len, reverse=True)))
        self.cache = OrderedDict()
        self.cache_tokens = 0
        self.cache_max = int(os.environ.get("SOLO_PROMPT_CACHE_TOKENS", "400000")) if os.environ.get("SOLO_PROMPT_CACHE", "1") != "0" else 0
        self.cache_lock = threading.Lock()

    def __call__(self, text):
        ids, pos = [], 0
        for m in self.find.finditer(text):
            self._plain(text[pos:m.start()], ids)
            ids.append(self.special[m.group()])
            pos = m.end()
        self._plain(text[pos:], ids)
        return ids

    def _plain(self, s, ids):
        if not s:
            return
        s = s.replace(GUARD, "")
        if not s:
            return
        if self.cache_max > 0:
            with self.cache_lock:
                hit = self.cache.get(s)
                if hit is not None:
                    self.cache.move_to_end(s)
                    ids.extend(hit)
                    return
        toks = self.tok.encode(s, add_special_tokens=False).ids
        ids.extend(toks)
        if self.cache_max > 0 and len(toks) <= self.cache_max:
            with self.cache_lock:
                if s not in self.cache:
                    self.cache[s] = toks
                    self.cache_tokens += len(toks)
                    while self.cache_tokens > self.cache_max and self.cache:
                        _, old = self.cache.popitem(last=False)
                        self.cache_tokens -= len(old)


class ToolError(ValueError):
    """A request whose tool fields cannot be used (HTTP 400)."""


# ---- the request ------------------------------------------------------------------------------------------------------

def read_request(p):
    """(tools or None, choice): choice is 'auto', 'none', 'required' or a tool name. Raises ToolError."""
    if p.get("functions") or p.get("function_call"):
        raise ToolError("'functions' and 'function_call' are the old form; send 'tools' and 'tool_choice'")
    tools = p.get("tools") or None
    names = set()
    if tools is not None:
        if not isinstance(tools, list):
            raise ToolError("tools: must be a list")
        for i, t in enumerate(tools):
            f = t.get("function") if isinstance(t, dict) else None
            if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]:
                raise ToolError(f"tools[{i}]: must be {{\"type\": \"function\", \"function\": {{\"name\": ..., \"parameters\": ...}}}}")
            if re.search(r"[<>\s]", f["name"]):
                raise ToolError(f"tools[{i}]: a tool name cannot hold spaces or angle brackets")
            if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
                raise ToolError(f"tools[{i}]: parameters must be a JSON schema object")
            names.add(f["name"])
    ch = p.get("tool_choice")
    if ch is None:
        ch = "auto"
    if isinstance(ch, dict):
        n = (ch.get("function") or {}).get("name") if ch.get("type", "function") == "function" else None
        if not isinstance(n, str):
            raise ToolError("tool_choice: must be auto, none, required or {\"type\": \"function\", \"function\": {\"name\": ...}}")
        if n not in names:
            raise ToolError(f"tool_choice: there is no tool called '{n}' in tools")
        return tools, {"name": n}
    if ch not in ("auto", "none", "required"):
        raise ToolError("tool_choice: must be auto, none, required or a named function")
    if ch == "required" and not tools:
        raise ToolError("tool_choice: 'required' needs tools")
    if ch == "required" and len(names) == 1:
        return tools, {"name": next(iter(names)), "more": True}
    return tools, ch


# ---- argument types ---------------------------------------------------------------------------------------------------

def kinds(s, root, depth=0):
    """The JSON types a parameter schema allows; empty if it does not say."""
    if not isinstance(s, dict) or depth > 8:
        return set()
    ref = s.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        t = root
        for k in ref[2:].split("/"):
            t = t.get(k.replace("~1", "/").replace("~0", "~")) if isinstance(t, dict) else None
        return kinds(t, root, depth + 1)
    t = s.get("type")
    if isinstance(t, str):
        return {t}
    if isinstance(t, list):
        return {x for x in t if isinstance(x, str)}
    names = {bool: "boolean", int: "integer", float: "number", str: "string", list: "array", dict: "object", type(None): "null"}
    if "enum" in s and isinstance(s["enum"], list):
        return {names[type(v)] for v in s["enum"] if type(v) in names}
    if "const" in s:
        return {names.get(type(s["const"]), "string")}
    out = set()
    for k in ("anyOf", "oneOf", "allOf"):
        for x in s.get(k) or []:
            out |= kinds(x, root, depth + 1)
    if not out and "properties" in s:
        out = {"object"}
    if not out and "items" in s:
        out = {"array"}
    return out


def fits(v, ks):
    if isinstance(v, bool):
        return "boolean" in ks
    if isinstance(v, int):
        return bool(ks & {"integer", "number"})
    if isinstance(v, float):
        return "number" in ks
    return {str: "string", list: "array", dict: "object", type(None): "null"}.get(type(v)) in ks


def strict_json(text):
    def no(x):
        raise ValueError(x)
    return json.loads(text, parse_constant=no)


def convert(text, schema, root):
    """The value of one parameter. Text that does not fit its declared type stays a string, for the client to judge."""
    ks = kinds(schema, root)
    if ks == {"string"}:
        return text
    t = text.strip()
    low = {"true": True, "false": False}.get(t.lower())
    if low is not None and "boolean" in ks:
        return low
    if t in ("null", "None") and "null" in ks:
        return None
    try:
        v = strict_json(t)
    except (ValueError, RecursionError):
        return text
    if not ks:  # no type given: numbers, objects, lists, true, false and null as JSON, the rest as text
        return text if isinstance(v, str) else v
    if isinstance(v, float) and v.is_integer() and "integer" in ks and "number" not in ks:
        return int(v)
    if isinstance(v, str) and "string" in ks:
        return text
    return v if fits(v, ks) else text


# ---- the model's text to calls ----------------------------------------------------------------------------------------

P_OPEN = re.compile(r"\s*<parameter=([^<>\n]+)>\n?")
P_CLOSE = re.compile(r"\n?</parameter>\s*(?:<parameter=([^<>\n]+)>|(</function>\s*)\Z)")


def parse_call(body, tools):
    """body: the text between the two marks. (name, arguments, raw parameter texts) or None if it is not a proper call."""
    funcs = {t["function"]["name"]: t["function"] for t in tools}
    m = re.match(r"\s*<function=([^<>\n]+)>", body)
    if not m:
        try:  # {"name": ..., "arguments": {...}}, the form of earlier Qwen models
            v = strict_json(body)
            a = v["arguments"]
            a = strict_json(a) if isinstance(a, str) else a
            return (v["name"], a, None) if v["name"] in funcs and isinstance(a, dict) else None
        except (ValueError, KeyError, TypeError, RecursionError):
            return None
    name = m.group(1).strip()
    if name not in funcs:
        return None
    root = funcs[name].get("parameters") or {}
    props = root.get("properties") if isinstance(root.get("properties"), dict) else {}
    rest = body[m.end():]
    if re.fullmatch(r"\s*</function>\s*", rest):
        return name, {}, {}
    # a value may itself hold "</parameter>" (code about tool calls): the end of a value is the first one that is followed
    # by a parameter the tool has and that has not come yet, or by the end of the call; failing that, by any parameter
    for known in (True, False):
        raw, pos, good = OrderedDict(), 0, False
        while True:
            o = P_OPEN.match(rest, pos)
            if not o:
                break
            key, end = o.group(1).strip(), None
            for c in P_CLOSE.finditer(rest, o.end()):
                nxt = c.group(1) and c.group(1).strip()
                if nxt is None or not known or (nxt != key and nxt not in raw and (nxt in props or not props)):
                    end = c
                    break
            if end is None:
                break
            raw[key] = rest[o.end():max(o.end(), end.start())]
            if end.group(1) is None:
                good = True
                break
            pos = end.start(1) - len("<parameter=")
        if good:
            args = {k: convert(plain(v), props.get(k), root) for k, v in raw.items()}
            return name, args, {k: plain(v) for k, v in raw.items()}
    return None


class Code:
    """Follows Markdown code while text goes by: fenced blocks and inline code."""

    def __init__(self):
        self.fence = None
        self.line = ""

    def feed(self, text):
        parts = text.split("\n")
        for i, s in enumerate(parts):
            self.line += s
            if i < len(parts) - 1:
                m = re.match(r"\s{0,3}(`{3,}|~{3,})(.*)", self.line)
                if m and self.fence is None and "`" not in m.group(2):
                    self.fence = m.group(1)
                elif m and self.fence and m.group(1)[0] == self.fence[0] and len(m.group(1)) >= len(self.fence) and not m.group(2).strip():
                    self.fence = None
                self.line = ""

    def inside(self):
        return self.fence is not None or self.line.count("`") % 2 == 1


class Parser:
    """feed() takes the answer's text piece by piece (marks in it), and gives ('text', str) and ('call', dict) events."""

    def __init__(self, tools):
        self.tools = tools
        self.buf = ""
        self.gap = ""
        self.code = Code()
        self.calls = 0
        self.wrote = ""  # for the history: guarded text, and the control tokens of the calls
        self.whole = True  # False: wrote is not exactly what the model wrote

    def _text(self, s, out):
        if s:
            s = plain(s)
            self.wrote += guard(s)
            self.code.feed(s)
            out.append(("text", s))

    def feed(self, piece, last=False):
        self.buf += piece
        out = []
        while self.buf:
            k = self.buf.find(OPEN)
            if k != 0:  # ordinary text; blank space at its end waits, since in front of a call it is not part of the answer
                head = self.buf if k < 0 else self.buf[:k]
                self.buf = self.buf[len(head):]
                s = (self.gap + head).rstrip()
                self.gap = (self.gap + head)[len(s):]
                self._text(s, out)
                continue
            if self._in_code():
                self._text(self.gap + OPEN, out)
                self.gap, self.buf = "", self.buf[1:]
                continue
            got = self._call(last)
            if got is None:
                break  # not complete yet
            end, call = got
            if call:
                self.calls += 1
                body = self.buf[1:end]
                self.whole &= body.endswith(CLOSE)
                self.wrote += guard(self.gap) + T_OPEN + guard(plain(body[:-1])) + T_CLOSE
                self.code = Code()
                out.append(("call", call))
            else:
                self._text(self.gap + self.buf[:end], out)
            self.gap, self.buf = "", self.buf[end:]
        if last and not self.calls:
            self._text(self.gap, out)
        return out

    def _in_code(self):
        c = Code()
        c.fence, c.line = self.code.fence, self.code.line
        c.feed(self.gap)
        return c.inside()

    def _call(self, last):
        """The call at the start of buf: None (wait), (length, call) or (length, None) if it is only text."""
        b = self.buf
        for balanced in (True, False) if last else (True,):
            for m in re.finditer(CLOSE, b):
                body = b[1:m.start()]
                # a value may hold a whole call (a file about tool calls): its marks come in pairs
                if balanced and body.count(OPEN) > body.count(CLOSE):
                    continue
                r = parse_call(body, self.tools)
                if r:
                    return m.end(), self._make(r)
                if re.match(r"\s*" + OPEN, b[m.end():]):
                    return m.end(), None  # a broken call, and the next one starts
        if last:
            r = parse_call(b[1:], self.tools)  # only the closing mark is missing
            if r:
                return len(b), self._make(r)
            k = b.find(OPEN, 1)
            return (k if k > 0 else len(b)), None
        return None

    @staticmethod
    def _make(r):
        name, args, raw = r
        return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}, "raw": raw}


class Reply:
    """Collects one answer and passes it on: emit('reasoning' | 'content', text) and emit('call', index, call)."""

    def __init__(self, tools=None, emit=None, one=False):
        self.parser = Parser(tools) if tools else None
        self.emit = emit or (lambda *a: None)
        self.one = one  # stop after the first call
        self.reasoning, self.content = "", ""
        self.calls = []

    def text(self, kind, s):
        """Takes a piece from the generator. True: the answer is complete, stop."""
        if kind == "reasoning":
            s = plain(s)
            self.reasoning += s
            self.emit("reasoning", s)
            return False
        if not self.parser:
            s = plain(s)
            self.content += s
            self.emit("content", s)
            return False
        return self._events(self.parser.feed(s))

    def _events(self, ev):
        for kind, x in ev:
            if self.one and self.calls:
                return True
            if kind == "text":
                self.content += x
                self.emit("content", x)
            else:
                self.calls.append(x)
                self.emit("call", len(self.calls) - 1, public(x))
        return bool(self.one and self.calls)

    def finish(self, finish):
        """The finish reason to report."""
        if self.parser and not (self.one and self.calls):
            self._events(self.parser.feed("", True))
        if self.calls:
            HISTORY.add(self)
            if finish == "stop":
                return "tool_calls"
        return finish

    def message(self):
        m = {"role": "assistant", "content": self.content if self.content or not self.calls else None}
        if self.reasoning:
            m["reasoning_content"] = self.reasoning
        if self.calls:
            m["tool_calls"] = [public(c) for c in self.calls]
        return m


def public(c):
    return {"id": c["id"], "type": "function", "function": dict(c["function"])}


# ---- the history back into the prompt ---------------------------------------------------------------------------------

class History:
    """What the model wrote for recent calls, by call id. A client that sends a call back unchanged gets the model's own text
    in the prompt again, down to the last space, so the engine can continue from the tokens it already has."""

    def __init__(self, limit=4096):
        self.limit = limit
        self.lock = threading.Lock()
        self.by_id = OrderedDict()

    def add(self, reply):
        r = {"content": reply.content, "wrote": reply.parser.wrote if reply.parser.whole and not reply.one else None, "calls": [(c["id"], c["function"]["name"], json.loads(
            c["function"]["arguments"]), c["raw"]) for c in reply.calls]}
        with self.lock:
            for i, c in enumerate(reply.calls):
                self.by_id[c["id"]] = (r, i)
            while len(self.by_id) > self.limit:
                self.by_id.popitem(last=False)

    def get(self, cid):
        with self.lock:
            return self.by_id.get(cid)


HISTORY = History()


def text_of(content):
    if isinstance(content, list) and all(isinstance(x, dict) and x.get("type") == "text" for x in content):
        return "".join(x.get("text") or "" for x in content)
    return content


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


TEXT = ("content", "reasoning_content", "reasoning")  # the fields of a message that the template prints


def history(messages):
    """The request's messages as the chat template needs them: arguments as objects, tool results in the order of their calls,
    the model's own text for calls it made here, and all text guarded. Raises ToolError."""
    if not isinstance(messages, list) or not messages:
        raise ToolError("messages: must be a list with at least one message")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ToolError(f"messages[{i}]: must be an object with a role")
        if m["role"] not in ("system", "developer", "user", "assistant", "tool"):
            raise ToolError(f"messages[{i}]: the role '{m['role']}' is not supported (system, developer, user, assistant, tool)")
        c = m.get("content")
        for part in c if isinstance(c, list) else []:
            if not isinstance(part, (dict, str)) or (isinstance(part, dict) and part.get("type") not in
                                                     ("text", "image", "image_url", "video", "video_url")):
                raise ToolError(f"messages[{i}]: only text and images are supported, no {part.get('type') if isinstance(part, dict) else type(part).__name__}")
        if not m.get("tool_calls"):
            out.append({k: guard(v) if k in TEXT else v for k, v in m.items() if k != "tool_calls"})
            continue
        if not isinstance(m["tool_calls"], list):
            raise ToolError(f"messages[{i}].tool_calls: must be a list")
        calls = []
        for j, t in enumerate(m["tool_calls"]):
            f = t.get("function") if isinstance(t, dict) else None
            if not isinstance(f, dict) or not isinstance(f.get("name"), str):
                raise ToolError(f"messages[{i}].tool_calls[{j}]: must have a function with a name")
            a = f.get("arguments")
            if isinstance(a, str):
                try:
                    a = json.loads(a) if a.strip() else {}
                except ValueError as e:
                    raise ToolError(f"messages[{i}].tool_calls[{j}].function.arguments: not valid JSON ({e})")
            if a is None:
                a = {}
            if not isinstance(a, dict):
                raise ToolError(f"messages[{i}].tool_calls[{j}].function.arguments: must be a JSON object")
            calls.append((t.get("id"), f["name"], a))
        out.append(dict({k: guard(v) if k in TEXT else v for k, v in m.items()}, **recall(m, calls), _ids=[c[0] for c in calls]))
    return in_order(out)


def recall(m, calls):
    """The message's content and tool_calls, as the model wrote them if it wrote them here."""
    known = [HISTORY.get(c[0]) for c in calls]
    hit = [k is not None and k[0]["calls"][k[1]][1] == c[1] and same(k[0]["calls"][k[1]][2], c[2]) for k, c in zip(known, calls)]
    if all(hit):
        r = known[0][0]
        whole = all(k[0] is r and k[1] == i for i, k in enumerate(known)) and len(calls) == len(r["calls"])
        if whole and r["wrote"] is not None and (text_of(m.get("content")) or "").strip() == r["content"].strip():
            return {"content": r["wrote"], "tool_calls": None}
    return {"content": guard(m.get("content")), "tool_calls": [{"id": c[0], "type": "function", "function": {
        "name": guard(c[1]), "arguments": guard((known[i][0]["calls"][known[i][1]][3] if hit[i] else None) or c[2])}} for i, c in enumerate(calls)]}


def in_order(messages):
    """Each run of tool results in the order of the calls they answer (as the template does when it sees the calls)."""
    out, ids, i = [], [], 0
    while i < len(messages):
        m = messages[i]
        if m["role"] != "tool":
            if m["role"] == "assistant":
                ids = [str(x) for x in m.get("_ids", []) if x is not None]
            out.append({k: v for k, v in m.items() if k != "_ids" and not (k == "tool_calls" and v is None)})
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        run = messages[i:j]
        if all(x.get("tool_call_id") is not None and str(x["tool_call_id"]) in ids for x in run):
            run = sorted(run, key=lambda x: ids.index(str(x["tool_call_id"])))
        out += run
        i = j
    return out
