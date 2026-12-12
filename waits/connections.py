"""Connections to hosted models (Anthropic, OpenAI, Gemini, Grok, ...) and search APIs, plus the key that
outside agents use to reach models served by Waits.

Keys are kept on this computer only, in connections.json in the data folder, encrypted with Windows DPAPI
(readable only by this Windows user). They are never sent back to the page: the UI only learns whether a key is
set. A workflow names a connection by id; the address a key is sent to comes from the saved connection, never
from the workflow, so a shared workflow file can't redirect your key somewhere else.

Claude is called through the official `anthropic` SDK. Everything else speaks the OpenAI-compatible
chat-completions API, which OpenAI, Gemini, xAI, OpenRouter, Groq, Mistral, DeepSeek, Together, Nous Portal,
Ollama, LM Studio and vLLM all offer.
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

from .paths import DATA_DIR

STORE = DATA_DIR / "connections.json"
_LOCK = threading.RLock()

# kind: "anthropic" (Messages API via the SDK), "openai" (chat completions), "brave" / "tavily" (web search for agents)
PRESETS: dict[str, dict] = {
    "anthropic": {"name": "Anthropic (Claude)", "kind": "anthropic", "base_url": "https://api.anthropic.com",
                  "env": ["ANTHROPIC_API_KEY"], "default_model": "claude-opus-5-5",
                  "note": "Leave the key empty to use ANTHROPIC_API_KEY or an 'ant auth login' sign-in on this computer."},
    "openai": {"name": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1", "env": ["OPENAI_API_KEY"]},
    "gemini": {"name": "Google Gemini", "kind": "openai",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]},
    "xai": {"name": "xAI Grok", "kind": "openai", "base_url": "https://api.x.ai/v1", "env": ["XAI_API_KEY"]},
    "openrouter": {"name": "OpenRouter", "kind": "openai", "base_url": "https://openrouter.ai/api/v1",
                   "env": ["OPENROUTER_API_KEY"], "note": "One key for hundreds of models, including Hermes."},
    "nous": {"name": "Nous Portal (Hermes)", "kind": "openai", "base_url": "https://inference-api.nousresearch.com/v1",
             "env": ["NOUS_API_KEY"]},
    "groq": {"name": "Groq", "kind": "openai", "base_url": "https://api.groq.com/openai/v1", "env": ["GROQ_API_KEY"]},
    "mistral": {"name": "Mistral", "kind": "openai", "base_url": "https://api.mistral.ai/v1", "env": ["MISTRAL_API_KEY"]},
    "deepseek": {"name": "DeepSeek", "kind": "openai", "base_url": "https://api.deepseek.com/v1", "env": ["DEEPSEEK_API_KEY"]},
    "together": {"name": "Together AI", "kind": "openai", "base_url": "https://api.together.xyz/v1",
                 "env": ["TOGETHER_API_KEY"]},
    "ollama": {"name": "Ollama (this computer)", "kind": "openai", "base_url": "http://127.0.0.1:11434/v1", "env": [],
               "no_key": True},
    "lmstudio": {"name": "LM Studio (this computer)", "kind": "openai", "base_url": "http://127.0.0.1:1234/v1",
                 "env": [], "no_key": True},
    "brave": {"name": "Brave Search", "kind": "brave", "base_url": "https://api.search.brave.com/res/v1/web/search",
              "env": ["BRAVE_API_KEY"], "note": "Web search for agents on non-Claude models."},
    "tavily": {"name": "Tavily", "kind": "tavily", "base_url": "https://api.tavily.com/search", "env": ["TAVILY_API_KEY"],
               "note": "Web search for agents on non-Claude models."},
    "huggingface": {"name": "Hugging Face", "kind": "hf", "base_url": "https://huggingface.co",
                    "env": ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"],
                    "note": "A write token for Push to Hub. Without one, Waits uses your 'hf auth login' sign-in."},
}
KINDS = ("anthropic", "openai", "brave", "tavily", "hf")
CHAT_KINDS = ("anthropic", "openai")


# ------------------------------------------------------------------ secret storage
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def _dpapi(data: bytes, protect: bool) -> bytes:
        buf = ctypes.create_string_buffer(data, len(data))
        src = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        dst = _Blob()
        crypt32 = ctypes.windll.crypt32
        fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
        args = (ctypes.byref(src), ctypes.c_wchar_p("Waits") if protect else None, None, None, None, 0x1, ctypes.byref(dst))
        if not fn(*args):
            raise ctypes.WinError()
        try:
            return ctypes.string_at(dst.pbData, dst.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(dst.pbData)

    def _seal(secret: str) -> str:
        return "dpapi:" + base64.b64encode(_dpapi(secret.encode(), True)).decode()

    def _open(sealed: str) -> str:
        if sealed.startswith("dpapi:"):
            return _dpapi(base64.b64decode(sealed[6:]), False).decode()
        return base64.b64decode(sealed.split(":", 1)[1]).decode()
else:  # no DPAPI: the file is readable by this user only
    def _seal(secret: str) -> str:
        return "b64:" + base64.b64encode(secret.encode()).decode()

    def _open(sealed: str) -> str:
        return base64.b64decode(sealed.split(":", 1)[1]).decode()


def _load() -> dict:
    with _LOCK:
        if STORE.exists():
            try:
                return json.loads(STORE.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"connections": {}}


def _save(data: dict):
    with _LOCK:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STORE.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        # created readable by this user only (off Windows this is the keys' only protection)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1))
        os.replace(tmp, STORE)


# ------------------------------------------------------------------ connections
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


def _check_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError("The address must start with http:// or https://")
    return url


def get(conn_id: str) -> dict:
    """A connection's settings (without its key)."""
    conn_id = (conn_id or "").strip()
    saved = _load()["connections"].get(conn_id, {})
    if conn_id in PRESETS:
        c = {**PRESETS[conn_id], "id": conn_id, "preset": True}
        if saved.get("base_url"):
            c["base_url"] = saved["base_url"]
    elif saved:
        c = {"id": conn_id, "preset": False, "name": saved.get("name", conn_id), "kind": saved["kind"],
             "base_url": saved["base_url"], "env": [], "no_key": not saved.get("key")}
    else:
        raise KeyError(f"No connection called {conn_id!r}. Add it in the Connections panel.")
    c["_sealed"] = saved.get("key")
    return c


def key_for(c: dict) -> tuple[str | None, str]:
    """(key, where it came from). Key may be None (Anthropic then falls back to the SDK's own credentials)."""
    if c.get("_sealed"):
        return _open(c["_sealed"]), "saved"
    for var in c.get("env", []):
        if os.environ.get(var):
            return os.environ[var], var
    return None, ""


def list_all() -> list[dict]:
    data = _load()["connections"]
    out = []
    for cid in list(PRESETS) + [k for k in data if k not in PRESETS]:
        c = get(cid)
        _, src = key_for(c)
        if src == "saved":
            status = "Key saved"
        elif src:
            status = f"From {src}"
        elif c.get("no_key"):
            status = "No key needed"
        elif c["kind"] == "anthropic":
            status = "Uses ant sign-in if present"
        else:
            status = "Not set up"
        out.append({"id": cid, "name": c["name"], "kind": c["kind"], "base_url": c["base_url"], "preset": c["preset"],
                    "status": status, "ready": bool(src) or bool(c.get("no_key")), "note": c.get("note", ""),
                    "default_model": c.get("default_model", ""), "env": c.get("env", [])})
    return out


def save(conn_id: str | None, name: str = "", kind: str = "openai", base_url: str = "", key: str | None = None) -> str:
    """Create or update a connection. key=None keeps the saved key; key="" removes it."""
    with _LOCK:
        data = _load()
        conns = data.setdefault("connections", {})
        if conn_id in PRESETS:
            entry = conns.setdefault(conn_id, {})
            if base_url and _check_url(base_url) != PRESETS[conn_id]["base_url"]:
                entry["base_url"] = _check_url(base_url)
        else:
            if not conn_id:
                slug = re.sub(r"[^a-z0-9]+", "-", (name or "custom").lower()).strip("-")[:30] or "custom"
                conn_id = slug if slug not in PRESETS and slug not in conns else f"{slug}-{secrets.token_hex(2)}"
            if not _ID.match(conn_id):
                raise ValueError("Connection ids use lowercase letters, digits and dashes")
            if kind not in KINDS:
                raise ValueError(f"Unknown connection type {kind!r}")
            entry = conns.setdefault(conn_id, {})
            entry.update({"name": (name or conn_id).strip()[:60], "kind": kind,
                          "base_url": _check_url(base_url or entry.get("base_url", ""))})
        if key is not None:
            key = key.strip()
            if key:
                entry["key"] = _seal(key)
            else:
                entry.pop("key", None)
        if conn_id in PRESETS and not entry:
            conns.pop(conn_id, None)
        _save(data)
        return conn_id


def remove(conn_id: str):
    with _LOCK:
        data = _load()
        data.get("connections", {}).pop(conn_id, None)
        _save(data)


def serve_key(rotate: bool = False) -> str:
    """The key outside agents send (as a Bearer token) to use models served by Waits."""
    with _LOCK:
        data = _load()
        if rotate or not data.get("serve_key"):
            data["serve_key"] = _seal("waits-" + secrets.token_urlsafe(24))
            _save(data)
        return _open(data["serve_key"])


# ------------------------------------------------------------------ calling models
@dataclass(frozen=True)
class LLMRef:
    """A hosted model as it flows through the graph: which connection, which model, how hard it thinks."""
    connection: str
    model: str
    effort: str = "default"

    @property
    def key(self) -> str:
        return f"llm:{self.connection}:{self.model}:{self.effort}"

    def describe(self) -> dict:
        c = get(self.connection)
        return {"connection": self.connection, "provider": c["name"], "kind": c["kind"], "model": self.model,
                "effort": self.effort}


# Models where Anthropic can rerun a declined request on another model inside the same call.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def anthropic_client(c: dict):
    import anthropic

    key, _ = key_for(c)
    kw = {"max_retries": 2, "timeout": 600.0}
    if c["base_url"].rstrip("/") != PRESETS["anthropic"]["base_url"]:
        kw["base_url"] = c["base_url"]
    return anthropic.Anthropic(api_key=key, **kw) if key else anthropic.Anthropic(**kw)


def anthropic_create(client, ref: LLMRef, **kw):
    """messages.create with Waits' defaults: effort if chosen, and refusal fallbacks on models that support them."""
    if ref.effort and ref.effort != "default":
        kw["output_config"] = {**kw.get("output_config", {}), "effort": ref.effort}
    if ref.model in _FALLBACK_MODELS:
        return client.beta.messages.create(model=ref.model, betas=[FALLBACK_BETA], fallbacks="default", **kw)
    return client.messages.create(model=ref.model, **kw)


def http_json(url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", "User-Agent": "waits-desktop",
                                          **(headers or {})}, method="POST" if body is not None else "GET")
    try:
        # Bandit B310 reviewed: http(s) only; the address comes from a saved connection (_check_url) or a preset
        with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310
            return json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:800]
        try:
            j = json.loads(detail)
            err = j.get("error", j)
            detail = err.get("message", detail) if isinstance(err, dict) else str(err)
        except ValueError:
            pass
        raise RuntimeError(f"{e.code} from {urlsplit(url).hostname}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Couldn't reach {urlsplit(url).hostname}: {e.reason}") from None


def openai_headers(c: dict) -> dict:
    key, _ = key_for(c)
    h = {"Authorization": f"Bearer {key}"} if key else {}
    if c["id"] == "openrouter":
        h.update({"HTTP-Referer": "https://waits.build", "X-Title": "Waits"})
    return h


def openai_chat(c: dict, body: dict) -> dict:
    if not key_for(c)[0] and not c.get("no_key"):
        raise RuntimeError(f"{c['name']} has no API key. Add one in the Connections panel"
                           + (f" or set {c['env'][0]}." if c.get("env") else "."))
    return http_json(c["base_url"] + "/chat/completions", body, openai_headers(c))


def list_models(conn_id: str) -> list[str]:
    c = get(conn_id)
    if c["kind"] == "anthropic":
        client = anthropic_client(c)
        return sorted(m.id for m in client.models.list(limit=100))
    if c["kind"] == "openai":
        j = http_json(c["base_url"] + "/models", None, openai_headers(c), timeout=30)
        return sorted(m["id"] for m in j.get("data", []) if isinstance(m, dict) and m.get("id"))
    if c["kind"] in ("brave", "tavily"):
        web_search(conn_id, "waits node graph", 1)
        return []
    if c["kind"] == "hf":
        from huggingface_hub import HfApi

        who = HfApi().whoami(token=hf_token())
        return [f"signed in as {who.get('name', '?')}"]
    raise ValueError(c["kind"])


def hf_token() -> str | None:
    """A Hugging Face token: the Hugging Face connection's key, else HF_TOKEN, else the 'hf auth login' sign-in."""
    key, _ = key_for(get("huggingface"))
    if key:
        return key
    from huggingface_hub import get_token

    return get_token()


def chat(ref: LLMRef, prompt: str, system: str = "", max_tokens: int = 4000) -> dict:
    """One question, one answer."""
    c = get(ref.connection)
    if c["kind"] == "anthropic":
        client = anthropic_client(c)
        kw = {"max_tokens": int(max_tokens), "messages": [{"role": "user", "content": prompt}]}
        if system.strip():
            kw["system"] = system
        r = anthropic_create(client, ref, **kw)
        text = "".join(b.text for b in r.content if b.type == "text")
        return {"text": text, "model": r.model, "stop": r.stop_reason,
                "refusal": (getattr(getattr(r, "stop_details", None), "explanation", None) if r.stop_reason == "refusal" else None),
                "in_tokens": r.usage.input_tokens, "out_tokens": r.usage.output_tokens}
    if c["kind"] == "openai":
        msgs = ([{"role": "system", "content": system}] if system.strip() else []) + [{"role": "user", "content": prompt}]
        j = openai_chat(c, {"model": ref.model, "messages": msgs, "max_tokens": int(max_tokens)})
        ch = (j.get("choices") or [{}])[0]
        u = j.get("usage") or {}
        return {"text": (ch.get("message") or {}).get("content") or "", "model": j.get("model", ref.model),
                "stop": ch.get("finish_reason"), "refusal": (ch.get("message") or {}).get("refusal"),
                "in_tokens": u.get("prompt_tokens"), "out_tokens": u.get("completion_tokens")}
    raise ValueError(f"{c['name']} is a search connection, not a model")


def search_connection() -> str | None:
    """The first ready web-search connection, for agents on non-Claude models."""
    for cid in ("brave", "tavily"):
        if key_for(get(cid))[0]:
            return cid
    for c in list_all():
        if c["kind"] in ("brave", "tavily") and c["ready"]:
            return c["id"]
    return None


def web_search(conn_id: str, query: str, n: int = 5) -> list[dict]:
    c = get(conn_id)
    key, _ = key_for(c)
    if not key:
        raise RuntimeError(f"{c['name']} has no API key")
    n = max(1, min(int(n), 10))
    if c["kind"] == "brave":
        from urllib.parse import urlencode
        j = http_json(c["base_url"] + "?" + urlencode({"q": query, "count": n}), None,
                      {"X-Subscription-Token": key, "Accept": "application/json"}, timeout=30)
        return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": re.sub(r"<[^>]+>", "", r.get("description", ""))}
                for r in (j.get("web") or {}).get("results", [])[:n]]
    if c["kind"] == "tavily":
        j = http_json(c["base_url"], {"query": query, "max_results": n}, {"Authorization": f"Bearer {key}"}, timeout=30)
        return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")[:400]}
                for r in j.get("results", [])[:n]]
    raise ValueError(f"{c['name']} is not a search connection")
