"""Serve edited local models over an OpenAI-compatible API, so agent frameworks (Hermes Agent, OpenAI Agents SDK,
LangChain, any OpenAI client) can use them:

    base_url = http://127.0.0.1:<port>/v1      api_key = the Waits serve key (Connections panel)

A Serve Model node publishes the edited model wired into it under a name, for as long as Waits runs. Any downloaded
Hugging Face model can also be asked for by its id, unedited.

The endpoint answers only on this computer (loopback Host, no cross-site Origin) and only with the serve key, which
is separate from the per-launch token the Waits window uses.
"""
from __future__ import annotations

import threading
import time
import uuid

import torch

from .ops import ModelSpec, materialize

_SERVED: dict[str, dict] = {}
_LOCK = threading.Lock()


def publish(name: str, spec: ModelSpec) -> str:
    name = "waits/" + (name.strip().strip("/") or "edited")
    with _LOCK:
        _SERVED[name] = {"spec": spec, "since": int(time.time())}
    return name


def served() -> list[dict]:
    with _LOCK:
        return [{"id": k, "base": v["spec"].base, "edits": len(v["spec"].ops), "since": v["since"]}
                for k, v in _SERVED.items()]


def _resolve(model: str) -> ModelSpec:
    with _LOCK:
        if model in _SERVED:
            return _SERVED[model]["spec"]
    if model.startswith("waits/"):
        raise KeyError(f"No served model called {model!r}. Run its Serve Model node first.")
    if model not in downloaded():  # only models already on disk: a request mustn't start a big download
        raise KeyError(f"{model!r} isn't served or downloaded. Serve an edited model with a Serve Model node.")
    return ModelSpec(model)


def downloaded() -> list[str]:
    try:
        from huggingface_hub import scan_cache_dir

        return sorted(r.repo_id for r in scan_cache_dir().repos if r.repo_type == "model")
    except Exception:  # noqa: BLE001  (no cache yet)
        return []


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # [{"type": "text", "text": ...}, ...]
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def complete(req: dict) -> dict:
    """OpenAI chat.completions for one served model (no tool calling: these are small local models)."""
    spec = _resolve(str(req.get("model", "")))
    msgs = [{"role": m.get("role", "user") if m.get("role") in ("system", "user", "assistant") else "user",
             "content": _text(m.get("content"))} for m in req.get("messages") or [] if isinstance(m, dict)]
    if not msgs:
        raise ValueError("messages is empty")
    max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 256)
    max_new = max(1, min(max_new, 2048))
    temperature = float(req.get("temperature") if req.get("temperature") is not None else 0.7)
    top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)
    stops = req.get("stop") or []
    stops = [stops] if isinstance(stops, str) else [s for s in stops if isinstance(s, str) and s][:4]

    with materialize(spec) as lm:
        tok = lm.tokenizer
        if getattr(tok, "chat_template", None):
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001  (some templates reject a system turn: fold it into the first user turn)
                sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
                rest = [m for m in msgs if m["role"] != "system"]
                if sys_txt and rest:
                    rest[0] = {**rest[0], "content": sys_txt + "\n\n" + rest[0]["content"]}
                text = tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)
            ids = tok(text, add_special_tokens=False)["input_ids"]
        else:
            ids = tok("\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:")["input_ids"]
        inp = torch.tensor([ids], device=lm.device)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        if temperature > 0:
            torch.manual_seed(int(req.get("seed") or 0))
            kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = lm.model.generate(inp, attention_mask=torch.ones_like(inp), **kw)
        new = out[0, len(ids):].tolist()
        answer = tok.decode(new, skip_special_tokens=True)
    finish = "length" if len(new) >= max_new else "stop"
    for s in stops:
        if s in answer:
            answer, finish = answer[:answer.index(s)], "stop"
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model"), "system_fingerprint": spec.key[:16],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(new), "total_tokens": len(ids) + len(new)}}


def stream_chunks(resp: dict):
    """The same answer as server-sent events, for clients that ask for stream=true."""
    import json

    base = {k: resp[k] for k in ("id", "created", "model", "system_fingerprint")} | {"object": "chat.completion.chunk"}
    text = resp["choices"][0]["message"]["content"]
    yield "data: " + json.dumps(base | {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}) + "\n\n"
    for i in range(0, len(text), 24):
        yield "data: " + json.dumps(base | {"choices": [{"index": 0, "delta": {"content": text[i:i + 24]}, "finish_reason": None}]}) + "\n\n"
    yield "data: " + json.dumps(base | {"choices": [{"index": 0, "delta": {}, "finish_reason": resp["choices"][0]["finish_reason"]}],
                                        "usage": resp["usage"]}) + "\n\n"
    yield "data: [DONE]\n\n"
