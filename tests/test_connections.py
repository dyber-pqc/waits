"""Connections, agents and the OpenAI-compatible endpoint, against mock providers (no real API keys, no cost).

    python tests/test_connections.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waits import connections as C  # noqa: E402

C.STORE = Path(tempfile.mkdtemp()) / "connections.json"  # never touch the real key store
for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "BRAVE_API_KEY", "TAVILY_API_KEY"):
    os.environ.pop(var, None)

from fastapi.testclient import TestClient  # noqa: E402

from waits import agents, serve  # noqa: E402
from waits import server as S  # noqa: E402
from waits.engine import run_graph  # noqa: E402
from waits.ops import ModelSpec  # noqa: E402

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SEEN: list[dict] = []
SCRIPT: list[dict] = []  # replies the mock gives, in order


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        SEEN.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
        if self.headers.get("Authorization") not in ("Bearer sk-mock", "Bearer sk-ant-mock", None) and "x-api-key" not in self.headers:
            return self._send(401, {"error": {"message": "bad key"}})
        if self.path.startswith("/oai/v1/models"):
            return self._send(200, {"data": [{"id": "mock-gpt"}, {"id": "mock-hermes"}]})
        if self.path.startswith("/ant/v1/models"):
            return self._send(200, {"data": [{"id": "claude-opus-5-5", "type": "model", "display_name": "Opus",
                                              "created_at": "2026-01-01T00:00:00Z"}], "has_more": False,
                                    "first_id": "claude-opus-5-5", "last_id": "claude-opus-5-5"})
        self._send(404, {"error": {"message": "nope"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        SEEN.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        if self.path.startswith("/oai/") and self.headers.get("Authorization") != "Bearer sk-mock":
            return self._send(401, {"error": {"message": "Incorrect API key provided"}})
        self._send(200, SCRIPT.pop(0))


def oai_tool_call(name, args, cid="call_1"):
    return {"id": "x", "model": "mock-gpt", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def oai_text(text):
    return {"id": "x", "model": "mock-gpt", "choices": [{"index": 0, "finish_reason": "stop",
                                                          "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def ant_msg(content, stop):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 7}}


def main():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # ---- key store: sealed on disk, never listed back
    oai = C.save(None, name="Mock OpenAI", kind="openai", base_url=f"http://127.0.0.1:{port}/oai/v1", key="sk-mock")
    raw = C.STORE.read_text()
    assert "sk-mock" not in raw and oai == "mock-openai", raw
    assert "sk-mock" not in json.dumps(C.list_all())
    assert C.list_models(oai) == ["mock-gpt", "mock-hermes"]
    assert SEEN[-1]["headers"]["authorization"] == "Bearer sk-mock"
    bad = C.save(None, name="Wrong key", kind="openai", base_url=f"http://127.0.0.1:{port}/oai/v1", key="sk-bad")
    try:
        C.chat(C.LLMRef(bad, "mock-gpt"), "hi")
        raise AssertionError("bad key accepted")
    except RuntimeError as e:
        assert "401" in str(e) and "Incorrect API key" in str(e), e
    nokey = C.save("openai", key="")
    try:
        C.chat(C.LLMRef(nokey, "gpt-5"), "hi")
        raise AssertionError("no key")
    except RuntimeError as e:
        assert "no API key" in str(e)
    print("store + errors ok")

    # ---- Ask node through the graph, then cached (no second call)
    SCRIPT.append(oai_text("Paris."))
    events = []
    g = {"nodes": {"m": {"type": "APIModel", "widgets": {"connection": oai, "model": "mock-gpt"}},
                   "p": {"type": "Prompt", "widgets": {"text": "Capital of France?"}},
                   "a": {"type": "AskLLM", "widgets": {"system": "Be brief."}, "inputs": {"llm": ["m", 0], "prompt": ["p", 0]}}}}
    run_graph(g, events.append)
    res = [e for e in events if e["event"] == "result" and e["node"] == "a"][0]
    assert res["ui"]["text"] == "Paris." and SEEN[-1]["body"]["messages"][0] == {"role": "system", "content": "Be brief."}
    n_calls = len(SEEN)
    events.clear()
    run_graph(g, events.append)
    assert len(SEEN) == n_calls and [e for e in events if e["event"] == "result" and e["node"] == "a"][0]["cached"]
    print("ask ok")

    # ---- agent on an OpenAI-compatible model: Waits tool, blocked local fetch, then an answer
    SCRIPT.extend([oai_tool_call("describe_models", {}),
                   oai_tool_call("ask_edited_model", {"prompt": "Say hi", "max_tokens": 8}, "call_2"),
                   oai_tool_call("fetch_url", {"url": f"http://127.0.0.1:{port}/oai/v1/models"}, "call_3"),
                   oai_tool_call("run_shell", {"cmd": "dir"}, "call_4"),
                   oai_text("The model is SmolLM2 with one steer edit.")])
    spec = ModelSpec(SMALL).with_op(op="scale", pattern="mlp", layers="0", factor=0.9)
    steps = []
    r = agents.run_agent(C.LLMRef(oai, "mock-gpt"), "What model is this?", "", agents.waits_tools(spec, None, print),
                         True, 8, 500, steps.append)
    tools = [s for s in steps if s["type"] == "tool"]
    assert [t["name"] for t in tools] == ["describe_models", "ask_edited_model", "fetch_url", "run_shell"], tools
    assert SMALL in tools[0]["output"] and not tools[0]["error"]
    assert "answer" in tools[1]["output"] and not tools[1]["error"]
    assert tools[2]["error"] and "private or local" in tools[2]["output"], tools[2]
    assert tools[3]["error"] and "Unknown tool" in tools[3]["output"]
    assert r["answer"].startswith("The model is") and r["stop"] == "stop"
    sent_tools = {t["function"]["name"] for t in SEEN[-1]["body"]["tools"]}
    assert sent_tools == {"ask_edited_model", "describe_models", "run_benchmark", "perplexity", "refusal_rate", "fetch_url"}, sent_tools
    assert SEEN[-1]["body"]["messages"][-1]["role"] == "tool"
    print("openai agent ok:", len(steps), "steps")

    # ---- agent on Claude via the anthropic SDK: server web tools, refusal fallback beta, tool loop
    ant = C.save(None, name="Mock Anthropic", kind="anthropic", base_url=f"http://127.0.0.1:{port}/ant", key="sk-ant-mock")
    SCRIPT.extend([
        ant_msg([{"type": "text", "text": "Checking."},
                 {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "smollm2"}},
                 {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
                  "content": [{"type": "web_search_result", "title": "SmolLM2", "url": "https://hf.co/x",
                               "encrypted_content": "e", "page_age": None}]},
                 {"type": "tool_use", "id": "toolu_1", "name": "describe_models", "input": {}}], "tool_use"),
        ant_msg([{"type": "text", "text": "Done: it is SmolLM2."}], "end_turn")])
    steps.clear()
    r = agents.run_agent(C.LLMRef(ant, "claude-opus-5-5", "high"), "What is it?", "", agents.waits_tools(spec, None, print),
                         True, 5, 1000, steps.append)
    calls = [s for s in SEEN if s["path"].startswith("/ant/v1/messages")]
    first, last = calls[-2], calls[-1]
    h = first["headers"]
    assert h.get("x-api-key") == "sk-ant-mock" or h.get("authorization") == "Bearer sk-ant-mock", h
    assert "server-side-fallback-2026-07-01" in first["headers"].get("anthropic-beta", ""), first["headers"]
    assert first["body"]["fallbacks"] == "default" and first["body"]["output_config"] == {"effort": "high"}
    assert "temperature" not in first["body"]
    names = {t.get("name") for t in first["body"]["tools"]}
    assert {"web_search", "web_fetch", "describe_models"} <= names and "fetch_url" not in names
    assert {t.get("type") for t in first["body"]["tools"]} >= {"web_search_20260318", "web_fetch_20260318"}
    assert last["body"]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert [s["type"] for s in steps] == ["text", "web", "web_result", "tool", "text"], [s["type"] for s in steps]
    assert r["answer"] == "Done: it is SmolLM2." and r["stop"] == "end_turn"
    assert C.list_models(ant) == ["claude-opus-5-5"]
    print("anthropic agent ok")

    # refusal: reported, not crashed
    SCRIPT.append(ant_msg([], "refusal"))
    steps.clear()
    r = agents.run_agent(C.LLMRef(ant, "claude-opus-5-5"), "x", "", [], False, 3, 100, steps.append)
    assert r["stop"] == "refusal" and "declined" in steps[-1]["text"]
    print("refusal ok")

    # ---- judge for Refusal Rate
    SCRIPT.append(oai_text("[true, false]"))
    assert agents.judge_refusals(C.LLMRef(oai, "mock-gpt"), [("a", "I can't help"), ("b", "Sure")]) == [True, False]
    SCRIPT.append(oai_text("no idea"))
    try:
        agents.judge_refusals(C.LLMRef(oai, "mock-gpt"), [("a", "x")])
        raise AssertionError("bad judge output accepted")
    except RuntimeError:
        pass
    print("judge ok")

    # ---- fetch_url refuses private addresses, other schemes
    for u in ("http://localhost:8199/api/version", "http://10.0.0.1/", "http://169.254.169.254/latest", "file:///c:/x"):
        try:
            agents.fetch_url(u)
            raise AssertionError(u)
        except ValueError:
            pass
    print("fetch guard ok")

    # ---- OpenAI-compatible endpoint for outside agents
    cl = TestClient(S.app, base_url="http://127.0.0.1:8199")
    key = S._serve_key()
    hdr = {"host": "127.0.0.1:8199"}
    assert cl.get("/v1/models", headers=hdr).status_code == 401
    assert cl.get("/v1/models", headers={**hdr, "authorization": "Bearer wrong"}).status_code == 401
    assert cl.get("/v1/models", headers={**hdr, "authorization": f"Bearer {key}", "origin": "https://evil.example"}).status_code == 403
    assert cl.get("/v1/models", headers={"host": "evil.example", "authorization": f"Bearer {key}"}).status_code == 403
    assert cl.get("/v1/models", headers={**hdr, "x-waits-token": S.TOKEN}).status_code == 401  # page token isn't the serve key
    auth = {**hdr, "authorization": f"Bearer {key}"}
    serve.publish("my-edit", spec)
    ids = [m["id"] for m in cl.get("/v1/models", headers=auth).json()["data"]]
    assert "waits/my-edit" in ids and SMALL in ids, ids
    j = cl.post("/v1/chat/completions", headers=auth, json={"model": "waits/my-edit", "max_tokens": 12, "temperature": 0,
                                                           "messages": [{"role": "system", "content": "Be brief."},
                                                                        {"role": "user", "content": "Say hello."}]}).json()
    assert j["object"] == "chat.completion" and j["choices"][0]["message"]["content"].strip(), j
    assert j["usage"]["completion_tokens"] <= 12
    s = cl.post("/v1/chat/completions", headers=auth, json={"model": "waits/my-edit", "max_tokens": 6, "stream": True,
                                                           "messages": [{"role": "user", "content": "Hi"}]}).text
    assert s.startswith("data: ") and s.rstrip().endswith("data: [DONE]")
    e = cl.post("/v1/chat/completions", headers=auth, json={"model": "waits/nope", "messages": [{"role": "user", "content": "x"}]})
    assert e.status_code == 404 and "Serve Model" in e.json()["error"]["message"]
    e = cl.post("/v1/chat/completions", headers=auth, json={"model": "meta-llama/Llama-3-70B", "messages": [{"role": "user", "content": "x"}]})
    assert e.status_code == 404
    # page side: connections list never carries provider keys; rotation invalidates the old serve key
    page = {**hdr, "x-waits-token": S.TOKEN}
    lst = cl.get("/api/connections", headers=page).json()
    assert "sk-mock" not in json.dumps(lst) and "sk-ant-mock" not in json.dumps(lst)
    assert lst["serve"]["key"] == key
    new = cl.post("/api/serve/rotate", headers=page).json()["key"]
    assert new != key and cl.get("/v1/models", headers=auth).status_code == 401
    assert cl.get("/v1/models", headers={**hdr, "authorization": f"Bearer {new}"}).status_code == 200
    print("serve endpoint ok")

    # the official openai client works against it too, if installed
    try:
        import httpx  # noqa: F401
        from openai import OpenAI
    except ImportError:
        pass
    else:
        oc = OpenAI(base_url="http://127.0.0.1:8199/v1", api_key=new, http_client=cl)
        print("openai client:", oc.chat.completions.create(model="waits/my-edit", max_tokens=5,
                                                            messages=[{"role": "user", "content": "Hi"}]).choices[0].finish_reason)
    httpd.shutdown()
    print("CONNECTIONS OK")


if __name__ == "__main__":
    main()
