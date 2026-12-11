"""Security checks for the local server: host/origin/token guard, model-id validation, limits, cancel.

    .venv\\Scripts\\python -u tests\\test_security.py

Runs in about a minute (loads SmolLM2-135M for the cancel check).
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from waits import engine  # noqa: E402
from waits.cancel import CANCEL  # noqa: E402
from waits.models import check_model_id  # noqa: E402
from waits.server import TOKEN, app  # noqa: E402

c = TestClient(app, base_url="http://127.0.0.1:8199")
T = {"x-waits-token": TOKEN}

# 1) the page carries the token; the API refuses requests without it
page = c.get("/")
assert page.status_code == 200 and f'content="{TOKEN}"' in page.text
assert "default-src 'self'" in page.headers["content-security-policy"]
assert c.get("/api/version").status_code == 403, "no token must be refused"
assert c.get("/api/version", headers={"x-waits-token": "nope"}).status_code == 403
assert c.get("/api/version", headers=T).status_code == 200
print("1) token required on /api, page embeds it, CSP set", flush=True)

# 2) DNS rebinding and cross-site origins are refused
assert c.get("/api/version", headers={**T, "host": "attacker.example:8199"}).status_code == 403
assert c.get("/", headers={"host": "attacker.example:8199"}).status_code == 403
assert c.get("/api/version", headers={**T, "origin": "http://attacker.example"}).status_code == 403
assert c.get("/api/version", headers={**T, "host": "localhost:8199", "origin": "http://localhost:8199"}).status_code == 200
print("2) foreign Host and Origin headers refused", flush=True)

# 3) no API docs; cross-site GET can't load models (needs the header); bad ids rejected
for path in ("/docs", "/redoc", "/openapi.json"):
    assert c.get(path).status_code == 404, path
assert c.get("/api/params", params={"model_id": "gpt2"}).status_code == 403
for bad in ("\\\\attacker\\share\\m", "//attacker/share/m", "../../etc", "not a model", ""):
    try:
        check_model_id(bad)
        raise AssertionError(f"accepted {bad!r}")
    except ValueError:
        pass
assert check_model_id("Qwen/Qwen2.5-0.5B-Instruct") == "Qwen/Qwen2.5-0.5B-Instruct"
assert c.get("/api/params", params={"model_id": "\\\\attacker\\share\\m"}, headers=T).status_code == 400
print("3) docs off; network paths and junk model ids rejected", flush=True)

# 4) /api/reveal only opens folders inside exports/
for bad in ("C:/Windows", "\\\\attacker\\share", str(Path(__file__)), "..", "../waits", "no-such-export"):
    assert c.post("/api/reveal", json={"name": bad}, headers=T).status_code == 400, bad
print("4) reveal refuses paths outside exports/ and network paths", flush=True)

# 5) numeric limits are enforced on the server, not only in the UI
w = {"kind": "slider", "default": 32, "min": 1, "max": 512, "step": 1}
assert engine._coerce(w, 10**9) == 512 and engine._coerce(w, -5) == 1 and engine._coerce(w, float("nan")) == 32
assert "llama_cpp" not in [x["name"] for x in engine.NODES["Export"].widgets], "GGUF tool path must not come from a graph"
print("5) widget limits clamped; Export has no free-text tool path", flush=True)

# 6) Stop: a long generation ends early with a 'cancelled' event
events = []
g = {"nodes": {"m": {"type": "LoadModel", "inputs": {}, "widgets": {}},
               "p": {"type": "Prompt", "inputs": {}, "widgets": {"text": "Write a very long story about a lighthouse."}},
               "g": {"type": "Generate", "inputs": {"model": ["m", 0], "prompt": ["p", 0]}, "widgets": {"max_tokens": 400}}}}
engine.run_graph({"nodes": {"m": g["nodes"]["m"]}}, lambda e: None)  # load first so timing is about generation
threading.Timer(2.0, CANCEL.set).start()
t0 = time.time()
engine.run_graph(g, events.append)
dt = time.time() - t0
kinds = [e["event"] for e in events]
assert "cancelled" in kinds, kinds
assert dt < 15, f"stop took {dt:.1f}s"
print(f"6) Stop ended a 400-token generation after {dt:.1f}s", flush=True)

print("\nSECURITY OK", flush=True)
