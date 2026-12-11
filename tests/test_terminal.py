"""The Terminal panel's shell: who may open it, and that it is a real interactive shell.

    .venv\\Scripts\\python -u tests\\test_terminal.py
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from waits import terminal  # noqa: E402
from waits.server import TOKEN, app  # noqa: E402

c = TestClient(app, base_url="http://127.0.0.1:8199")


def local(**extra):
    # A new dict every time: the test client writes the subprotocol header into the dict it's given.
    # Host is set because the test client otherwise sends "testserver".
    return {"origin": "http://127.0.0.1:8199", "host": "127.0.0.1:8199", **extra}


def connect(url="/api/terminal", headers=None, protocols=("waits", TOKEN)):
    return c.websocket_connect(url, headers=headers if headers is not None else local(),
                               subprotocols=list(protocols) if protocols else None)


def refused(**kw):
    try:
        with connect(**kw) as ws:
            ws.receive_text()
    except WebSocketDisconnect as e:
        return e.code == 1008
    return False


def read_until(ws, needle, timeout=20):
    buf, t0 = "", time.time()
    while needle not in buf:
        assert time.time() - t0 < timeout, f"timed out waiting for {needle!r}; got {buf[-400:]!r}"
        buf += ws.receive_text()
    return buf


def send(ws, text):
    ws.send_text(json.dumps({"t": "i", "d": text + "\r"}))


WIN = sys.platform == "win32"

# 1) every missing piece is refused
assert refused(protocols=None), "no token"
assert refused(protocols=("waits", "wrong-token")), "wrong token"
assert refused(headers=local(origin="http://attacker.example")), "foreign origin"
assert refused(headers={"host": "127.0.0.1:8199"}), "no origin"
assert refused(headers=local(host="attacker.example:8199")), "rebinding host"
print("1) shell refused without the token, with a wrong token, from another origin, without an origin, "
      "or with a foreign Host", flush=True)

# 2) a real interactive shell: run a command, see its output, use the app's Python, resize
with connect("/api/terminal?cols=120&rows=30") as ws:
    assert ws.accepted_subprotocol == "waits"
    send(ws, "echo waits-$(6*7)" if WIN else "echo waits-$((6*7))")
    read_until(ws, "waits-42")
    send(ws, "python -c \"import sys; print('venv', sys.prefix.endswith('.venv'))\"")
    read_until(ws, "venv True")
    ws.send_text(json.dumps({"t": "r", "cols": 90, "rows": 20}))
    send(ws, "echo cols-$($Host.UI.RawUI.WindowSize.Width)" if WIN else "echo cols-$(stty size | cut -d' ' -f2)")
    read_until(ws, "cols-90")
    send(ws, "exit")
    read_until(ws, "[shell exited]")
print(f"2) {'PowerShell' if WIN else 'the login shell'} runs commands, uses the app's .venv Python, follows resizes, "
      "and reports exit", flush=True)

# 3) closing the panel ends its shell
with connect() as ws:
    send(ws, "echo ready")
    read_until(ws, "ready")
    assert len(terminal._LIVE) == 1
for _ in range(50):
    if not terminal._LIVE:
        break
    time.sleep(0.1)
assert not terminal._LIVE, "shell should be closed when the socket closes"
print("3) closing the terminal ends its shell", flush=True)

# 4) turned off entirely when Waits is reachable from other machines
os.environ["WAITS_NO_TERMINAL"] = "1"
assert refused(), "terminal should be off with WAITS_NO_TERMINAL"
del os.environ["WAITS_NO_TERMINAL"]
print("4) no terminal when run with --host for other machines", flush=True)
print("\nTERMINAL OK")
