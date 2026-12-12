from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis as A
from . import connections as CONN
from . import serve as SERVE
from . import terminal
from .cancel import CANCEL
from .engine import diff_map, nodes_public, run_graph
from .paths import APP_ROOT, EXPORT_DIR
from .models import MODEL_LOCK, check_model_id, get_model

STATIC = APP_ROOT / "waits" / "static"
app = FastAPI(title="Waits", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

# The API only answers the page this server handed out:
#  - Host must be loopback (stops DNS rebinding: a website re-pointing its own name at 127.0.0.1),
#  - a cross-site Origin is refused,
#  - every /api call carries a token that is generated per launch and embedded in the page.
TOKEN = secrets.token_urlsafe(32)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


_SERVE_KEY: list[str] = []


def _serve_key() -> str:
    if not _SERVE_KEY:
        _SERVE_KEY.append(CONN.serve_key())
    return _SERVE_KEY[0]


def _hostname(value: str) -> str | None:
    try:
        return urlsplit(value if "//" in value else "//" + value).hostname
    except ValueError:
        return None


@app.middleware("http")
async def guard(request: Request, call_next):
    if _hostname(request.headers.get("host", "")) not in LOCAL_HOSTS:
        return PlainTextResponse("Forbidden host", 403)
    origin = request.headers.get("origin")
    if origin and origin != "null" and _hostname(origin) not in LOCAL_HOSTS:
        return PlainTextResponse("Forbidden origin", 403)
    if request.url.path.startswith("/api/") and not secrets.compare_digest(
            request.headers.get("x-waits-token", ""), TOKEN):
        return PlainTextResponse("Missing or wrong token: reload the Waits window", 403)
    if request.url.path.startswith("/v1/"):
        # the OpenAI-compatible endpoint for outside agents: its own key, as a Bearer token
        auth = request.headers.get("authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        if not secrets.compare_digest(given.encode(), _serve_key().encode()):
            return JSONResponse({"error": {"message": "Missing or wrong API key: copy the serve key from Waits' "
                                           "Connections panel", "type": "invalid_api_key"}}, 401)
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = CSP
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.get("/")
def index():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    html = html.replace("<head>", f'<head>\n<meta name="waits-token" content="{TOKEN}">', 1)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/api/version")
def api_version():
    from . import __version__
    from .paths import DATA_DIR, FROZEN
    return {"version": __version__, "mode": "desktop app" if FROZEN else "from source", "data_dir": str(DATA_DIR),
            "built_by": "Dyber", "license": "AGPL-3.0, or a commercial license from Dyber",
            "source": "https://github.com/dyber-pqc/waits"}


@app.get("/api/nodes")
def api_nodes():
    return nodes_public()


@app.get("/api/learn")
def api_learn():
    from .learn import public

    return public()


class RunReq(BaseModel):
    graph: dict
    only: list[str] | None = None
    skip_heavy: bool = False


@app.post("/api/run")
def api_run(req: RunReq):
    q: "queue.Queue[dict | None]" = queue.Queue()

    def worker():
        try:
            run_graph(req.graph, q.put, only=req.only, skip_heavy=req.skip_heavy)
        except Exception as e:  # noqa: BLE001
            q.put({"event": "fatal", "message": f"{type(e).__name__}: {e}"})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        while (item := q.get()) is not None:
            yield json.dumps(item) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/cancel")
def api_cancel():
    """Stop the running graph at its next checkpoint (between nodes, prompts, batches or tokens)."""
    CANCEL.set()
    return {"ok": True}


@app.websocket("/api/terminal")
async def api_terminal(ws: WebSocket, cols: int = 100, rows: int = 30):
    """A real shell for the Terminal panel. The HTTP guard doesn't see WebSockets, so the same checks are made here:
    local Host, a local Origin (browsers always send one on WebSockets), and the per-launch token, which the page
    sends as a WebSocket subprotocol because browsers can't add headers to WebSockets (and query strings get logged)."""
    origin = ws.headers.get("origin", "")
    protocols = ws.scope.get("subprotocols") or []
    ok = (_hostname(ws.headers.get("host", "")) in LOCAL_HOSTS and origin and _hostname(origin) in LOCAL_HOSTS
          and "waits" in protocols and any(secrets.compare_digest(p, TOKEN) for p in protocols))
    if not ok or not terminal.enabled():
        await ws.close(code=1008)
        return
    await ws.accept(subprotocol="waits")
    try:
        sh = await asyncio.to_thread(terminal.open_shell, cols, rows)
    except Exception as e:  # noqa: BLE001
        await ws.send_text(f"\r\nCouldn't start a shell: {type(e).__name__}: {e}\r\n")
        await ws.close()
        return
    loop = asyncio.get_running_loop()
    out: asyncio.Queue = asyncio.Queue()

    def reader():
        while True:
            try:
                data = sh.read()
            except Exception:  # noqa: BLE001  (EOF: the shell exited)
                break
            if data:
                loop.call_soon_threadsafe(out.put_nowait, data)
            elif not sh.alive():
                break
        loop.call_soon_threadsafe(out.put_nowait, None)

    async def pump():
        while True:
            data = await out.get()
            if data is None:
                break
            while not out.empty():  # coalesce bursts of output into one message
                nxt = out.get_nowait()
                if nxt is None:
                    out.put_nowait(None)
                    break
                data += nxt
            await ws.send_text(data)
        await ws.send_text("\r\n\x1b[2m[shell exited]\x1b[0m\r\n")
        await ws.close()

    threading.Thread(target=reader, daemon=True).start()
    task = asyncio.create_task(pump())
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            if msg.get("t") == "i":
                sh.write(str(msg.get("d", ""))[:65536])
            elif msg.get("t") == "r":
                sh.resize(max(20, min(int(msg["cols"]), 500)), max(5, min(int(msg["rows"]), 200)))
    except (WebSocketDisconnect, RuntimeError, ValueError, KeyError, TypeError):
        pass
    finally:
        task.cancel()
        terminal.close_shell(sh)


@app.get("/api/models")
def api_models():
    """Models already downloaded to the Hugging Face cache."""
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir()
    except Exception as e:  # noqa: BLE001  (no cache yet, or unreadable)
        return {"models": [], "total_mb": 0, "note": f"{type(e).__name__}"}
    rows = [{"id": r.repo_id, "mb": round(r.size_on_disk / 2**20, 1), "last_used": r.last_accessed}
            for r in info.repos if r.repo_type == "model"]
    rows.sort(key=lambda r: -(r["last_used"] or 0))
    return {"models": rows, "total_mb": round(sum(r["mb"] for r in rows), 1)}


@app.get("/api/params")
def api_params(model_id: str):
    try:
        lm = get_model(check_model_id(model_id))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"{type(e).__name__}: {e}")
    with MODEL_LOCK:
        named = dict(lm.model.named_parameters())
        rows = []
        for r in lm.params():
            p = named.get(r["name"])
            x = p.detach().float()
            rows.append({**r, "l2": x.norm().item(), "std": x.std().item() if x.numel() > 1 else 0.0,
                         "rms": (x.pow(2).mean().sqrt()).item()})
    return {"summary": lm.summary(), "params": rows}


class DiffReq(BaseModel):
    graph: dict
    node: str


@app.post("/api/diffmap")
def api_diffmap(req: DiffReq):
    try:
        return diff_map(req.graph, req.node)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"{type(e).__name__}: {e}")


class RevealReq(BaseModel):
    name: str


_EXPORT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,199}$")  # what export.safe_name produces


@app.post("/api/reveal")
def api_reveal(req: RevealReq):
    """Open one export's folder in the OS file manager. Takes the export's name, never a path."""
    if not _EXPORT_NAME.match(req.name) or ".." in req.name:
        raise HTTPException(400, "not an export folder")
    names = {p.name: p for p in EXPORT_DIR.iterdir() if p.is_dir()} if EXPORT_DIR.is_dir() else {}
    p = names.get(req.name)
    if p is None:
        raise HTTPException(400, "not an export folder")
    if sys.platform == "win32":
        os.startfile(p)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])
    return {"ok": True}


class TensorReq(BaseModel):
    model_id: str
    name: str
    magnitude: bool = True


@app.post("/api/tensor")
def api_tensor(req: TensorReq):
    try:
        lm = get_model(req.model_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    with MODEL_LOCK:
        p = dict(lm.model.named_parameters()).get(req.name)
        if p is None:
            raise HTTPException(404, "no such parameter")
        t = p.detach().float().cpu().clone()
    return {"name": req.name, "shape": list(t.shape), "stats": A.tensor_stats(t),
            "view": A.tensor_view(t, req.magnitude, 128, 256), "hist": A.histogram([t])}


# ------------------------------------------------------------------ connections (keys never go back to the page)
class ConnReq(BaseModel):
    id: str | None = None
    name: str = ""
    kind: str = "openai"
    base_url: str = ""
    key: str | None = None  # None keeps the saved key, "" removes it


def _serve_info(request: Request) -> dict:
    port = request.url.port or 8199
    return {"base_url": f"http://127.0.0.1:{port}/v1", "key": _serve_key(), "served": SERVE.served()}


@app.get("/api/connections")
def api_connections(request: Request):
    return {"connections": CONN.list_all(), "serve": _serve_info(request)}


@app.post("/api/connections")
def api_connection_save(req: ConnReq):
    try:
        cid = CONN.save(req.id or None, req.name, req.kind, req.base_url, req.key)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return {"id": cid, "connections": CONN.list_all()}


@app.delete("/api/connections/{conn_id}")
def api_connection_delete(conn_id: str):
    CONN.remove(conn_id)
    return {"connections": CONN.list_all()}


@app.post("/api/connections/{conn_id}/test")
def api_connection_test(conn_id: str):
    try:
        models = CONN.list_models(conn_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None
    except Exception as e:  # noqa: BLE001  (shown to the user as the test result)
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}
    return {"ok": True, "models": models[:400]}


@app.post("/api/serve/rotate")
def api_serve_rotate(request: Request):
    _SERVE_KEY[:] = [CONN.serve_key(rotate=True)]
    return _serve_info(request)


# ------------------------------------------------------------------ OpenAI-compatible endpoint for outside agents
def _oai_error(status: int, msg: str, kind: str = "invalid_request_error"):
    return JSONResponse({"error": {"message": msg, "type": kind}}, status)


@app.get("/v1/models")
def v1_models():
    ids = [m["id"] for m in SERVE.served()] + SERVE.downloaded()
    return {"object": "list", "data": [{"id": i, "object": "model", "created": 0, "owned_by": "waits"} for i in ids]}


@app.post("/v1/chat/completions")
async def v1_chat(request: Request):
    try:
        req = await request.json()
    except ValueError:
        return _oai_error(400, "Body must be JSON")
    if not isinstance(req, dict):
        return _oai_error(400, "Body must be a JSON object")
    try:
        resp = await asyncio.to_thread(SERVE.complete, req)
    except KeyError as e:
        return _oai_error(404, str(e).strip("'\""), "model_not_found")
    except (ValueError, TypeError) as e:
        return _oai_error(400, str(e))
    except Exception as e:  # noqa: BLE001
        return _oai_error(500, f"{type(e).__name__}: {e}", "server_error")
    if req.get("stream"):
        return StreamingResponse(SERVE.stream_chunks(resp), media_type="text/event-stream")
    return resp
