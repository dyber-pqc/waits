from __future__ import annotations

import json
import os
import queue
import secrets
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis as A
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
            "built_by": "Dyber"}


@app.get("/api/nodes")
def api_nodes():
    return nodes_public()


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
    path: str


@app.post("/api/reveal")
def api_reveal(req: RevealReq):
    """Open an export folder in the OS file manager (only folders under exports/)."""
    if req.path.strip().startswith(("\\\\", "//")):
        raise HTTPException(400, "not an export folder")
    p = Path(req.path).resolve()
    root = EXPORT_DIR.resolve()
    if (root not in p.parents and p != root) or not p.is_dir():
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
