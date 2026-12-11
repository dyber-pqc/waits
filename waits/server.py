from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis as A
from .engine import diff_map, nodes_public, run_graph
from .paths import APP_ROOT, EXPORT_DIR
from .models import MODEL_LOCK, get_model

STATIC = APP_ROOT / "waits" / "static"
app = FastAPI(title="Waits")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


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


@app.get("/api/params")
def api_params(model_id: str):
    try:
        lm = get_model(model_id)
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
    p = Path(req.path).resolve()
    root = EXPORT_DIR.resolve()
    if (root not in p.parents and p != root) or not p.exists():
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
    lm = get_model(req.model_id)
    with MODEL_LOCK:
        p = dict(lm.model.named_parameters()).get(req.name)
        if p is None:
            raise HTTPException(404, "no such parameter")
        t = p.detach().float().cpu().clone()
    return {"name": req.name, "shape": list(t.shape), "stats": A.tensor_stats(t),
            "view": A.tensor_view(t, req.magnitude, 128, 256), "hist": A.histogram([t])}
