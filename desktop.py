"""Waits desktop app: native window + local server in one process. Built by Dyber.

Run from source:   .venv\\Scripts\\python desktop.py
Packaged:          dist\\Waits\\Waits.exe   (see build.ps1)
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

TITLE = "Waits — open-weight lab · Built by Dyber"


def _setup_logging(data_dir: Path, frozen: bool):
    data_dir.mkdir(parents=True, exist_ok=True)
    if frozen or sys.stdout is None or sys.stderr is None:
        log = open(data_dir / "waits.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    print(f"\n=== Waits starting {time.strftime('%Y-%m-%d %H:%M:%S')} ===")


def _free_port(preferred: int = 8199) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def _splash_html(app_root: Path) -> str:
    try:
        logo = (app_root / "waits" / "static" / "logo.svg").read_text(encoding="utf-8")
    except OSError:
        logo = ""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    html,body{{margin:0;height:100%;background:#0f1115;color:#e6e8ee;font:14px system-ui,'Segoe UI',sans-serif}}
    .c{{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px}}
    .logo svg{{width:200px;height:200px;animation:lift 1.1s ease-in-out infinite alternate}}
    @keyframes lift{{from{{transform:translateY(6px)}}to{{transform:translateY(-6px)}}}}
    h1{{margin:6px 0 0;font-size:28px}} .m{{color:#8b93a5}} .by{{color:#ffb3c8;font-weight:700;letter-spacing:.5px;margin-top:18px}}
    </style></head><body><div class="c"><div class="logo">{logo}</div><h1>Waits</h1>
    <div class="m" id="msg">Warming up the weights…</div><div class="by">Built by Dyber</div></div></body></html>"""


def _start_server(port: int):
    import uvicorn

    from waits.server import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None))
    threading.Thread(target=server.run, daemon=True).start()
    t0 = time.time()
    while not server.started:
        if time.time() - t0 > 120:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    return server


def _edge_fallback(url: str, data_dir: Path):
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    edge = next((c for c in candidates if c.exists()), None)
    if edge is None:
        import webbrowser

        webbrowser.open(url)
        print("Opened in the default browser; close this process to stop the server.")
        while True:
            time.sleep(3600)
    proc = subprocess.Popen([str(edge), f"--app={url}", f"--user-data-dir={data_dir / 'browser-profile'}",
                             "--window-size=1600,1000", "--no-first-run"])
    proc.wait()


def main():
    from waits.paths import APP_ROOT, DATA_DIR, FROZEN, MIGRATION_NOTE

    _setup_logging(DATA_DIR, FROZEN)
    print(f"data folder: {DATA_DIR}")
    if MIGRATION_NOTE:
        print(MIGRATION_NOTE)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"

    try:
        import webview  # pywebview -> Edge WebView2 on Windows
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        webview = None

    if webview is None or os.environ.get("WAITS_NO_WEBVIEW"):
        server = _start_server(port)
        _edge_fallback(url, DATA_DIR)
        server.should_exit = True
        return

    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
    except Exception:  # noqa: BLE001
        pass
    window = webview.create_window(TITLE, html=_splash_html(APP_ROOT), width=1600, height=1000,
                                   min_size=(960, 640), background_color="#0f1115")
    state = {}

    def boot():
        try:
            state["server"] = _start_server(port)
            window.load_url(url)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            window.evaluate_js(f"document.getElementById('msg').textContent = {json.dumps('Failed to start: ' + str(e))}")

    try:
        webview.start(boot, private_mode=False, storage_path=str(DATA_DIR / "webview"))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        if "server" not in state:
            state["server"] = _start_server(port)
        _edge_fallback(url, DATA_DIR)
    if "server" in state:
        state["server"].should_exit = True
    print("=== Waits closed ===")
    _exit_soon()


def _exit_soon(grace: float = 4.0):
    """The window is closed, so the app must end. Normal shutdown waits for every non-daemon thread (a download,
    a library's worker pool), which can leave a windowless Waits running and its files locked. Give it a few
    seconds, then close any terminals and end the process."""
    def force():
        time.sleep(grace)
        try:
            from waits import terminal
            terminal._close_all()
        except Exception:  # noqa: BLE001
            pass
        sys.stdout.flush()
        os._exit(0)

    threading.Thread(target=force, daemon=True).start()


if __name__ == "__main__":
    main()
