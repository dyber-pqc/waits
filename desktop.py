"""Waits desktop app: native window + local server in one process. Built by Dyber.

Run from source:   .venv\\Scripts\\python desktop.py      (Linux: .venv/bin/python desktop.py)
Packaged:          dist\\Waits\\Waits.exe   (build.ps1)    Linux: dist/Waits/Waits   (build.sh)

Windows uses a native window (pywebview + Edge WebView2). Elsewhere, or if that fails, Waits opens in a
Chromium-family browser's app mode (its own window, no tabs) when one is installed, else in the default browser.
"""
from __future__ import annotations

import json
import os
import shutil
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
    # the Windows app has no console: log to a file. On Linux the packaged app runs from a terminal; keep its output.
    if (frozen and sys.platform == "win32") or sys.stdout is None or sys.stderr is None:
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


def _app_browser() -> str | None:
    """A Chromium-family browser that supports --app (a window without tabs or an address bar)."""
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                     os.environ.get("ProgramFiles", r"C:\Program Files")):
            edge = Path(base) / "Microsoft/Edge/Application/msedge.exe"
            if edge.exists():
                return str(edge)
        return None
    if sys.platform == "darwin":
        for app in ("Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser"):
            exe = Path("/Applications") / f"{app}.app" / "Contents" / "MacOS" / app
            if exe.exists():
                return str(exe)
        return None
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge",
                 "microsoft-edge-stable", "brave-browser"):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


def _has_display() -> bool:
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _serve_until_ctrl_c(url: str, why: str = ""):
    print(f"{why}Waits is running at {url}\nOpen that address in a browser. Press Ctrl+C here to quit.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def _browser_window(url: str, data_dir: Path):
    """Show Waits without pywebview. Returns when the window closes (or, without one, on Ctrl+C)."""
    if not _has_display():  # a server or container: no screen to open a window on
        return _serve_until_ctrl_c(url, "No display found. ")
    exe = _app_browser()
    if exe:
        # its own profile makes it a separate browser process, so waiting on it waits for this window
        proc = subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={data_dir / 'browser-profile'}",
                                 "--window-size=1600,1000", "--no-first-run", "--no-default-browser-check"])
        print(f"Waits is open in its own window. Address: {url}", flush=True)
        t0 = time.time()
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            return
        if code != 0 and time.time() - t0 < 15:  # the window couldn't start: keep serving rather than quit
            return _serve_until_ctrl_c(url, f"The browser window couldn't open (exit code {code}). ")
        return
    import webbrowser

    webbrowser.open(url)
    _serve_until_ctrl_c(url)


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

    webview = None
    if sys.platform == "win32" and not os.environ.get("WAITS_NO_WEBVIEW"):
        try:
            import webview  # pywebview -> Edge WebView2
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    if webview is None or os.environ.get("WAITS_NO_WEBVIEW"):
        server = _start_server(port)
        _browser_window(url, DATA_DIR)
        server.should_exit = True
        print("=== Waits closed ===")
        _exit_soon()
        return

    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
    except Exception:  # noqa: BLE001
        pass
    window = webview.create_window(TITLE, html=_splash_html(APP_ROOT), width=1600, height=1000,
                                   min_size=(960, 640), background_color="#0f1115")
    state = {}
    window.events.loaded += lambda: _lock_page_zoom(window)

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
        _browser_window(url, DATA_DIR)
    if "server" in state:
        state["server"].should_exit = True
    print("=== Waits closed ===")
    _exit_soon()


def _lock_page_zoom(window) -> None:
    """Stop Ctrl+wheel, pinch and Ctrl +/- from magnifying the whole window.

    pywebview turns WebView2's zoom control on whatever `zoomable` says, and a zoomed window hides the
    controls needed to undo it. The app zooms its own graph instead, so page zoom is switched off here
    (and reset to 100% in case an older build left it zoomed).
    """
    try:
        from System import Action  # pythonnet, present wherever the WebView2 window is

        form = window.native
        if form is None or not hasattr(form, "webview"):
            return

        def apply():
            wv = form.webview
            settings = wv.CoreWebView2.Settings
            settings.IsZoomControlEnabled = False
            try:
                settings.IsPinchZoomEnabled = False
            except Exception:  # noqa: BLE001 - older WebView2 runtimes don't have it
                pass
            wv.ZoomFactor = 1.0

        form.Invoke(Action(apply))
    except Exception:  # noqa: BLE001 - never stop the app over this
        traceback.print_exc()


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
