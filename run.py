"""Launch Waits.

    python run.py              # server + open browser
    python run.py --desktop    # native window (same as: python desktop.py)
"""
import argparse
import os
import threading
import time
import webbrowser

import uvicorn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--desktop", action="store_true", help="open in a native window (pywebview)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--allow-remote", action="store_true",
                    help="allow a non-loopback --host (anyone who can reach it can run code paths on this machine)")
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.allow_remote:
        ap.error(f"--host {a.host} would expose Waits to other machines; add --allow-remote if you really mean it")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        os.environ["WAITS_NO_TERMINAL"] = "1"  # never offer a shell to other machines
    url = f"http://{a.host}:{a.port}"

    if a.desktop:
        import desktop

        desktop.main()
        return

    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Waits running at {url}")
    uvicorn.run("waits.server:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
