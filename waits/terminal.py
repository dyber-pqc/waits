"""A real shell for the app's Terminal panel, run in a pseudo-console.

Windows uses ConPTY through pywinpty and starts PowerShell. Elsewhere the user's $SHELL runs on a
standard pty. Running from source, the project's .venv comes first on PATH, so `python` and `pip`
are the ones Waits itself uses.

Anyone who can open this has a shell as the current user, so server.py only connects it for the
page Waits served: local Host and Origin, plus the per-launch token.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import threading
from pathlib import Path

from .paths import APP_ROOT, DATA_DIR, FROZEN

_LIVE: set = set()
_LOCK = threading.Lock()


def enabled() -> bool:
    return not os.environ.get("WAITS_NO_TERMINAL")


def shell_command() -> list[str]:
    if sys.platform == "win32":
        exe = shutil.which("pwsh") or shutil.which("powershell")
        return [exe, "-NoLogo"] if exe else [os.environ.get("COMSPEC", "cmd.exe")]
    return [os.environ.get("SHELL") or "/bin/bash", "-l"]


def start_dir() -> Path:
    return DATA_DIR if FROZEN else APP_ROOT


def _env() -> dict:
    env = dict(os.environ)
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env.pop("WAITS_NO_TERMINAL", None)
    if not FROZEN:
        venv = APP_ROOT / ".venv"
        bin_dir = venv / ("Scripts" if sys.platform == "win32" else "bin")
        if bin_dir.is_dir():
            env["VIRTUAL_ENV"] = str(venv)
            env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    return env


class _WinShell:
    def __init__(self, cols: int, rows: int):
        from winpty import PtyProcess

        cmd = shell_command()
        self.p = PtyProcess.spawn(cmd, cwd=str(start_dir()), env=_env(), dimensions=(rows, cols))

    def read(self) -> str:
        return self.p.read(8192)

    def write(self, data: str):
        self.p.write(data)

    def resize(self, cols: int, rows: int):
        self.p.setwinsize(rows, cols)

    def alive(self) -> bool:
        return self.p.isalive()

    def close(self):
        try:
            self.p.terminate(force=True)
        except Exception:  # noqa: BLE001  (already gone)
            pass


class _PosixShell:
    def __init__(self, cols: int, rows: int):
        import pty
        import subprocess

        self.master, slave = pty.openpty()
        self._winsize(slave, cols, rows)
        self.proc = subprocess.Popen(shell_command(), stdin=slave, stdout=slave, stderr=slave, cwd=str(start_dir()),
                                     env=_env(), start_new_session=True, close_fds=True)
        os.close(slave)

    @staticmethod
    def _winsize(fd, cols, rows):
        import fcntl
        import struct
        import termios

        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def read(self) -> str:
        try:
            data = os.read(self.master, 8192)
        except OSError:
            raise EOFError from None
        if not data:
            raise EOFError
        return data.decode("utf-8", "replace")

    def write(self, data: str):
        os.write(self.master, data.encode("utf-8"))

    def resize(self, cols: int, rows: int):
        self._winsize(self.master, cols, rows)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self):
        try:
            self.proc.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            os.close(self.master)
        except OSError:
            pass


def open_shell(cols: int, rows: int):
    cols, rows = max(20, min(int(cols), 500)), max(5, min(int(rows), 200))
    sh = _WinShell(cols, rows) if sys.platform == "win32" else _PosixShell(cols, rows)
    with _LOCK:
        _LIVE.add(sh)
    return sh


def close_shell(sh):
    sh.close()
    with _LOCK:
        _LIVE.discard(sh)


@atexit.register
def _close_all():
    with _LOCK:
        for sh in list(_LIVE):
            sh.close()
        _LIVE.clear()
