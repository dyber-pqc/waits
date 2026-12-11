"""Where Waits reads its bundled files and writes user data.

Running from source: everything lives in the project folder.
Packaged app (PyInstaller): bundled files come from the app folder; exports and
caches go to Documents/Waits (override with the WAITS_HOME environment variable).
"""
import os
import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
APP_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def _data_dir() -> Path:
    if os.environ.get("WAITS_HOME"):
        return Path(os.environ["WAITS_HOME"]).expanduser()
    if FROZEN:
        return Path.home() / "Documents" / "Waits"
    return Path(__file__).resolve().parents[1]


DATA_DIR = _data_dir()
EXPORT_DIR = DATA_DIR / "exports"
CACHE_DIR = DATA_DIR / ("cache" if FROZEN else ".cache")
