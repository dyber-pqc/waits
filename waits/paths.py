"""Where Waits reads its bundled files and writes user data.

Running from source: everything lives in the project folder.
Packaged app (PyInstaller): bundled files come from the app folder; exports, caches, the log and the
window's saved workflows go to %LOCALAPPDATA%\\Waits (override with the WAITS_HOME environment variable).
That folder isn't synced by OneDrive, unlike Documents. Data from older versions in Documents\\Waits is
moved there on first launch.
"""
import os
import shutil
import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
APP_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
MIGRATION_NOTE = ""  # set when data was moved (or couldn't be); desktop.py logs it


def _local_app_data() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def _data_dir() -> Path:
    global MIGRATION_NOTE
    if os.environ.get("WAITS_HOME"):
        return Path(os.environ["WAITS_HOME"]).expanduser()
    if not FROZEN:
        return Path(__file__).resolve().parents[1]
    new = _local_app_data() / "Waits"
    old = Path.home() / "Documents" / "Waits"
    if old.is_dir() and not new.exists():
        try:
            new.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            MIGRATION_NOTE = f"Couldn't create {new.parent} ({e}); using {old} for now"
            return old
        try:
            os.rename(old, new)  # all or nothing; never a half-finished copy
            MIGRATION_NOTE = f"Moved Waits data from {old} to {new}"
        except OSError as e:
            if os.path.splitdrive(str(old.resolve()))[0].lower() == os.path.splitdrive(str(new.parent.resolve()))[0].lower():
                # Same drive, so a rename should work: something (most likely another Waits window) still has
                # a file open. Leave everything where it is, use the old folder this time, try again next launch.
                MIGRATION_NOTE = f"Couldn't move Waits data from {old} to {new} ({e}); using the old folder for now"
                return old
            # Different drives: copy to a temporary folder first, so the new folder only appears once complete.
            tmp = new.with_name(new.name + ".moving")
            try:
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(old, tmp)
                os.rename(tmp, new)
            except OSError as e2:
                shutil.rmtree(tmp, ignore_errors=True)
                MIGRATION_NOTE = f"Couldn't copy Waits data from {old} to {new} ({e2}); using the old folder for now"
                return old
            shutil.rmtree(old, ignore_errors=True)
            MIGRATION_NOTE = f"Copied Waits data from {old} to {new}" + (
                f"; some files are still in {old} and can be deleted" if old.exists() else "")
    return new


DATA_DIR = _data_dir()
EXPORT_DIR = DATA_DIR / "exports"
CACHE_DIR = DATA_DIR / ("cache" if FROZEN else ".cache")
