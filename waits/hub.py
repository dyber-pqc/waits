"""Upload an export folder to the Hugging Face Hub."""
from __future__ import annotations

import json
import re

from .paths import EXPORT_DIR

_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,199}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def push(export: str, repo: str, private: bool, message: str, progress=None) -> dict:
    from huggingface_hub import HfApi

    from .connections import hf_token

    name, repo = (export or "").strip(), (repo or "").strip()
    if not _NAME.match(name) or ".." in name or not (EXPORT_DIR / name).is_dir():
        raise ValueError(f"No export folder called {name!r}. Run an Export Model or Extract LoRA node first and "
                         "use the name you gave it.")
    if not _REPO.match(repo) or ".." in repo:
        raise ValueError("Give the repo as your-username/model-name")
    folder = EXPORT_DIR / name
    if not (folder / "README.md").is_file():
        raise ValueError("This folder has no README.md model card with the model's license. Export it again from "
                         "Waits so the license goes with it.")
    token = hf_token()
    if not token:
        raise ValueError("Not signed in to Hugging Face. Add a write token in the Connections panel (Hugging Face), "
                         "or run 'hf auth login' in a terminal, then try again.")
    warnings, notes = [], []
    meta = folder / "waits_edit.json"
    if meta.is_file():
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
            for lic in info.get("licenses", []):
                if lic.get("license") in (None, "unknown"):
                    warnings.append(f"{lic.get('model')} has no stated license; check you may share it.")
        except (OSError, ValueError):
            pass
    files = [p for p in folder.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    api = HfApi(token=token)
    if progress:
        progress(0, 2, "creating the repo")
    api.create_repo(repo, private=bool(private), exist_ok=True, repo_type="model")
    if progress:
        progress(1, 2, f"uploading {size / 2**20:.0f} MB")
    api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model",
                      commit_message=(message or "Upload from Waits").strip()[:200])
    if progress:
        progress(2, 2, "done")
    return {"url": f"https://huggingface.co/{repo}", "repo": repo, "private": bool(private), "files": len(files),
            "size_mb": round(size / 2**20, 1), "warnings": warnings, "notes": notes}
