"""Carry each source model's license into an export.

An edited model is a derivative of the model(s) it came from, so it stays under their license. For every source
model (the base, and both sides and the common base of a merge) this reads the model card's license fields and
fetches the license files from the model's repository (or its local folder). The export then gets:
  * the license files (at the top of the folder for one source, under licenses/<model>/ for several),
  * a README.md model card naming the license(s) and base model(s), which the GGUF converter also reads,
  * the license text in the Ollama Modelfile, and
  * notes for well-known licenses that ask something of derivatives (naming, attribution, use limits).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .ops import ModelSpec
from .paths import APP_ROOT

# standard license texts, for sources whose card names the license but whose repository has no copy of it
_TEXTS = {"apache-2.0": APP_ROOT / "waits" / "static" / "licenses" / "apache-2.0.txt"}

# files that hold a model's terms (case-insensitive name prefixes)
_TERMS = ("license", "licence", "copying", "notice", "use_policy", "use-policy", "acceptable_use", "responsible_use")
_PATTERNS = [p for t in _TERMS for p in (f"{t}*", f"{t.upper()}*", f"{t.capitalize()}*")] + ["README.md"]
_MAX_FILE = 2 * 2**20

# What some widely used model licenses ask of a modified model that is shared. A summary only: the license
# files copied into the export are what apply.
NOTES = {
    "llama3.1": 'The Llama 3.1 license asks that a model built from it has a name starting with "Llama" and that '
                'you show "Built with Llama" where you share it, and its Acceptable Use Policy still applies.',
    "llama3.2": 'The Llama 3.2 license asks that a model built from it has a name starting with "Llama" and that '
                'you show "Built with Llama" where you share it, and its Acceptable Use Policy still applies.',
    "llama3.3": 'The Llama 3.3 license asks that a model built from it has a name starting with "Llama" and that '
                'you show "Built with Llama" where you share it, and its Acceptable Use Policy still applies.',
    "llama4": 'The Llama 4 license asks that a model built from it has a name starting with "Llama" and that '
              'you show "Built with Llama" where you share it, and its Acceptable Use Policy still applies.',
    "llama3": 'The Meta Llama 3 license asks that a model built from it has a name starting with "Llama 3" and '
              'that you show "Built with Meta Llama 3" where you share it, and its Acceptable Use Policy applies.',
    "llama2": "The Llama 2 license and its Acceptable Use Policy apply to this model.",
    "gemma": "The Gemma Terms of Use apply: share them with the model, and its use restrictions (the Gemma "
             "Prohibited Use Policy) pass on to anyone you give it to.",
    "qwen-research": "The Qwen Research License allows research and non-commercial use only.",
    "cc-by-nc-4.0": "CC BY-NC 4.0: non-commercial use only, with attribution.",
    "cc-by-nc-sa-4.0": "CC BY-NC-SA 4.0: non-commercial use only, with attribution, shared under the same terms.",
}


def source_models(spec: ModelSpec) -> list[str]:
    """Every model the export's weights come from, base first, without repeats."""
    seen: list[str] = []

    def walk(s: ModelSpec):
        if s.base not in seen:
            seen.append(s.base)
        for op in s.describe():
            for key in ("other", "base_model"):
                if isinstance(op.get(key), dict):
                    walk(ModelSpec.from_obj(op[key]))
            if op.get("op") == "lora" and op.get("src") and op["src"] not in seen:
                seen.append(op["src"])  # an adapter has its own license

    walk(spec)
    return seen


def _card_fields(readme: str) -> dict:
    m = re.match(r"^﻿?---\s*\n(.*?)\n---\s*(?:\n|$)", readme, re.S)
    if not m:
        return {}
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}
    return meta if isinstance(meta, dict) else {}


def _is_terms(name: str) -> bool:
    return name.lower().startswith(_TERMS)


def _local_files(folder: Path) -> dict[str, Path]:
    files = {p.name: p for p in folder.iterdir() if p.is_file() and (_is_terms(p.name) or p.name == "README.md")}
    lic = folder / "licenses"  # an earlier export with several sources
    if lic.is_dir():
        files.update({str(p.relative_to(folder)).replace("\\", "/"): p
                      for p in lic.rglob("*") if p.is_file()})
    return files


def _hub_files(model_id: str) -> dict[str, Path]:
    from huggingface_hub import snapshot_download

    # Bandit B615 reviewed: only text files (card, license) of the model already loaded, at the same revision
    try:  # what's already downloaded first, so exports work offline
        root = Path(snapshot_download(model_id, allow_patterns=_PATTERNS, local_files_only=True))  # nosec B615
        if not any(_is_terms(p.name) or p.name == "README.md" for p in root.iterdir()):
            raise FileNotFoundError
    except Exception:  # noqa: BLE001
        root = Path(snapshot_download(model_id, allow_patterns=_PATTERNS))  # nosec B615
    return {str(p.relative_to(root)).replace("\\", "/"): p for p in root.rglob("*") if p.is_file()}


def model_terms(model_id: str) -> dict:
    """{model, license, license_name, license_link, files: {name: text}, error}"""
    info = {"model": model_id, "license": None, "license_name": None, "license_link": None, "files": {}, "error": None}
    try:
        local = Path(model_id)
        found = _local_files(local) if local.is_dir() else _hub_files(model_id)
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"[:300]
        return info
    readme = found.pop("README.md", None)
    if readme is not None:
        meta = _card_fields(readme.read_text(encoding="utf-8", errors="replace"))
        lic = meta.get("license")
        info["license"] = ", ".join(map(str, lic)) if isinstance(lic, list) else (str(lic) if lic else None)
        info["license_name"] = meta.get("license_name")
        info["license_link"] = meta.get("license_link")
    for name, path in sorted(found.items()):
        if _is_terms(Path(name).name) and path.stat().st_size <= _MAX_FILE:
            info["files"][name] = path.read_text(encoding="utf-8", errors="replace")
    return info


def _shown(model_id: str) -> str:
    """How a source is named in files people may share: a hub id as is, a local folder by its name only."""
    p = Path(model_id)
    return f"local folder {p.name}" if p.is_absolute() else model_id


def _folder_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", Path(model_id).name if Path(model_id).is_absolute() else model_id)


def _label(t: dict) -> str:
    if t["license"] in (None, "other") and t["license_name"]:
        return str(t["license_name"])
    return t["license"] or "unknown"


def write(out: Path, spec: ModelSpec, edits: list[dict], name: str) -> dict:
    """Write the license files, README.md and notes into the export folder. Returns a summary for the result."""
    sources = source_models(spec)
    terms = [model_terms(m) for m in sources]
    warnings, notes, written = [], [], []
    single = len(terms) == 1
    for t in terms:
        if t["error"]:
            warnings.append(f"Couldn't read the license of {_shown(t['model'])} ({t['error']}). Check its terms before "
                            "sharing this export.")
        elif not t["license"] and not t["files"]:
            warnings.append(f"{_shown(t['model'])} doesn't state a license. Check its terms before sharing this export.")
        if not t["files"] and t["license"] in _TEXTS and _TEXTS[t["license"]].is_file():
            t["files"]["LICENSE"] = _TEXTS[t["license"]].read_text(encoding="utf-8")
        for name_ in t["files"]:
            dest = out / (name_ if single else f"licenses/{_folder_name(t['model'])}/{name_}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(t["files"][name_], encoding="utf-8")
            written.append(str(dest.relative_to(out)).replace("\\", "/"))
        for key in {k.strip() for k in (t["license"] or "").split(",")} | {str(t["license_name"] or "")}:
            if key in NOTES and NOTES[key] not in notes:
                notes.append(NOTES[key])

    ids = {t["license"] for t in terms if t["license"]}
    meta = {"license": ids.pop() if len(ids) == 1 and len([t for t in terms if t["license"]]) == len(terms)
            else "other"}
    named = [t for t in terms if t["license_name"]]
    if meta["license"] == "other":
        meta["license_name"] = (named[0]["license_name"] if len(named) == 1 and single
                                else "; ".join(f"{_label(t)} ({_shown(t['model'])})" for t in terms))
    elif named and single:
        meta["license_name"] = named[0]["license_name"]
    links = [t["license_link"] for t in terms if t["license_link"]]
    if single and links:
        meta["license_link"] = links[0]
    hub_ids = [m for m in sources if not Path(m).is_absolute()]
    if hub_ids:
        meta["base_model"] = hub_ids[0] if len(hub_ids) == 1 else hub_ids
        meta["base_model_relation"] = "merge" if len(sources) > 1 else "finetune"
    meta["tags"] = ["waits"]

    lines = ["---", yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip(), "---", "", f"# {name}", "",
             "A modified version of " + ", ".join(f"`{_shown(m)}`" for m in sources) + ", made with "
             "[Waits](https://github.com/dyber-pqc/waits).", "", "## License", ""]
    if single:
        t = terms[0]
        lines.append(f"This model is a derivative of `{_shown(t['model'])}` and is under its license: **{_label(t)}**."
                     + (f" See {', '.join(f'`{w}`' for w in written)}." if written else "")
                     + (f" Terms: {t['license_link']}" if t["license_link"] else ""))
    else:
        lines.append("This model combines the weights of several models, and each one's license applies:")
        lines.append("")
        for t in terms:
            folder = f"licenses/{_folder_name(t['model'])}/"
            has = any(w.startswith(folder) for w in written)
            lines.append(f"- `{_shown(t['model'])}`: **{_label(t)}**" + (f" (see `{folder}`)" if has else "")
                         + (f", {t['license_link']}" if t["license_link"] else ""))
    if notes:
        lines += [""] + [f"- {n}" for n in notes]
    lines += ["", "The license files are copied from the original model's repository. Waits only records them; "
              "check them before you share or use this model.", "", "## Edits", "",
              f"{len(edits)} edit(s), listed in `waits_edit.json`:", ""]
    lines += [f"- {e.get('op', '?')}" + (f" ({e['pattern']})" if e.get("pattern") else "") for e in edits[:40]]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "licenses": [{"model": _shown(t["model"]), "license": _label(t), "link": t["license_link"]} for t in terms],
        "license_files": written, "license_notes": notes, "warnings": warnings,
        "modelfile_license": "\n\n".join(text for t in terms for text in t["files"].values()),
    }


def modelfile(from_line: str, license_text: str) -> str:
    """An Ollama Modelfile, with the license shown by `ollama show --license`."""
    if not license_text.strip():
        return from_line
    return from_line + 'LICENSE """' + license_text.replace('"""', '" " "').strip() + '\n"""\n'

