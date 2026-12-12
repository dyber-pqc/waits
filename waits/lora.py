"""LoRA adapters: apply a published adapter to a model, or extract one from the difference between two models.

Adapters are read and written in the PEFT format (adapter_config.json + adapter_model.safetensors), so they work
with the rest of the Hugging Face tools. Only safetensors files are read: pickled .bin adapters can run code
when loaded, so they're refused.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .models import check_model_id
from .paths import EXPORT_DIR

_FILES = ["adapter_config.json", "adapter_model.safetensors", "README.md", "LICENSE*", "license*"]
_LOADED: dict[str, dict] = {}
_KEY = re.compile(r"^(?:base_model\.model\.)?(.+?)\.(lora_[AB])(?:\.[A-Za-z0-9_]+)?\.weight$")


def resolve(source: str) -> str:
    """An export folder name, a local folder, or a Hugging Face repo id -> a local folder with the adapter."""
    s = (source or "").strip()
    if not s:
        raise ValueError("Name an adapter: a Hugging Face id (org/name), a local folder, or an export folder name")
    if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,199}", s) and ".." not in s and (EXPORT_DIR / s).is_dir():
        return str((EXPORT_DIR / s).resolve())
    s = check_model_id(s)
    p = Path(s)
    if p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download

    # Bandit B615 reviewed: the user picks the adapter; only its config, safetensors and text files are fetched
    try:
        root = snapshot_download(s, allow_patterns=_FILES, local_files_only=True)  # nosec B615
        if not (Path(root) / "adapter_config.json").is_file():
            raise FileNotFoundError
    except Exception:  # noqa: BLE001
        root = snapshot_download(s, allow_patterns=_FILES)  # nosec B615
    return str(Path(root).resolve())


def load(folder: str) -> dict:
    """{config, modules: {module_name: (A, B, scaling)}, skipped: [...]} for the adapter in `folder`."""
    if folder in _LOADED:
        return _LOADED[folder]
    root = Path(folder)
    cfg_p, w_p = root / "adapter_config.json", root / "adapter_model.safetensors"
    if not cfg_p.is_file():
        raise ValueError("No adapter_config.json there: is this a LoRA adapter?")
    if not w_p.is_file():
        if (root / "adapter_model.bin").is_file():
            raise ValueError("This adapter is only saved as a pickled .bin file, which can run code when it's loaded. "
                             "Waits only reads adapter_model.safetensors.")
        raise ValueError("No adapter_model.safetensors there")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
        raise ValueError(f"This is a {cfg.get('peft_type')} adapter; Waits applies LoRA adapters only")
    tensors = load_file(str(w_p))
    pairs: dict[str, dict] = {}
    skipped = []
    for k, v in tensors.items():
        m = _KEY.match(k)
        if not m:
            skipped.append(k)
            continue
        pairs.setdefault(m.group(1), {})[m.group(2)] = v.float()
    alpha0 = float(cfg.get("lora_alpha", cfg.get("r", 8)))
    alpha_pat = cfg.get("alpha_pattern") or {}
    modules = {}
    for name, ab in pairs.items():
        if "lora_A" not in ab or "lora_B" not in ab:
            skipped.append(name)
            continue
        r = ab["lora_A"].shape[0]  # the tensor's own shape is the truth, whatever rank_pattern says
        alpha = next((float(v) for p, v in alpha_pat.items() if re.search(p, name)), alpha0)
        scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
        modules[name] = (ab["lora_A"], ab["lora_B"], scaling)
    if not modules:
        raise ValueError("No LoRA weights found in adapter_model.safetensors")
    out = {"config": cfg, "modules": modules, "skipped": skipped}
    _LOADED[folder] = out
    return out


def _is_conv1d(module) -> bool:
    return type(module).__name__ == "Conv1D"  # GPT-2 stores weights as [in, out]


def apply(lm, folder: str, scale: float, touch):
    ad = load(folder)
    mods = dict(lm.model.named_modules())
    n = 0
    missing = []
    for name, (A, B, scaling) in ad["modules"].items():
        mod = mods.get(name)
        if mod is None or not hasattr(mod, "weight"):
            missing.append(name)
            continue
        p = mod.weight
        delta = (B @ A) * (scaling * scale)
        if _is_conv1d(mod) or ad["config"].get("fan_in_fan_out"):
            delta = delta.T
        if tuple(delta.shape) != tuple(p.shape):
            raise ValueError(f"Adapter shape {tuple(delta.shape)} doesn't fit {name} {tuple(p.shape)}: "
                             "was it made for a different model?")
        touch(p)
        p.add_(delta.to(p.device, p.dtype))
        n += 1
    if missing and not n:
        raise ValueError(f"None of the adapter's modules exist in this model (first: {missing[0]}). "
                         "Was it made for a different model?")
    return n, missing


def info(folder: str) -> dict:
    ad = load(folder)
    c = ad["config"]
    ranks = sorted({A.shape[0] for A, _, _ in ad["modules"].values()})
    return {"base": c.get("base_model_name_or_path"), "r": ranks, "alpha": c.get("lora_alpha"),
            "targets": c.get("target_modules"), "n_modules": len(ad["modules"]),
            "skipped": len(ad["skipped"]), "rslora": bool(c.get("use_rslora"))}


# ---------------------------------------------------------------------------
def extract(base_w: dict, tuned_w: dict, modules: dict, rank: int, pattern: str, progress=None):
    """Low-rank (SVD) approximation of tuned - base for every changed 2-D linear weight.

    Returns (tensors in PEFT layout, per-module report, names of changed tensors that LoRA can't hold)."""
    rx = re.compile(pattern) if pattern else None
    tensors, rows, other = {}, [], []
    names = [k for k in tuned_w if k in base_w]
    for i, k in enumerate(names):
        if progress and i % 8 == 0:
            progress(i, len(names), "decomposing")
        d = tuned_w[k].float() - base_w[k].float()
        if not bool(d.abs().max() > 0):
            continue
        mod_name = k[:-len(".weight")] if k.endswith(".weight") else None
        mod = modules.get(mod_name) if mod_name else None
        is_lin = mod is not None and (type(mod).__name__ in ("Linear", "Conv1D")) and d.dim() == 2
        is_head = mod_name is not None and ("lm_head" in mod_name or "embed" in mod_name or "wte" in mod_name)
        if not is_lin or is_head or (rx and not rx.search(k)):
            other.append(k)
            continue
        if type(mod).__name__ == "Conv1D":
            d = d.T  # PEFT keeps [out, in]
        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        r = max(1, min(int(rank), S.numel()))
        B = (U[:, :r] * S[:r]).contiguous()
        A = Vh[:r].contiguous()
        kept = (S[:r] ** 2).sum() / (S ** 2).sum().clamp_min(1e-20)
        tensors[f"base_model.model.{mod_name}.lora_A.weight"] = A
        tensors[f"base_model.model.{mod_name}.lora_B.weight"] = B
        rows.append({"module": mod_name, "shape": list(d.shape), "kept": round(kept.item(), 4),
                     "rel": round((d.norm() / (base_w[k].float().norm() + 1e-12)).item(), 6)})
    return tensors, rows, other


def save(out: Path, tensors: dict, rank: int, base_id: str, fan_in_fan_out: bool, dtype):
    out.mkdir(parents=True, exist_ok=True)
    targets = sorted({k.split(".lora_")[0].rsplit(".", 1)[-1] for k in tensors})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": int(rank), "lora_alpha": int(rank),
           "lora_dropout": 0.0, "bias": "none", "target_modules": targets, "fan_in_fan_out": bool(fan_in_fan_out),
           "use_rslora": False, "inference_mode": True, "base_model_name_or_path": base_id}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file({k: v.to(dtype).contiguous() for k, v in tensors.items()}, str(out / "adapter_model.safetensors"),
              metadata={"format": "pt"})
    return cfg
