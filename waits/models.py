"""Model loading, caching, and architecture adapters.

One base model per id is kept in memory. Edits never mutate it permanently: the
engine snapshots the tensors an edit touches, applies the edit, runs, then restores.
"""
from __future__ import annotations

from pathlib import Path

import re
import threading
from collections import OrderedDict

import torch

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Single lock: there is one live copy of each model, so runs are serialized.
MODEL_LOCK = threading.RLock()

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.")


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class Arch:
    """Minimal adapter over HF causal LMs (Llama/Qwen/Mistral/Gemma-style and GPT-2)."""

    def __init__(self, model):
        self.model = model
        cfg = model.config
        self.n_layers = getattr(cfg, "num_hidden_layers", None) or cfg.n_layer
        self.n_heads = getattr(cfg, "num_attention_heads", None) or cfg.n_head
        self.hidden = getattr(cfg, "hidden_size", None) or cfg.n_embd
        self.head_dim = getattr(cfg, "head_dim", None) or self.hidden // self.n_heads

        if hasattr(model, "model") and hasattr(model.model, "layers"):
            self.family = "llama"
            self.layers = model.model.layers
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            self.family = "gpt2"
            self.layers = model.transformer.h
        else:
            raise ValueError(f"Unsupported architecture: {type(model).__name__}")

    # --- structural handles -------------------------------------------------
    def attn_out(self, i: int):
        """(weight, axis along which heads are laid out)."""
        L = self.layers[i]
        if self.family == "llama":
            return L.self_attn.o_proj.weight, 1  # Linear [hidden, heads*hd]
        return L.attn.c_proj.weight, 0  # Conv1D [heads*hd, hidden]

    def mlp_out(self, i: int):
        """(weight, axis along which MLP neurons are laid out)."""
        L = self.layers[i]
        if self.family == "llama":
            mlp = L.mlp
            if not hasattr(mlp, "down_proj"):
                raise ValueError("This model's MLP has no down_proj (MoE?)")
            return mlp.down_proj.weight, 1  # Linear [hidden, intermediate]
        return L.mlp.c_proj.weight, 0  # Conv1D [intermediate, hidden]

    def resid_writers(self, include_embed: bool):
        """Matrices/biases that write into the residual stream: (name, tensor, hidden_axis)."""
        out = []
        for i, L in enumerate(self.layers):
            if self.family == "llama":
                mods = [("self_attn.o_proj", L.self_attn.o_proj)]
                if hasattr(L.mlp, "down_proj"):
                    mods.append(("mlp.down_proj", L.mlp.down_proj))
                for n, m in mods:
                    out.append((f"layers.{i}.{n}.weight", m.weight, 0))
                    if m.bias is not None:
                        out.append((f"layers.{i}.{n}.bias", m.bias, 0))
            else:
                for n, m in (("attn.c_proj", L.attn.c_proj), ("mlp.c_proj", L.mlp.c_proj)):
                    out.append((f"h.{i}.{n}.weight", m.weight, 1))
                    out.append((f"h.{i}.{n}.bias", m.bias, 0))
        if include_embed:
            emb = self.model.get_input_embeddings()
            out.append(("embed", emb.weight, 1))
        return out

    @staticmethod
    def layer_of(name: str):
        m = _LAYER_RE.search(name)
        return int(m.group(1)) if m else None


class Loaded:
    def __init__(self, model_id: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.id = model_id
        self.device, self.dtype = pick_device()
        # Bandit B615 reviewed: the user picks the model and wants its current version; no remote code runs
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)  # nosec B615
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype, trust_remote_code=False)  # nosec B615
        self.model.to(self.device).eval()
        self.arch = Arch(self.model)
        self._param_index = None

    def params(self):
        if self._param_index is None:
            seen = set()
            rows = []
            for name, p in self.model.named_parameters(remove_duplicate=False):
                if id(p) in seen:
                    continue  # tied weights show once
                seen.add(id(p))
                rows.append({
                    "name": name,
                    "shape": list(p.shape),
                    "numel": p.numel(),
                    "layer": Arch.layer_of(name),
                })
            self._param_index = rows
        return self._param_index

    def summary(self):
        a = self.arch
        n = sum(r["numel"] for r in self.params())
        return {
            "id": self.id, "device": self.device, "dtype": str(self.dtype).replace("torch.", ""),
            "family": a.family, "n_layers": a.n_layers, "n_heads": a.n_heads,
            "hidden": a.hidden, "head_dim": a.head_dim, "n_params": n,
            "has_chat_template": bool(getattr(self.tokenizer, "chat_template", None)),
        }


_CACHE: "OrderedDict[str, Loaded]" = OrderedDict()
MAX_LOADED = 3


_HF_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$")


def check_model_id(model_id: str) -> str:
    """A Hugging Face repo id ("org/name") or an existing local folder. Never a network path."""
    mid = (model_id or "").strip()
    if not mid:
        raise ValueError("No model id given")
    if mid.startswith(("\\\\", "//")):
        raise ValueError("Network paths aren't allowed as models")
    if _HF_ID.match(mid) and ".." not in mid:
        return mid
    p = Path(mid).expanduser()
    if p.is_dir():
        r = p.resolve()
        if str(r).startswith(("\\\\", "//")):
            raise ValueError("Network paths aren't allowed as models")
        return str(r)
    raise ValueError(f"Not a Hugging Face model id (like org/name) or a local model folder: {mid!r}")


def get_model(model_id: str) -> Loaded:
    model_id = check_model_id(model_id)
    with MODEL_LOCK:
        if model_id in _CACHE:
            _CACHE.move_to_end(model_id)
            return _CACHE[model_id]
        lm = Loaded(model_id)
        _CACHE[model_id] = lm
        while len(_CACHE) > MAX_LOADED:
            _CACHE.popitem(last=False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return lm


def parse_index_set(spec: str, upper: int) -> list[int]:
    """'all' | '3' | '0,2,5' | '4-8' | '0-3,10' -> sorted ints in [0, upper)."""
    spec = (spec or "").strip().lower()
    if spec in ("", "all", "*"):
        return list(range(upper))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(-?\d+)\s*(?:-|\.\.|:)\s*(-?\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            a, b = (a + upper if a < 0 else a), (b + upper if b < 0 else b)
            out.update(range(a, b + 1))
        else:
            v = int(part)
            out.add(v + upper if v < 0 else v)
    return sorted(i for i in out if 0 <= i < upper)
