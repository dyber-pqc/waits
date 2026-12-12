"""Write an edited model to disk as a normal Hugging Face folder (safetensors),
optionally convert it to GGUF, and verify the files reproduce the in-app model.

Weight edits are already in the materialized tensors. Activation edits are baked
where that is exact:
  * Skip Layers  -> the layers are removed and the rest renumbered.
  * Steer        -> added as an MLP output bias at that layer (GPT-2 has one; for
                    Llama-architecture models `mlp_bias` is switched on with zero
                    biases elsewhere). Other architectures: exported without it, with a warning.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import licenses
from .models import parse_index_set
from .ops import DIRECTIONS, ModelSpec, materialize
from .paths import EXPORT_DIR

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
_LAYER_KEY = re.compile(r"^(.*?(?:^|\.)(?:layers|h)\.)(\d+)(\..*)$")
VERIFY_TEXT = "The capital of France is Paris. Water boils at one hundred degrees."


def _activation_ops(ops: list[dict]):
    for o in ops:
        if o["op"] in ("steer", "skip", "csteer"):
            yield o
        elif o["op"] == "blend":
            yield from _activation_ops([json.loads(x) for x in o["inner"]])


def _enable_mlp_bias(cfg, sd: dict):
    """Switch a Llama config's mlp_bias on, with zero biases wherever there's none yet."""
    cfg.mlp_bias = True
    for k in list(sd):
        if re.search(r"mlp\.(gate_proj|up_proj|down_proj)\.weight$", k):
            b = k[:-len("weight")] + "bias"
            if b not in sd:
                sd[b] = torch.zeros(sd[k].shape[0])


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or "waits-export"


def _find_converter():
    """llama.cpp's converter, from LLAMA_CPP_DIR only (never from a graph, never from a network share)."""
    root = os.environ.get("LLAMA_CPP_DIR", "").strip()
    if not root or root.startswith(("\\\\", "//")):
        return None
    p = (Path(root).expanduser() / "convert_hf_to_gguf.py").resolve()
    if str(p).startswith(("\\\\", "//")) or not p.is_file():
        return None
    return p


def _python_exe():
    """A real Python to run the converter. In the desktop build sys.executable is Waits.exe itself."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    return shutil.which("python") or shutil.which("py")


def export_model(spec: ModelSpec, name: str, dtype: str, verify: bool, gguf: str, progress):
    name = safe_name(name)
    out = EXPORT_DIR / name
    tdtype = DTYPES[dtype]
    warnings: list[str] = []
    baked: list[str] = []
    t0 = time.time()

    progress(0, 4, "materializing edits")
    with materialize(spec) as lm:
        model, arch = lm.model, lm.arch
        cfg = copy.deepcopy(model.config)
        n_layers = arch.n_layers

        # 1) edited weights -> CPU copies in the target dtype (tied tensors once)
        sd, seen = {}, set()
        for k, v in model.state_dict().items():
            if v.data_ptr() in seen:
                continue
            seen.add(v.data_ptr())
            sd[k] = v.detach().to("cpu", torch.float32).clone()

        # 2) bake activation edits
        act = list(_activation_ops(spec.describe()))
        skips: set[int] = set()
        for o in act:
            if o["op"] == "skip":
                skips |= set(parse_index_set(o["layers"], n_layers))
        if any(o["op"] == "csteer" for o in act):
            warnings.append("Conditional Steer runs inside Waits only: a plain model file can't check a prompt's topic, "
                            "so it was exported without it. waits_edit.json records it.")
        for o in act:
            if o["op"] != "steer":
                continue
            raw = DIRECTIONS.get(o["dir"])
            if raw is None:
                warnings.append("A steering direction was not computed; run the graph first.")
                continue
            vec = raw.float().cpu() * float(o["strength"])
            for li in parse_index_set(str(o["layer"]), n_layers):
                if li in skips:
                    warnings.append(f"Steer at layer {li} dropped: that layer is skipped.")
                    continue
                wkey = next((k for k in sd if re.search(rf"(?:^|\.)(?:layers|h)\.{li}\.mlp\.(?:down_proj|c_proj)\.weight$", k)), None)
                if wkey is None:
                    warnings.append(f"Steer at layer {li}: no MLP output projection found; not exported.")
                    continue
                bkey = wkey[:-len("weight")] + "bias"
                if bkey not in sd:
                    if getattr(cfg, "model_type", "") == "llama" and hasattr(cfg, "mlp_bias"):
                        _enable_mlp_bias(cfg, sd)
                    else:
                        warnings.append(f"Steer can't be baked into a {cfg.model_type} model (its MLP has no bias); "
                                        "exported without steering.")
                        break
                sd[bkey] = sd[bkey] + vec
                baked.append(f"steer → layer {li} MLP bias (strength {o['strength']})")

        # Bake Steering may have added an MLP bias to a Llama model that has none
        if any(k.endswith("mlp.down_proj.bias") for k in sd) and getattr(cfg, "model_type", "") == "llama" \
                and hasattr(cfg, "mlp_bias"):
            _enable_mlp_bias(cfg, sd)

        if skips:
            keep = [i for i in range(n_layers) if i not in skips]
            remap = {old: new for new, old in enumerate(keep)}
            new_sd = {}
            for k, v in sd.items():
                m = _LAYER_KEY.match(k)
                if m:
                    i = int(m.group(2))
                    if i in skips:
                        continue
                    k = f"{m.group(1)}{remap[i]}{m.group(3)}"
                new_sd[k] = v
            sd = new_sd
            if hasattr(cfg, "num_hidden_layers"):
                cfg.num_hidden_layers = len(keep)
            if hasattr(cfg, "n_layer"):
                cfg.n_layer = len(keep)
            if getattr(cfg, "layer_types", None):
                cfg.layer_types = [cfg.layer_types[i] for i in keep]
            baked.append(f"removed layers {sorted(skips)} → {len(keep)} layers")

        # reference logits from the live edited model, for verification
        ref = None
        if verify:
            ids = lm.tokenizer(VERIFY_TEXT, return_tensors="pt")["input_ids"].to(lm.device)
            ref = (ids.cpu(), model(ids).logits[0].float().cpu())
        tokenizer = lm.tokenizer
        gen_cfg = getattr(model, "generation_config", None)

    # 3) write files
    progress(1, 4, "writing safetensors")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    sd = {k: v.to(tdtype).contiguous() for k, v in sd.items()}
    save_file(sd, out / "model.safetensors", metadata={"format": "pt"})
    cfg.dtype = tdtype
    cfg.save_pretrained(out)
    tokenizer.save_pretrained(out)
    if gen_cfg is not None:
        gen_cfg.save_pretrained(out)
    del sd

    # the source models' licenses (and a README model card, which the GGUF converter also reads)
    progress(1, 4, "copying the model's license")
    try:
        lic = licenses.write(out, spec, spec.describe(), name)
    except Exception as e:  # noqa: BLE001
        lic = {"licenses": [], "license_files": [], "license_notes": [], "modelfile_license": "",
               "warnings": [f"Couldn't copy the model's license ({type(e).__name__}: {e}). Check its terms "
                            "before sharing this export."]}
    warnings += lic["warnings"]
    (out / "waits_edit.json").write_text(json.dumps({
        "base_model": spec.base, "edits": spec.describe(), "baked": baked, "warnings": warnings,
        "dtype": dtype, "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "licenses": lic["licenses"], "license_files": lic["license_files"],
    }, indent=2))

    # 4) verify by reloading the folder like any other user would
    check = None
    if ref is not None:
        progress(2, 4, "verifying reload")
        from transformers import AutoModelForCausalLM

        m2 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()  # nosec B615
        with torch.no_grad():
            got = m2(ref[0]).logits[0].float()
        diff = (got - ref[1]).abs().max().item()
        agree = (got.argmax(-1) == ref[1].argmax(-1)).float().mean().item()
        check = {"max_logit_diff": round(diff, 5), "top1_agree": round(agree, 4),
                 "ok": agree >= 0.95, "n_tokens": int(ref[0].shape[1])}
        if not check["ok"]:
            warnings.append("Reloaded model's predictions differ from the in-app model; see check.")
        del m2

    # 5) optional GGUF
    gguf_file = None
    if gguf != "off":
        progress(3, 4, "converting to GGUF")
        conv, py = _find_converter(), _python_exe()
        if conv is None:
            warnings.append("GGUF skipped: set the LLAMA_CPP_DIR environment variable to a local llama.cpp checkout "
                            "(it needs convert_hf_to_gguf.py), then restart Waits.")
        elif py is None:
            warnings.append("GGUF skipped: the converter needs a Python install with llama.cpp's requirements on PATH.")
        else:
            target = out / f"{name}.{gguf}.gguf"
            r = subprocess.run([py, str(conv), str(out), "--outfile", str(target), "--outtype", gguf],
                               capture_output=True, text=True, timeout=7200)
            if r.returncode == 0 and target.exists():
                gguf_file = target.name
            else:
                tail = (r.stderr or r.stdout).strip().splitlines()[-6:]
                warnings.append("GGUF conversion failed:\n" + "\n".join(tail))

    (out / "Modelfile").write_text(licenses.modelfile(f"FROM ./{gguf_file}\n" if gguf_file else "FROM .\n",
                                                      lic["modelfile_license"]), encoding="utf-8")

    files = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    progress(4, 4, "done")
    return {
        "path": str(out), "name": name, "files": files, "size_mb": round(size / 2**20, 1),
        "baked": baked, "warnings": warnings, "check": check, "gguf": gguf_file,
        "seconds": round(time.time() - t0, 1), "n_edits": len(spec.ops),
        "licenses": lic["licenses"], "license_notes": lic["license_notes"],
    }
