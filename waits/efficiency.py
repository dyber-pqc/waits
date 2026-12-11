"""What an edited model costs to run: tokens, time, measured energy, and size as deployed."""
from __future__ import annotations

import json
import time

from . import analysis as A
from .energy import meter
from .models import Arch, parse_index_set
from .ops import ModelSpec, _named_params, materialize, select_params

# Bits per weight when deployed. Integer formats carry per-block scales (GGUF Q8_0 = 8.5, Q4_0 = 4.5 bits).
PRECISION_BITS = {"float32": 32, "bfloat16": 16, "float16": 16, "int8": 8.5, "int4": 4.5}


def _flat_ops(ops: list[dict]):
    for o in ops:
        yield o
        if o["op"] == "blend":
            yield from _flat_ops([json.loads(x) for x in o["inner"]])


def deployed_size(lm, spec: ModelSpec, precision: str) -> dict:
    """Weight bytes if this edited model were exported: skipped layers dropped, Quantize'd weights at their bits,
    everything else at `precision`. Call inside materialize(spec) (or with the unedited model loaded)."""
    base_bits = PRECISION_BITS[precision]
    ops = list(_flat_ops(spec.describe()))
    skipped: set[int] = set()
    bits: dict[int, float] = {}
    for o in ops:
        if o["op"] == "skip":
            skipped |= set(parse_index_set(o["layers"], lm.arch.n_layers))
        elif o["op"] == "quantize":
            for _, p in select_params(lm, o["pattern"], o["layers"]):
                bits[id(p)] = min(bits.get(id(p), 99), int(o["bits"]) + (0.5 if int(o["bits"]) < 16 else 0))
    total = fp32 = 0.0
    n_params = 0
    for name, p in _named_params(lm):
        fp32 += p.numel() * 4
        li = Arch.layer_of(name)
        if li is not None and li in skipped:
            continue
        n_params += p.numel()
        total += p.numel() * min(base_bits, bits.get(id(p), base_bits)) / 8
    return {"mb": total / 2**20, "fp32_mb": fp32 / 2**20, "params": n_params, "layers_removed": len(skipped)}


def measure_loaded(lm, spec: ModelSpec, prompts: list[str], max_tokens: int, chat: bool, precision: str,
                   watts: float, progress=None, label="model") -> dict:
    """Generate an answer to each prompt (greedy, until end-of-answer or max_tokens) and measure it.
    `lm` must be the materialized `spec`. watts <= 0 means read the CPU's energy meter (None if it has none)."""
    m = meter() if watts <= 0 else None
    size = deployed_size(lm, spec, precision)
    A.generate(lm, A.build_prompt_ids(lm, "Hi", chat), 2, 0.0, 1.0, 0)  # warm-up
    rows = []
    for i, p in enumerate(prompts):
        if progress:
            progress(i, len(prompts), label)
        ids = A.build_prompt_ids(lm, p, chat)
        plain = A.build_prompt_ids(lm, p, False)
        e0 = m.joules() if m else 0.0
        t0 = time.perf_counter()
        new_ids, text, _ = A.generate(lm, ids, max_tokens, 0.0, 1.0, 0)
        dt = time.perf_counter() - t0
        j = (m.joules() - e0) if m else (dt * watts if watts > 0 else None)
        rows.append({"prompt": p, "text": text, "prompt_tokens": len(ids),
                     "template_tokens": max(0, len(ids) - len(plain)) if chat else 0,
                     "answer_tokens": len(new_ids), "cut": len(new_ids) >= max_tokens, "seconds": dt,
                     "joules": j})
    n = len(rows)
    known = rows[0]["joules"] is not None
    ans = sum(r["answer_tokens"] for r in rows)
    secs = sum(r["seconds"] for r in rows)
    j = sum(r["joules"] for r in rows) if known else 0.0
    ratio = size["mb"] / size["fp32_mb"] if size["fp32_mb"] else 1.0
    return {
        "rows": rows,
        "summary": {
            "answer_tokens": ans / n, "prompt_tokens": sum(r["prompt_tokens"] for r in rows) / n,
            "template_tokens": sum(r["template_tokens"] for r in rows) / n, "cut": sum(r["cut"] for r in rows),
            "s_per_answer": secs / n, "ms_per_token": 1000 * secs / max(ans, 1), "tok_per_s": ans / secs if secs else 0,
            # whole CPU package while answering (includes idle draw and whatever else is running)
            "j_per_answer": j / n if known else None,
            "j_per_token": j / ans if (known and ans) else None,
            "watts": j / secs if (known and secs) else None,
            "mb": size["mb"], "fp32_mb": size["fp32_mb"], "params": size["params"],
            "layers_removed": size["layers_removed"],
            # Waits runs float32 and only simulates edits. Decoding is mostly limited by reading every weight once
            # per token, so energy as deployed scales roughly with the bytes of weights that remain.
            "est_j_per_answer": j / n * ratio if known else None,
        },
        "meter": m.path.split("(")[1].split(")")[0] if m else None,
    }


def measure(spec: ModelSpec, prompts, max_tokens, chat, precision, watts, progress=None, label="model") -> dict:
    with materialize(spec) as lm:
        return measure_loaded(lm, spec, prompts, max_tokens, chat, precision, watts, progress, label)
