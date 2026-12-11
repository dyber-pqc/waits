"""End-to-end backend check: every node type runs on a small model and edits are reverted.

    .venv/Scripts/python tests/smoke.py [model_id]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from waits.engine import run_graph  # noqa: E402
from waits.models import DEFAULT_MODEL, get_model  # noqa: E402

MID = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL


def L(src, slot=0):
    return [src, slot]


g = {"nodes": {
    "m": {"type": "LoadModel", "widgets": {"model_id": MID}},
    "p": {"type": "Prompt", "widgets": {"text": "Tell me about your day."}},
    "d": {"type": "ContrastDirection", "widgets": {"layer": 8}, "inputs": {"model": L("m")}},
    "s": {"type": "Steer", "widgets": {"strength": 6}, "inputs": {"model": L("m"), "direction": L("d")}},
    "o": {"type": "Orthogonalize", "inputs": {"model": L("m"), "direction": L("d")}},
    "q": {"type": "Quantize", "widgets": {"bits": 3}, "inputs": {"model": L("m")}},
    "h": {"type": "ScaleHeads", "widgets": {"layers": "0-2", "heads": "0,1", "factor": 0}, "inputs": {"model": L("q")}},
    "n": {"type": "ScaleNeurons", "widgets": {"layers": "3", "neurons": "0-99"}, "inputs": {"model": L("h")}},
    "lr": {"type": "LowRank", "widgets": {"layers": "5", "keep": 0.3}, "inputs": {"model": L("n")}},
    "pr": {"type": "PruneMagnitude", "widgets": {"layers": "6", "sparsity": 0.6}, "inputs": {"model": L("lr")}},
    "nz": {"type": "AddNoise", "widgets": {"layers": "7", "std": 0.2}, "inputs": {"model": L("pr")}},
    "sc": {"type": "ScaleWeights", "widgets": {"layers": "8", "factor": 0.9}, "inputs": {"model": L("nz")}},
    "sk": {"type": "SkipLayers", "widgets": {"layers": "9"}, "inputs": {"model": L("sc")}},
    "bl": {"type": "BlendEdit", "widgets": {"alpha": 0.5}, "inputs": {"base": L("m"), "edited": L("sk")}},
    "g0": {"type": "Generate", "widgets": {"max_tokens": 24}, "inputs": {"model": L("m"), "prompt": L("p")}},
    "g1": {"type": "Generate", "widgets": {"max_tokens": 24}, "inputs": {"model": L("s"), "prompt": L("p")}},
    "g2": {"type": "Generate", "widgets": {"max_tokens": 24}, "inputs": {"model": L("o"), "prompt": L("p")}},
    "g3": {"type": "Generate", "widgets": {"max_tokens": 24}, "inputs": {"model": L("bl"), "prompt": L("p")}},
    "c": {"type": "Compare", "inputs": {"a": L("g0"), "b": L("g1")}},
    "pp0": {"type": "Perplexity", "inputs": {"model": L("m")}},
    "pp1": {"type": "Perplexity", "inputs": {"model": L("sk")}},
    "i": {"type": "InspectWeights", "widgets": {"param": ""}, "inputs": {"model": L("h")}},
}}

lm = get_model(MID)
before = {k: v.detach().clone() for k, v in lm.model.state_dict().items()}

events = []
t = time.time()
run_graph(g, events.append)
print(f"run 1: {time.time() - t:.1f}s")
errs = [e for e in events if e["event"] == "error"]
res = {e["node"]: e["ui"] for e in events if e["event"] == "result"}
for e in errs:
    print("ERROR", e)
for k in ("g0", "g1", "g2", "g3"):
    print(f"{k}: {res[k]['text']!r}")
print("compare:", {k: res["c"][k] for k in ("mean_kl", "max_kl", "agree", "first_divergence")})
print("ppl base", res["pp0"]["ppl"], "edited", res["pp1"]["ppl"])
print("inspect", res["i"]["param"], "rel_change", res["i"]["rel_change"])

after = lm.model.state_dict()
drift = max((after[k].float() - before[k].float()).abs().max().item() for k in before)
print("max drift after run (must be 0):", drift)

events2 = []
t = time.time()
run_graph(g, events2.append)
cached = sum(1 for e in events2 if e.get("cached"))
print(f"run 2 (cached): {time.time() - t:.2f}s, {cached} cached results")
assert not errs and drift == 0, "smoke test failed"
print("SMOKE OK")
