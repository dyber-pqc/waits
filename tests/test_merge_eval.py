"""Merge identities, eval suites, refusal rate and Sweep's eval metric.

    .venv/Scripts/python tests/test_merge_eval.py
Downloads HuggingFaceTB/SmolLM2-135M (the base model the Instruct model was tuned from).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waits.engine import run_graph  # noqa: E402

INSTRUCT = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE = "HuggingFaceTB/SmolLM2-135M"


def L(src, slot=0):
    return [src, slot]


def merge(a, b, base=None, **w):
    inp = {"a": L(a), "b": L(b)}
    if base:
        inp["base"] = L(base)
    return {"type": "Merge", "widgets": w, "inputs": inp}


def ppl(m):
    return {"type": "Perplexity", "inputs": {"model": L(m)}}


nodes = {
    "i": {"type": "LoadModel", "widgets": {"model_id": INSTRUCT}},
    "b": {"type": "LoadModel", "widgets": {"model_id": BASE}},
    "lin0": merge("i", "b", method="linear", t=0.0),
    "lin1": merge("i", "b", method="linear", t=1.0),
    "lin5": merge("i", "b", method="linear", t=0.5),
    "slerp": merge("i", "b", method="slerp", t=0.5),
    "ties_self": merge("i", "i", "b", method="ties", t=0.5, density=1.0),
    "dare_self": merge("i", "i", "b", method="dare", t=0.5, density=1.0),
    "ta": merge("b", "i", "b", method="task_arithmetic", t=1.0),
    "ties": merge("i", "b", "b", method="ties", t=0.5, density=0.3),
    "partial": merge("i", "b", method="linear", t=1.0, pattern="mlp", layers="0-9"),
    "q": {"type": "Quantize", "widgets": {"bits": 3}, "inputs": {"model": L("i")}},
    "ev_facts": {"type": "Eval", "widgets": {"suite": "facts"}, "inputs": {"model": L("q"), "reference": L("i")}},
    "ev_gram": {"type": "Eval", "widgets": {"suite": "grammar"}, "inputs": {"model": L("i")}},
    "ev_arith": {"type": "Eval", "widgets": {"suite": "arithmetic"}, "inputs": {"model": L("i")}},
    "ev_custom": {"type": "Eval", "widgets": {"suite": "custom"}, "inputs": {"model": L("lin5")}},
    "ref": {"type": "RefusalRate", "widgets": {"max_tokens": 24}, "inputs": {"model": L("i")}},
    "sc": {"type": "ScaleWeights", "widgets": {"pattern": "mlp", "factor": 1.0}, "inputs": {"model": L("i")}},
    "sw": {"type": "Sweep", "widgets": {"target": "sc", "param": "factor", "start": 0.5, "stop": 1.0, "steps": 3,
                                         "sample_tokens": 0, "eval": "facts"},
           "inputs": {"model": L("sc"), "reference": L("i")}},
}
for k in ("i", "b", "lin0", "lin1", "lin5", "slerp", "ties_self", "dare_self", "ta", "ties", "partial"):
    nodes["p_" + k] = ppl(k)

ev = []
t = time.time()
run_graph({"nodes": nodes}, ev.append)
print(f"ran in {time.time() - t:.1f}s")
errs = [e for e in ev if e["event"] == "error"]
assert not errs, errs
R = {e["node"]: e["ui"] for e in ev if e["event"] == "result"}
P = {k[2:]: R[k]["ppl"] for k in R if k.startswith("p_")}
for k, v in P.items():
    print(f"ppl {k:<10} {v}")


def same(x, y):
    return abs(P[x] - P[y]) / P[y] < 1e-3


assert same("lin0", "i"), "linear t=0 must equal A"
assert same("lin1", "b"), "linear t=1 must equal B"
assert same("ties_self", "i"), "TIES of a model with itself must be itself"
assert same("dare_self", "i"), "DARE (density 1) of a model with itself must be itself"
assert same("ta", "i"), "base + 1x(instruct - base) must equal instruct"
assert not same("partial", "i") and not same("partial", "b")

f = R["ev_facts"]
print(f"facts: 3-bit {f['acc']} vs ref {f['ref_acc']}, broke {f['broke']}, fixed {f['fixed']}")
print("grammar acc", R["ev_gram"]["acc"], "| arithmetic acc", R["ev_arith"]["acc"], "| custom", R["ev_custom"]["acc"])
r = R["ref"]
print(f"refusal rate {r['rate']} over {r['n']} prompts; first reply: {r['rows'][0]['text']!r}")
sw = R["sw"]
print("sweep acc:", [(p["v"], p["acc"]) for p in sw["points"]], "ref", sw["ref_acc"])
assert sw["points"][-1]["acc"] == sw["ref_acc"], "factor 1.0 must score like the reference"
print("MERGE+EVAL OK")
