"""Efficiency node: size accounting, energy measurement, and a "be brief" steer that cuts tokens and joules.

    .venv\\Scripts\\python -u tests\\test_efficiency.py [model_id]

Uses Qwen2.5-0.5B-Instruct by default (~6 minutes on a laptop CPU). Energy is read from the CPU's own meter
when Windows exposes one (Intel RAPL via the "Energy Meter" counters); otherwise those checks are skipped.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waits.energy import meter  # noqa: E402
from waits.engine import run_graph  # noqa: E402
from waits.evalsets import CONCISE_LONG, CONCISE_SHORT  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
TEST = ["How does a microwave heat food?", "What is photosynthesis?", "Why do we have tides?",
        "What is the capital of Australia?", "How do I make a cup of tea?", "What does RAM do in a computer?"]
t_start = time.time()


def node(t, inputs=None, **w):
    return {"type": t, "inputs": inputs or {}, "widgets": w}


def run(nodes):
    out = {}
    run_graph({"nodes": nodes}, lambda e: out.__setitem__(e["node"], e) if e.get("event") in ("result", "error") else None)
    for k, e in out.items():
        assert e["event"] == "result", (k, e.get("message"))
    return {k: e["ui"] for k, e in out.items() if e.get("ui")}


M = ["i", 0]
m = meter()
print(f"Energy meter: {m.path if m else 'none (energy checks skipped)'}", flush=True)

# 1) Size as deployed: bf16 = 2 bytes/param, int4 Quantize ~4.5 bits, Skip Layers drops those layers' weights
g = {"i": node("LoadModel", model_id=MODEL),
     "q": node("Quantize", {"model": M}, bits=4),
     "k": node("SkipLayers", {"model": M}, layers="18-23"),
     "e0": node("Efficiency", {"model": M}, prompts=TEST[3], max_tokens=16),
     "eq": node("Efficiency", {"model": ["q", 0]}, prompts=TEST[3], max_tokens=16),
     "ek": node("Efficiency", {"model": ["k", 0]}, prompts=TEST[3], max_tokens=16),
     "ew": node("Efficiency", {"model": M}, prompts=TEST[3], max_tokens=16, watts=15)}
u = run(g)
s0, sq, sk = u["e0"]["model"], u["eq"]["model"], u["ek"]["model"]
print(f"1) weights as deployed: bf16 {s0['mb']:.0f} MB · Quantize 4-bit {sq['mb']:.0f} MB · "
      f"6 layers skipped {sk['mb']:.0f} MB ({sk['layers_removed']} removed) · float32 {s0['fp32_mb']:.0f} MB", flush=True)
assert abs(s0["mb"] / s0["fp32_mb"] - 0.5) < 1e-3
assert sq["mb"] < s0["mb"] * 0.6, "4-bit weights should be well under bf16"
assert sk["layers_removed"] == 6 and sk["mb"] < s0["mb"] and sk["params"] < s0["params"]
assert s0["template_tokens"] > 0, "chat template tokens should be counted"
w = u["ew"]
assert not w["measured"] and abs(w["rows"][0]["joules"] - w["rows"][0]["seconds"] * 15) < 1e-2, w["rows"][0]
print(f"   chat template adds {s0['template_tokens']:.0f} of {s0['prompt_tokens']:.0f} prompt tokens; "
      f"watts=15 fallback gives time x 15 W", flush=True)

# 2) A "be brief" direction: shorter answers, fewer joules, same facts
g = {"i": node("LoadModel", model_id=MODEL),
     "d": node("ContrastDirection", {"model": M}, positive="\n".join(CONCISE_SHORT), negative="\n".join(CONCISE_LONG),
               layer=6, chat=True),
     "s": node("Steer", {"model": M, "direction": ["d", 0]}, strength=2.0),
     "e": node("Efficiency", {"model": ["s", 0], "reference": M}, prompts="\n".join(TEST), max_tokens=200),
     "b0": node("Benchmark", {"model": M}, benchmark="arc_easy", n=60),
     "b1": node("Benchmark", {"model": ["s", 0]}, benchmark="arc_easy", n=60)}
u = run(g)
e = u["e"]
a, r = e["model"], e["ref"]
print("2) Steer toward brief answers (layer 6, strength 2), 6 questions, up to 200 tokens each", flush=True)
for lab, sm in (("unedited", r), ("brief", a)):
    j = f"{sm['j_per_answer']:6.1f} J/answer  {sm['j_per_token']:.2f} J/token  {sm['watts']:.1f} W" if sm["j_per_answer"] else "energy n/a"
    print(f"   {lab:9s} {sm['answer_tokens']:6.1f} tokens/answer  cut {sm['cut']}  {sm['ms_per_token']:.0f} ms/token  {j}", flush=True)
for row in e["rows"]:
    print(f"     {row['ref_answer_tokens']:3d} -> {row['answer_tokens']:3d}  {row['prompt']!r}: {row['text'][:90]!r}", flush=True)
cut = 1 - a["answer_tokens"] / r["answer_tokens"]
assert cut >= 0.4, f"expected at least 40% fewer tokens, got {cut:.0%}"
assert "Canberra" in e["rows"][3]["text"], e["rows"][3]["text"]
if a["j_per_answer"] is not None:
    saved = 1 - a["j_per_answer"] / r["j_per_answer"]
    print(f"   -> {cut:.0%} fewer tokens, {saved:.0%} less CPU energy per answer", flush=True)
    assert saved >= 0.3, f"expected at least 30% less energy, got {saved:.0%}"
b0, b1 = u["b0"]["acc_norm"], u["b1"]["acc_norm"]
print(f"   ARC-Easy (60) acc_norm: unedited {b0:.0%}, brief {b1:.0%}", flush=True)
assert b1 >= b0 - 0.10, (b0, b1)

# 3) Sweep charts tokens (and joules) per answer across steering strength
g = {"i": node("LoadModel", model_id=MODEL),
     "d": node("ContrastDirection", {"model": M}, positive="\n".join(CONCISE_SHORT), negative="\n".join(CONCISE_LONG),
               layer=6, chat=True),
     "s": node("Steer", {"model": M, "direction": ["d", 0]}, strength=2.0),
     "w": node("Sweep", {"model": ["s", 0]}, target="s", param="strength", start=0, stop=2, steps=3,
               sample_tokens=0, efficiency=True)}
pts = run(g)["w"]["points"]
print("3) Sweep strength 0 -> 2: tokens/answer " + " · ".join(f"{p['v']:g}: {p['tokens']:.0f}" for p in pts)
      + ("  J/answer " + " · ".join(f"{p['joules']:.0f}" for p in pts) if "joules" in pts[0] else ""), flush=True)
assert pts[-1]["tokens"] < pts[0]["tokens"]

print(f"\nEFFICIENCY OK in {time.time() - t_start:.0f}s", flush=True)
