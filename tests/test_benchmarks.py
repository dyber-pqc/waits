"""MMLU / HellaSwag / ARC loaders and the Benchmark node.

    .venv/Scripts/python tests/test_benchmarks.py
The first run downloads question pages from the Hugging Face dataset API; later runs use the cache.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waits.benchmarks import BENCHMARKS, MMLU_SUBJECTS, load_benchmark  # noqa: E402
from waits.engine import run_graph  # noqa: E402

t0 = time.time()

# 1) every loader returns well-formed items, correct answer first, deterministic for a seed
for name, b in BENCHMARKS.items():
    items, metas = load_benchmark(name, 12, seed=1)
    again, _ = load_benchmark(name, 12, seed=1)
    assert len(items) == 12 and len(metas) == 12, name
    assert items == again, f"{name}: same seed should give the same sample"
    for (prompt, choices), meta in zip(items, metas):
        assert prompt.strip() and len(choices) >= 2, (name, prompt)
        assert all(isinstance(c, str) and c.strip() for c in choices), (name, choices)
        assert meta["q"] and len(meta["show"]) == len(choices), (name, meta)
    nchoices = {len(c) for _, c in items}
    print(f"{name:14s} ok  choices={sorted(nchoices)}  e.g. {items[0][0][-60:]!r} -> {items[0][1][0]!r}")
geo, _ = load_benchmark("mmlu", 5, subject="high_school_geography")
assert len(geo) == 5 and len(MMLU_SUBJECTS) == 57

# 2) the Benchmark node: an unedited model vs itself breaks and fixes nothing
graph = {
    "m": {"type": "LoadModel", "widgets": {}, "inputs": {}},
    "q": {"type": "Quantize", "widgets": {"bits": 4}, "inputs": {"model": ["m", 0]}},
    "b_same": {"type": "Benchmark", "widgets": {"benchmark": "arc_easy", "n": 20}, "inputs": {"model": ["m", 0], "reference": ["m", 0]}},
    "b_q": {"type": "Benchmark", "widgets": {"benchmark": "hellaswag", "n": 20}, "inputs": {"model": ["q", 0], "reference": ["m", 0]}},
}
ui = {}
run_graph({"nodes": graph}, lambda e: ui.__setitem__(e["node"], e["ui"]) if e.get("event") == "result" and e.get("ui") else None)
s, q = ui["b_same"], ui["b_q"]
assert s["broke"] == 0 and s["fixed"] == 0 and s["acc"] == s["ref_acc"], s
assert s["chance"] == 0.25 and s["acc_norm"] is not None
assert 0 <= q["acc"] <= 1 and q["ref_acc"] is not None and q["acc_norm"] is not None
print(f"arc_easy self-compare acc={s['acc']:.2f} norm={s['acc_norm']:.2f}; hellaswag 4-bit acc={q['acc']:.2f} vs ref {q['ref_acc']:.2f}")
print(f"BENCHMARKS OK in {time.time() - t0:.0f}s")
