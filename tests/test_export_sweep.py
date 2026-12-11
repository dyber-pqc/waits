"""Export round-trip (incl. baked steering + removed layers) and Sweep.

    .venv/Scripts/python tests/test_export_sweep.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waits.engine import run_graph  # noqa: E402
from waits.models import DEFAULT_MODEL  # noqa: E402


def L(src, slot=0):
    return [src, slot]


g = {"nodes": {
    "m": {"type": "LoadModel", "widgets": {"model_id": DEFAULT_MODEL}},
    "d": {"type": "ContrastDirection", "widgets": {"layer": 10}, "inputs": {"model": L("m")}},
    "s": {"type": "Steer", "widgets": {"strength": 2}, "inputs": {"model": L("m"), "direction": L("d")}},
    "sk": {"type": "SkipLayers", "widgets": {"layers": "20"}, "inputs": {"model": L("s")}},
    "q": {"type": "Quantize", "widgets": {"bits": 6}, "inputs": {"model": L("sk")}},
    "x": {"type": "Export", "widgets": {"name": "test-export", "dtype": "float32"}, "inputs": {"model": L("q")}},
    "sc": {"type": "ScaleWeights", "widgets": {"pattern": "mlp", "layers": "0-5", "factor": 1.0}, "inputs": {"model": L("m")}},
    "sw": {"type": "Sweep", "widgets": {"target": "sc", "param": "factor", "start": 0, "stop": 1.5, "steps": 4,
                                         "sample_tokens": 8},
           "inputs": {"model": L("sc"), "reference": L("m")}},
}}

ev = []
run_graph(g, ev.append, only=["x", "sw"])
errs = [e for e in ev if e["event"] == "error"]
res = {e["node"]: e["ui"] for e in ev if e["event"] == "result"}
assert not errs, errs
x = res["x"]
print("export:", x["path"], x["size_mb"], "MB", x["files"])
print("baked:", x["baked"], "warnings:", x["warnings"])
print("check:", x["check"])
cfg = json.loads((Path(x["path"]) / "config.json").read_text())
print("layers in exported config:", cfg["num_hidden_layers"], "mlp_bias:", cfg.get("mlp_bias"))
assert x["check"]["ok"] and x["check"]["top1_agree"] == 1.0, x["check"]
assert cfg["num_hidden_layers"] == 29 and cfg["mlp_bias"] is True

sw = res["sw"]
for p in sw["points"]:
    print(f"factor={p['v']:<5} ppl={p['ppl']:<9} kl={p['kl']:<8} agree={p['agree']:<6} {p['sample']!r}")
one = next(p for p in sw["points"] if p["v"] == 1.0)
assert one["kl"] < 1e-4, "factor 1.0 should equal the reference"
print("progress events:", sum(e["event"] == "progress" for e in ev))

# manual nodes must not run in a normal (untargeted) run
ev2 = []
run_graph(g, ev2.append)
assert not any(e.get("node") == "x" for e in ev2), "Export ran without being asked"
shutil.rmtree(x["path"])  # 500 MB; don't leave it behind
print("EXPORT+SWEEP OK")
