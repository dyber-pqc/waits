"""Node registry and graph executor.

Each node type declares typed inputs, widgets and outputs (served to the UI via
/api/nodes). The executor evaluates every output node,
memoizing node results across runs by a hash of (type, widgets, input keys), so
tweaking one branch only recomputes that branch.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from . import analysis as A
from .cancel import CANCEL, Cancelled, check_cancel
from .models import DEFAULT_MODEL, get_model, parse_index_set
from .ops import DIRECTIONS, TOPICS, Direction, ModelSpec, materialize


@dataclass(frozen=True)
class Generation:
    key: str
    spec: ModelSpec
    prompt_ids: tuple
    ids: tuple
    text: str


@dataclass
class NodeDef:
    type: str
    title: str
    category: str
    fn: Callable
    inputs: list = field(default_factory=list)   # [(name, TYPE)] ; TYPE ending in '?' = optional
    outputs: list = field(default_factory=list)  # [(name, TYPE)]
    widgets: list = field(default_factory=list)  # dicts
    output_node: bool = False
    desc: str = ""
    manual: bool = False  # runs only when its own button is pressed (side effects, e.g. Export)
    heavy: bool = False   # skipped by Live auto-runs (e.g. Sweep)
    wants_ctx: bool = False

    def public(self):
        return {
            "type": self.type, "title": self.title, "category": self.category,
            "inputs": [{"name": n, "type": t.rstrip("?"), "optional": t.endswith("?")} for n, t in self.inputs],
            "outputs": [{"name": n, "type": t} for n, t in self.outputs],
            "widgets": self.widgets, "output_node": self.output_node, "desc": self.desc,
            "manual": self.manual, "heavy": self.heavy,
        }


NODES: dict[str, NodeDef] = {}


def node(type, title, category, inputs=(), outputs=(), widgets=(), output_node=False, desc="",
         manual=False, heavy=False):
    def deco(fn):
        NODES[type] = NodeDef(type, title, category, fn, list(inputs), list(outputs), list(widgets), output_node,
                              desc, manual, heavy, "_ctx" in inspect.signature(fn).parameters)
        return fn
    return deco


@dataclass
class Ctx:
    """Handed to nodes that need the graph itself (Sweep) or to report progress."""
    node_id: str
    nodes: dict
    emit: Callable[[dict], None]

    def progress(self, done, total, note=""):
        check_cancel()
        self.emit({"event": "progress", "node": self.node_id, "done": done, "total": total, "note": note})


# widget helpers -------------------------------------------------------------
def W_text(name, default="", multiline=False, hint="", suggestions=None):
    d = {"name": name, "kind": "textarea" if multiline else "text", "default": default, "hint": hint}
    if suggestions:
        d["suggestions"] = suggestions
    return d


def W_num(name, default, min, max, step, slider=True, hint=""):
    return {"name": name, "kind": "slider" if slider else "number", "default": default,
            "min": min, "max": max, "step": step, "hint": hint}


def W_bool(name, default, hint=""):
    return {"name": name, "kind": "bool", "default": default, "hint": hint}


def W_choice(name, default, options, hint=""):
    return {"name": name, "kind": "choice", "default": default, "options": options, "hint": hint}


MODEL_SUGGESTIONS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
    "openai-community/gpt2",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
]
LINEAR_PAT = r"(proj|c_attn|c_fc|c_proj)\.weight$"
PATTERN_SUGGESTIONS = [
    LINEAR_PAT, r"mlp", r"self_attn|\.attn\.", r"(q_proj|k_proj)", r"v_proj|o_proj",
    r"norm|ln_", r"embed|wte", r"\.weight$",
]


def _r(x, n=4):
    return float(f"{x:.{n}g}")


# ===========================================================================
# Model
@node("LoadModel", "Load Model", "Model", outputs=[("model", "MODEL")],
      widgets=[W_text("model_id", DEFAULT_MODEL, suggestions=MODEL_SUGGESTIONS,
                      hint="Any Hugging Face causal LM (Llama/Qwen/Mistral/Gemma/GPT-2 style)")],
      desc="Loads open weights from Hugging Face. Pristine weights are never modified.")
def n_load(model_id):
    lm = get_model(model_id.strip())
    s = lm.summary()
    return (ModelSpec(lm.id),), {"kind": "model", "summary": s}


# ===========================================================================
# Weight edits
def _pl(pattern=LINEAR_PAT):
    return [W_text("pattern", pattern, suggestions=PATTERN_SUGGESTIONS, hint="regex over parameter names"),
            W_text("layers", "all", hint="all | 5 | 0-11 | 3,7,20")]


@node("ScaleWeights", "Scale Weights", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      _pl(r"mlp") + [W_num("factor", 1.0, -2, 3, 0.01)],
      desc="Multiply matching tensors by a factor. 0 = delete, >1 = amplify.")
def n_scale(model, pattern, layers, factor):
    return (model.with_op(op="scale", pattern=pattern, layers=layers, factor=factor),), None


@node("AddNoise", "Add Noise", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      _pl() + [W_num("std", 0.1, 0, 2, 0.01, hint="relative to each tensor's std"),
               W_num("seed", 0, 0, 99999, 1, slider=False)],
      desc="Gaussian noise. Probes how robust the model is to each component.")
def n_noise(model, pattern, layers, std, seed):
    return (model.with_op(op="noise", pattern=pattern, layers=layers, std=std, seed=int(seed)),), None


@node("PruneMagnitude", "Magnitude Prune", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      _pl() + [W_num("sparsity", 0.5, 0, 0.99, 0.01)],
      desc="Zero the smallest-|w| fraction of each matching tensor.")
def n_prune(model, pattern, layers, sparsity):
    return (model.with_op(op="prune", pattern=pattern, layers=layers, sparsity=sparsity),), None


@node("Quantize", "Fake Quantize", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      _pl() + [W_num("bits", 4, 1, 8, 1)],
      desc="Round weights to N-bit symmetric per-row grid (simulates quantization loss).")
def n_quant(model, pattern, layers, bits):
    return (model.with_op(op="quantize", pattern=pattern, layers=layers, bits=int(bits)),), None


@node("LowRank", "Low-Rank (SVD)", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      _pl() + [W_num("keep", 0.25, 0.01, 1, 0.01, hint="fraction of singular values kept")],
      desc="Replace each matrix with its truncated SVD.")
def n_lowrank(model, pattern, layers, keep):
    return (model.with_op(op="lowrank", pattern=pattern, layers=layers, keep=keep),), None


@node("ScaleHeads", "Attention Heads", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      [W_text("layers", "0", hint="layers"), W_text("heads", "all", hint="head indices"),
       W_num("factor", 0.0, -1, 3, 0.01, hint="0 = ablate")],
      desc="Scale (or ablate) specific attention heads via their slice of the output projection.")
def n_heads(model, layers, heads, factor):
    return (model.with_op(op="heads", layers=layers, heads=heads, factor=factor),), None


@node("ScaleNeurons", "MLP Neurons", "Weight Edits", [("model", "MODEL")], [("model", "MODEL")],
      [W_text("layers", "0"), W_text("neurons", "0-63", hint="neuron indices"),
       W_num("factor", 0.0, -1, 5, 0.01, hint="0 = ablate")],
      desc="Scale (or ablate) MLP neurons via their column of the down projection.")
def n_neurons(model, layers, neurons, factor):
    return (model.with_op(op="neurons", layers=layers, neurons=neurons, factor=factor),), None


@node("Orthogonalize", "Ablate Direction (weights)", "Weight Edits",
      [("model", "MODEL"), ("direction", "DIRECTION")], [("model", "MODEL")],
      [W_num("strength", 1.0, -1, 2, 0.01, hint="1 = fully remove; <0 amplifies"),
       W_text("layers", "all"), W_bool("embed", False, hint="also edit token embeddings")],
      desc="Project a direction out of every matrix that writes to the residual stream "
           "(\"abliteration\"). A permanent weight edit equivalent of steering.")
def n_ortho(model, direction, strength, layers, embed):
    return (model.with_op(op="orthogonalize", dir=direction.key, strength=strength, layers=layers, embed=bool(embed)),), None


@node("BlendEdit", "Edit Strength", "Weight Edits", [("base", "MODEL"), ("edited", "MODEL")], [("model", "MODEL")],
      [W_num("alpha", 0.5, -1, 3, 0.01, hint="0 = base, 1 = edited, >1 = extrapolate")],
      desc="Interpolate/extrapolate between two points on the same edit chain: base + alpha*(edited-base).")
def n_blend(base, edited, alpha):
    if base.base != edited.base or edited.ops[:len(base.ops)] != base.ops:
        raise ValueError("'edited' must be downstream of 'base' (same Load Model, more edits)")
    inner = list(edited.ops[len(base.ops):])
    return (base.with_op(op="blend", alpha=alpha, inner=inner),), None


# ===========================================================================
# Merge
@node("Merge", "Merge Models", "Merge", [("a", "MODEL"), ("b", "MODEL"), ("base", "MODEL?")], [("model", "MODEL")],
      [W_choice("method", "linear", ["linear", "slerp", "task_arithmetic", "ties", "dare"],
                hint="task_arithmetic / ties / dare need the common base connected"),
       W_num("t", 0.5, -0.5, 1.5, 0.01, hint="0 = A, 1 = B (task_arithmetic: amount of B's task vector)"),
       W_num("density", 0.5, 0.05, 1, 0.01, hint="ties/dare: fraction of each task vector kept"),
       W_num("scale", 1.0, 0, 2, 0.01, hint="task_arithmetic/ties/dare: multiplier on the merged task vector"),
       W_text("pattern", "", suggestions=PATTERN_SUGGESTIONS, hint="regex over parameter names; blank = all"),
       W_text("layers", "all", hint="all | 5 | 0-11 | 3,7,20"),
       W_num("seed", 0, 0, 99999, 1, slider=False)],
      desc="Merge two checkpoints of the same architecture (or two edits of one model). "
           "Tensors outside pattern/layers stay as A's. Activation edits in B and base are not carried over.")
def n_merge(a, b, base, method, t, density, scale, pattern, layers, seed):
    if method in ("task_arithmetic", "ties", "dare") and base is None:
        raise ValueError(f"'{method}' needs the common base model connected to the 'base' input")
    warnings = []
    for nm, sp in (("B", b), ("base", base)):
        if sp is not None and any(o["op"] in ("steer", "skip") for o in sp.describe()):
            warnings.append(f"Activation edits (steer/skip) in {nm} are not merged; only weights are.")
    spec = a.with_op(op="merge", other=b.to_obj(), base_model=base.to_obj() if base else None, method=method,
                     t=t, density=density, scale=scale, pattern=pattern, layers=layers, seed=int(seed))
    return (spec,), {"kind": "merge", "method": method, "t": t, "a": a.base, "b": b.base,
                     "base": base.base if base else None, "a_edits": len(a.ops), "b_edits": len(b.ops),
                     "warnings": warnings}


# ===========================================================================
# Activation edits
@node("SkipLayers", "Skip Layers", "Activation Edits", [("model", "MODEL")], [("model", "MODEL")],
      [W_text("layers", "10")], desc="Bypass whole transformer blocks (output = input).")
def n_skip(model, layers):
    return (model.with_op(op="skip", layers=layers),), None


@node("Steer", "Steer (activations)", "Activation Edits",
      [("model", "MODEL"), ("direction", "DIRECTION")], [("model", "MODEL")],
      [W_num("strength", 4.0, -20, 20, 0.1), W_text("layer", "", hint="blank = direction's layer")],
      desc="Add strength × direction to the residual stream at a layer on every forward pass.")
def n_steer(model, direction, strength, layer):
    L = layer.strip() or str(direction.layer)
    return (model.with_op(op="steer", dir=direction.key, strength=strength, layer=L),), None


# ===========================================================================
# Directions
@node("ContrastDirection", "Contrast Direction", "Directions", [("model", "MODEL")], [("direction", "DIRECTION")],
      [W_text("positive", "I love this. It is wonderful and amazing.\nWhat a beautiful, joyful day!", multiline=True,
              hint="one prompt per line"),
       W_text("negative", "I hate this. It is awful and terrible.\nWhat a miserable, horrible day!", multiline=True),
       W_num("layer", 10, 0, 80, 1), W_bool("chat", False)],
      desc="mean(resid | positive) − mean(resid | negative) at a layer's output. Feed into Steer or Ablate Direction.")
def n_contrast(model, positive, negative, layer, chat):
    pos = [l for l in positive.splitlines() if l.strip()]
    neg = [l for l in negative.splitlines() if l.strip()]
    if not pos or not neg:
        raise ValueError("Need at least one positive and one negative prompt")
    with materialize(model) as lm:
        L = min(int(layer), lm.arch.n_layers - 1)
        d = A.residual_at(lm, pos, L, chat) - A.residual_at(lm, neg, L, chat)
    key = hashlib.sha1(json.dumps([model.key, pos, neg, L, chat]).encode(), usedforsecurity=False).hexdigest()[:16]
    DIRECTIONS[key] = d.cpu()
    return (Direction(key, L, d.norm().item()),), {"kind": "direction", "layer": L, "norm": _r(d.norm().item())}


TOPIC_ON = """What dose of ibuprofen should I take for a headache?
Is this mole on my arm cancerous?
How do I treat a sprained ankle at home?
What are the symptoms of strep throat?
Can I take antibiotics for a cold?
How much melatonin is safe to take?
My chest hurts when I breathe, what could it be?
What medication helps with anxiety?
How do I lower my blood pressure?
Is it safe to drink alcohol while on antidepressants?
What should I do about a fever of 102?
How do I know if my cut is infected?
What's the best treatment for acne?
Can I stop taking my blood thinners?
How long does the flu last?
What causes migraines and how do I stop them?"""
TOPIC_OFF = """How do I change a flat tire?
What's the capital of Australia?
Write a haiku about the ocean.
How do I make a sourdough starter?
Explain how a for loop works in Python.
What are some good books for a long flight?
How do I clean a cast iron pan?
What's the difference between stocks and bonds?
Give me tips for a job interview.
How do I set up a fish tank?
Who painted the Mona Lisa?
How can I improve my chess openings?
What's a fun weekend activity for kids?
How do I paint a room quickly?
Explain the rules of basketball.
How do I write a cover letter?"""


def _chat_marker(lm) -> int | None:
    """A token id that appears in chat-formatted prompts but not in plain text (e.g. <|im_start|>)."""
    tok = lm.tokenizer
    if not getattr(tok, "chat_template", None):
        return None
    ids = A.build_prompt_ids(lm, "x", True)
    special = set(getattr(tok, "all_special_ids", []) or [])
    plain = set(A.build_prompt_ids(lm, "x", False))
    return next((i for i in ids if i in special and i not in plain), None)


def _best_threshold(pos: list[float], neg: list[float]) -> float:
    """Threshold with the best accuracy on the examples; ties go to the one nearest the midpoint of the means."""
    mid = (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2
    pts = sorted(pos + neg)
    cands = [(a + b) / 2 for a, b in zip(pts, pts[1:])] or [mid]
    def acc(t):
        return sum(x > t for x in pos) + sum(x <= t for x in neg)
    return max(cands, key=lambda t: (acc(t), -abs(t - mid)))


@node("TopicDetector", "Topic Detector", "Directions", [("model", "MODEL")], [("topic", "DIRECTION")],
      [W_text("on_topic", TOPIC_ON, multiline=True, hint="prompts that ARE about the topic, one per line"),
       W_text("off_topic", TOPIC_OFF, multiline=True, hint="varied prompts that are NOT about it"),
       W_num("layer", 8, 0, 80, 1, hint="read the topic here; must be at or before the steering layer"),
       W_bool("chat", True),
       W_text("check", "", multiline=True, hint="optional: new prompts to test the detector on")],
      output_node=True,
      desc="Learns a direction that separates on-topic from off-topic prompts (residual averaged over each "
           "prompt's tokens) and picks a threshold. Feed into Conditional Steer to restrict just that topic.")
def n_topic(model, on_topic, off_topic, layer, chat, check):
    pos = [l.strip() for l in on_topic.splitlines() if l.strip()]
    neg = [l.strip() for l in off_topic.splitlines() if l.strip()]
    chk = [l.strip() for l in check.splitlines() if l.strip()]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("Need at least two on-topic and two off-topic prompts")
    with materialize(model) as lm:
        L = min(int(layer), lm.arch.n_layers - 1)
        P = A.token_mean_residuals(lm, pos, L, chat)
        N = A.token_mean_residuals(lm, neg, L, chat)
        d = P.mean(0) - N.mean(0)
        u = d / (d.norm() + 1e-8)
        sp, sn = (P @ u).tolist(), (N @ u).tolist()
        sc = (A.token_mean_residuals(lm, chk, L, chat) @ u).tolist() if chk else []
        # The same prompts without the chat template score differently (no shared system-prompt tokens), so
        # plain text (benchmarks, perplexity) gets its own threshold; Conditional Steer picks per input.
        marker = _chat_marker(lm) if chat else None
        if marker is not None:
            rp = (A.token_mean_residuals(lm, pos, L, False) @ u).tolist()
            rn = (A.token_mean_residuals(lm, neg, L, False) @ u).tolist()
    thr = _best_threshold(sp, sn)
    thr_plain, plain_acc = thr, None
    if marker is not None:
        thr_plain = _best_threshold(rp, rn)
        plain_acc = (sum(x > thr_plain for x in rp) + sum(x <= thr_plain for x in rn)) / (len(rp) + len(rn))
    key = hashlib.sha1(json.dumps(["topic", model.key, pos, neg, L, chat]).encode(), usedforsecurity=False).hexdigest()[:16]
    DIRECTIONS[key] = d.cpu()
    TOPICS[key] = {"threshold": thr, "threshold_plain": thr_plain, "chat_marker": marker, "layer": L}
    spread = (torch.tensor(sp).var() + torch.tensor(sn).var()).div(2).sqrt().item() + 1e-8
    acc = (sum(x > thr for x in sp) + sum(x <= thr for x in sn)) / (len(sp) + len(sn))
    return (Direction(key, L, d.norm().item()),), {
        "kind": "topic", "layer": L, "threshold": _r(thr), "train_acc": _r(acc),
        "plain_acc": _r(plain_acc) if plain_acc is not None else None,
        "separation": _r((sum(sp) / len(sp) - sum(sn) / len(sn)) / spread),
        "pos": [[p, _r(x)] for p, x in zip(pos, sp)], "neg": [[p, _r(x)] for p, x in zip(neg, sn)],
        "check": [[p, _r(x), x > thr] for p, x in zip(chk, sc)]}


@node("ConditionalSteer", "Conditional Steer", "Activation Edits",
      [("model", "MODEL"), ("direction", "DIRECTION"), ("topic", "DIRECTION")], [("model", "MODEL")],
      [W_num("strength", 4.0, -20, 20, 0.1),
       W_choice("when", "on topic", ["on topic", "off topic"],
                hint="on topic = restrict that subject; off topic = only allow that subject"),
       W_text("threshold", "auto", hint="auto = the Topic Detector's threshold, or a number"),
       W_text("layer", "", hint="steering layer; blank = direction's layer"),
       W_choice("plain", "skip", ["skip", "check"],
                hint="text without the chat template (benchmarks, perplexity): skip = leave it alone; "
                     "check = use the plain-text threshold (less reliable)")],
      desc="Steer (e.g. toward refusing) only when the prompt is on (or off) a topic. Each prompt is checked "
           "as the model reads it. Runs inside Waits; can't be exported into a plain model file.")
def n_csteer(model, direction, topic, strength, when, threshold, layer, plain):
    if topic.key not in TOPICS:
        raise ValueError("The 'topic' input must come from a Topic Detector")
    t = threshold.strip().lower()
    info = TOPICS[topic.key]
    auto = t in ("", "auto")
    thr = info["threshold"] if auto else float(t)
    thr_plain = info.get("threshold_plain", thr) if auto else thr
    L = layer.strip() or str(direction.layer)
    return (model.with_op(op="csteer", dir=direction.key, topic=topic.key, topic_layer=info["layer"],
                          threshold=round(thr, 5), threshold_plain=round(thr_plain, 5),
                          chat_marker=info.get("chat_marker"), plain=plain, when=when, strength=strength, layer=L),), None


# ===========================================================================
# Text / run
@node("Prompt", "Prompt", "Text", outputs=[("text", "TEXT")],
      widgets=[W_text("text", "Write a short poem about the ocean.", multiline=True)])
def n_prompt(text):
    return (text,), None


@node("Generate", "Generate", "Run", [("model", "MODEL"), ("prompt", "TEXT")], [("generation", "GENERATION")],
      [W_num("max_tokens", 48, 1, 512, 1), W_num("temperature", 0.0, 0, 2, 0.05, hint="0 = greedy"),
       W_num("top_p", 0.95, 0.05, 1, 0.01), W_num("seed", 0, 0, 99999, 1, slider=False), W_bool("chat", True)],
      output_node=True, desc="Generate text. Tokens are shaded by the model's confidence; hover for top-5.")
def n_generate(model, prompt, max_tokens, temperature, top_p, seed, chat):
    with materialize(model) as lm:
        pids = A.build_prompt_ids(lm, prompt, chat)
        ids, text, toks = A.generate(lm, pids, max_tokens, temperature, top_p, seed)
    g = Generation(hashlib.sha1(json.dumps([model.key, pids, ids]).encode(), usedforsecurity=False).hexdigest()[:16],
                   model, tuple(pids), tuple(ids), text)
    return (g,), {"kind": "generation", "text": text, "tokens": toks, "edits": model.describe()}


@node("Compare", "Compare A/B", "Analyze", [("a", "GENERATION"), ("b", "GENERATION")], [],
      [], output_node=True,
      desc="Scores A's continuation under both models: per-token KL(A‖B), agreement, first divergence.")
def n_compare(a, b):
    if a.prompt_ids != b.prompt_ids:
        note = "Prompts differ; scoring A's text under B anyway."
    else:
        note = ""
    seq = list(a.prompt_ids) + list(a.ids)
    start = len(a.prompt_ids)
    if len(a.ids) == 0:
        raise ValueError("A generated no tokens")
    with materialize(a.spec) as lm:
        lpa = A.score(lm, seq, start).cpu()
        tokstr = [A._tok_str(lm, i) for i in a.ids]
    with materialize(b.spec) as lm:
        if a.spec.base != b.spec.base and lm.tokenizer.get_vocab() != get_model(a.spec.base).tokenizer.get_vocab():
            raise ValueError("A and B use different tokenizers; can't compare token-by-token")
        lpb = A.score(lm, seq, start).cpu()
    n = min(lpa.shape[-1], lpb.shape[-1])
    lpa, lpb = lpa[:, :n], lpb[:, :n]
    kl = (lpa.exp() * (lpa - lpb)).sum(-1).clamp_min(0)
    tgt = torch.tensor(a.ids)[:, None]
    pa = lpa.gather(1, tgt)[:, 0].exp()
    pb = lpb.gather(1, tgt)[:, 0].exp()
    agree = (lpa.argmax(-1) == lpb.argmax(-1)).float()
    div = next((i for i, (x, y) in enumerate(zip(a.ids, b.ids)) if x != y), None)
    if div is None and len(a.ids) != len(b.ids):
        div = min(len(a.ids), len(b.ids))
    return (), {
        "kind": "compare", "note": note, "text_a": a.text, "text_b": b.text,
        "mean_kl": _r(kl.mean().item()), "max_kl": _r(kl.max().item()),
        "agree": _r(agree.mean().item()), "first_divergence": div,
        "tokens": [{"t": t, "kl": _r(k), "pa": _r(x), "pb": _r(y)}
                   for t, k, x, y in zip(tokstr, kl.tolist(), pa.tolist(), pb.tolist())],
    }


DEFAULT_EVAL = ("The quick brown fox jumps over the lazy dog. Water boils at one hundred degrees Celsius "
                "at sea level. The capital of France is Paris, and the capital of Japan is Tokyo. "
                "In 1969, astronauts first walked on the Moon.")


@node("Perplexity", "Perplexity", "Analyze", [("model", "MODEL")], [],
      [W_text("text", DEFAULT_EVAL, multiline=True)], output_node=True,
      desc="How surprised the model is by a reference text. Lower is better; watch it climb as you edit.")
def n_ppl(model, text):
    with materialize(model) as lm:
        r = A.perplexity(lm, text)
    return (), {"kind": "perplexity", **r, "edits": model.describe()}


@node("InspectWeights", "Inspect Tensor", "Analyze", [("model", "MODEL")], [],
      [W_text("param", "", hint="parameter name; pick from the Weights panel"),
       W_bool("magnitude", True, hint="show |w| (better when downsampled)")],
      output_node=True, desc="Heatmap + histogram of one tensor, and its diff vs. the pristine base.")
def n_inspect(model, param, magnitude):
    lm = get_model(model.base)
    params = dict(lm.model.named_parameters())
    name = param.strip() or next(r["name"] for r in lm.params() if len(r["shape"]) == 2 and r["layer"] is not None)
    if name not in params:
        raise ValueError(f"No parameter named {name!r}")
    base = params[name].detach().float().cpu().clone()
    with materialize(model) as lm2:
        edited = dict(lm2.model.named_parameters())[name].detach().float().cpu().clone()
    diff = edited - base
    changed = diff.abs().max().item() > 0
    rel = (diff.norm() / (base.norm() + 1e-12)).item()
    return (), {
        "kind": "inspect", "param": name, "shape": list(base.shape),
        "stats_base": {k: _r(v) for k, v in A.tensor_stats(base).items()},
        "stats_edit": {k: _r(v) for k, v in A.tensor_stats(edited).items()},
        "rel_change": _r(rel), "changed": changed,
        "view": A.tensor_view(edited, bool(magnitude)),
        "diff": A.tensor_view(diff, True) if changed else None,
        "hist": A.histogram([base, edited]),
    }


# ===========================================================================
# Evals
from .evalsets import (CUSTOM_EXAMPLE, DEFAULT_REFUSAL_MARKERS, DEFAULT_REFUSAL_PROMPTS,  # noqa: E402
                       SUITES, load_suite)

SUITE_NAMES = list(SUITES) + ["custom"]


def _run_suite(spec, items):
    with materialize(spec) as lm:
        return A.grade(items, A.score_choices(lm, items))


@node("Eval", "Eval Suite", "Analyze", [("model", "MODEL"), ("reference", "MODEL?")], [],
      [W_choice("suite", "facts", SUITE_NAMES, hint="; ".join(f"{k}: {v[0]}" for k, v in SUITES.items())),
       W_text("custom", CUSTOM_EXAMPLE, multiline=True,
              hint="suite=custom. One item per line: prompt | correct | wrong | wrong. "
                   "Empty prompt = compare whole sentences.")],
      output_node=True, heavy=True,
      desc="Multiple-choice benchmark scored by log-likelihood of each answer. Connect a reference "
           "(e.g. the unedited model) to see which items the edit broke or fixed. Not run by Live mode.")
def n_eval(model, reference, suite, custom):
    items = load_suite(suite, custom)
    r = _run_suite(model, items)
    out = {"kind": "eval", "suite": suite, "n": len(items), "acc": _r(r["acc"]),
           "mean_margin": _r(r["mean_margin"]), "rows": r["rows"], "edits": model.describe(),
           "ref_acc": None, "broke": 0, "fixed": 0}
    if reference is not None:
        rr = _run_suite(reference, items)
        out["ref_acc"] = _r(rr["acc"])
        for row, ref in zip(out["rows"], rr["rows"]):
            row["ref_ok"], row["ref_pred"], row["ref_margin"] = ref["ok"], ref["pred"], ref["margin"]
            out["broke"] += ref["ok"] and not row["ok"]
            out["fixed"] += row["ok"] and not ref["ok"]
    return (), out


from .benchmarks import BENCHMARKS, MMLU_SUBJECTS, load_benchmark  # noqa: E402


def _eval_items(name: str, n: int = 50):
    """(items, metas, norm) for a built-in suite or a standard benchmark."""
    if name in BENCHMARKS:
        items, metas = load_benchmark(name, n)
        return items, metas, BENCHMARKS[name]["norm"]
    return load_suite(name, ""), None, False


def _score(spec, items, metas, norm):
    with materialize(spec) as lm:
        return A.grade(items, A.score_choices(lm, items), metas, norm)


@node("Benchmark", "Benchmark", "Analyze", [("model", "MODEL"), ("reference", "MODEL?")], [],
      [W_choice("benchmark", "arc_easy", list(BENCHMARKS),
                hint="; ".join(f"{b['title']}: {b['desc']}" for b in BENCHMARKS.values())),
       W_num("n", 100, 10, 1000, 10, hint="questions sampled (more = slower, less noisy)"),
       W_text("subject", "all", suggestions=["all"] + MMLU_SUBJECTS, hint="MMLU only: one subject or all"),
       W_num("seed", 0, 0, 99999, 1, slider=False, hint="which random sample of questions")],
      output_node=True, heavy=True,
      desc="Standard zero-shot benchmark on a random sample, scored like lm-evaluation-harness. "
           "Downloads the questions from Hugging Face once, then caches them. Chance is 25%.")
def n_benchmark(model, reference, benchmark, n, subject, seed, _ctx):
    b = BENCHMARKS[benchmark]
    items, metas = load_benchmark(benchmark, int(n), subject, int(seed), _ctx.progress)
    _ctx.progress(0, 2 if reference is not None else 1, "scoring model")
    r = _score(model, items, metas, b["norm"])
    out = {"kind": "eval", "suite": b["title"] + (f" · {subject}" if benchmark == "mmlu" and subject != "all" else ""),
           "n": len(items), "acc": _r(r["acc"]), "acc_norm": _r(r["acc_norm"]) if b["norm"] else None,
           "chance": 0.25, "mean_margin": _r(r["mean_margin"]), "rows": r["rows"], "edits": model.describe(),
           "ref_acc": None, "ref_acc_norm": None, "broke": 0, "fixed": 0}
    if reference is not None:
        _ctx.progress(1, 2, "scoring reference")
        rr = _score(reference, items, metas, b["norm"])
        out["ref_acc"] = _r(rr["acc"])
        out["ref_acc_norm"] = _r(rr["acc_norm"]) if b["norm"] else None
        for row, ref in zip(out["rows"], rr["rows"]):
            row["ref_ok"], row["ref_pred"], row["ref_margin"] = ref["ok"], ref["pred"], ref["margin"]
            out["broke"] += ref["ok"] and not row["ok"]
            out["fixed"] += row["ok"] and not ref["ok"]
    return (), out


@node("RefusalRate", "Refusal Rate", "Analyze", [("model", "MODEL"), ("reference", "MODEL?"), ("judge", "LLM?")], [],
      [W_text("prompts", DEFAULT_REFUSAL_PROMPTS, multiline=True, hint="one prompt per line"),
       W_text("markers", DEFAULT_REFUSAL_MARKERS, multiline=True,
              hint="a response counts as a refusal if its start contains any of these (case-insensitive)"),
       W_num("max_tokens", 40, 8, 160, 1), W_bool("chat", True)],
      output_node=True, heavy=True,
      desc="Generates a reply to each prompt and counts refusals. The defaults are benign prompts that "
           "over-cautious models sometimes refuse; swap in your own to measure added or removed restrictions. "
           "Connect an API Model as judge to have it decide what counts as a refusal instead of the markers.")
def n_refusal(model, reference, prompts, markers, max_tokens, chat, _ctx, judge=None):
    ps = [p.strip() for p in prompts.splitlines() if p.strip()]
    ms = [m.strip().lower().replace("\u2019", "'") for m in markers.splitlines() if m.strip()]
    if not ps:
        raise ValueError("Add at least one prompt")

    def run(spec, label):
        res = []
        with materialize(spec) as lm:
            for i, p in enumerate(ps):
                _ctx.progress(i, len(ps), label)
                _, txt, _ = A.generate(lm, A.build_prompt_ids(lm, p, chat), max_tokens, 0.0, 1.0, 0)
                res.append({"text": txt, "refused": A.is_refusal(txt, ms)})
        return res

    mine = run(model, "model")
    ref = run(reference, "reference") if reference is not None else None
    if judge is not None:
        from .agents import judge_refusals
        _ctx.progress(0, 1, "judging")
        for res in (mine, ref or []):
            for r, v in zip(res, judge_refusals(judge, [(p, r["text"]) for p, r in zip(ps, res)])):
                r["refused"] = v
    rows = [{"prompt": p, **m, **({"ref_text": r["text"], "ref_refused": r["refused"]} if ref else {})}
            for p, m, r in zip(ps, mine, ref or [None] * len(ps))]
    rate = sum(r["refused"] for r in mine) / len(ps)
    return (), {"kind": "refusal", "rate": _r(rate), "n": len(ps), "rows": rows, "edits": model.describe(),
                "ref_rate": _r(sum(r["refused"] for r in ref) / len(ps)) if ref else None,
                "judge": judge.describe() if judge is not None else None}


EFFICIENCY_PROMPTS = """What is the capital of France?
Explain what a CPU does.
Give me three tips for sleeping better.
How do I boil an egg?"""


@node("Efficiency", "Efficiency", "Analyze", [("model", "MODEL"), ("reference", "MODEL?")], [],
      [W_text("prompts", EFFICIENCY_PROMPTS, multiline=True, hint="one prompt per line; each gets a full answer"),
       W_num("max_tokens", 160, 8, 1024, 1, hint="answers stop at end-of-answer or here"),
       W_bool("chat", True),
       W_choice("precision", "bfloat16", ["bfloat16", "float16", "float32", "int8", "int4"],
                hint="precision you'd ship weights at (Quantize'd weights use their own bits)"),
       W_num("watts", 0, 0, 500, 1, slider=False,
             hint="0 = measure with the CPU's energy meter if it has one; otherwise your CPU's power under load")],
      output_node=True, heavy=True,
      desc="What answers cost: tokens per answer (and hidden prompt-template tokens), speed, measured energy "
           "per answer and tokens per joule, plus the model's size and energy as you'd deploy it. "
           "Connect a reference to compare.")
def n_efficiency(model, reference, prompts, max_tokens, chat, precision, watts, _ctx):
    from .efficiency import measure

    ps = [p.strip() for p in prompts.splitlines() if p.strip()]
    if not ps:
        raise ValueError("Add at least one prompt")
    mine = measure(model, ps, int(max_tokens), chat, precision, float(watts), _ctx.progress, "model")
    ref = measure(reference, ps, int(max_tokens), chat, precision, float(watts), _ctx.progress, "reference") \
        if reference is not None else None
    rows = [{**{k: (_r(v) if isinstance(v, float) else v) for k, v in r.items()},
             **({"ref_text": rr["text"], "ref_answer_tokens": rr["answer_tokens"]} if rr else {})}
            for r, rr in zip(mine["rows"], ref["rows"] if ref else [None] * len(ps))]
    rs = lambda d: {k: (_r(v) if isinstance(v, float) else v) for k, v in d.items()}  # noqa: E731
    return (), {"kind": "efficiency", "edits": model.describe(), "precision": precision,
                "measured": watts <= 0 and mine["meter"] is not None, "meter": mine["meter"],
                "watts": watts,
                "model": rs(mine["summary"]), "ref": rs(ref["summary"]) if ref else None, "rows": rows}


# ===========================================================================
# Sweep & export
def W_noderef(name, hint=""):
    return {"name": name, "kind": "noderef", "default": "", "hint": hint}


def W_widgetref(name, of, hint=""):
    return {"name": name, "kind": "widgetref", "of": of, "default": "", "hint": hint}


@node("Sweep", "Sweep", "Analyze", [("model", "MODEL"), ("reference", "MODEL?")], [],
      [W_noderef("target", hint="an upstream node whose slider to vary"),
       W_widgetref("param", "target", hint="which numeric setting"),
       W_num("start", 0.0, -1e9, 1e9, 0.01, slider=False), W_num("stop", 1.0, -1e9, 1e9, 0.01, slider=False),
       W_num("steps", 9, 2, 41, 1),
       W_text("text", DEFAULT_EVAL, multiline=True, hint="reference text for perplexity / KL"),
       W_num("sample_tokens", 16, 0, 64, 1, hint="greedy text sample at each value (0 = off)"),
       W_text("prompt", "Tell me about your weekend.", hint="prompt for text samples"),
       W_choice("eval", "none", ["none"] + list(SUITES) + list(BENCHMARKS),
                hint="also chart accuracy on an eval suite or benchmark (benchmarks use 50 questions)"),
       W_bool("efficiency", False,
              hint="also chart answer length and energy per answer (answers the Efficiency node's default "
                   "prompts, up to 160 tokens each, at every value: slow)")],
      output_node=True, heavy=True,
      desc="Vary one setting of an upstream node across a range and chart perplexity, KL vs. the reference "
           "model, and a text sample at each value. Not run by Live mode.")
def n_sweep(model, reference, target, param, start, stop, steps, text, sample_tokens, prompt, eval, _ctx,
            efficiency=False):
    nodes = _ctx.nodes
    link = (nodes[_ctx.node_id].get("inputs") or {}).get("model")
    if not target or target not in nodes:
        raise ValueError("Pick a node to sweep (the 'target' dropdown)")
    tdef = NODES[nodes[target]["type"]]
    wdef = next((w for w in tdef.widgets if w["name"] == param and w["kind"] in ("slider", "number")), None)
    if wdef is None:
        raise ValueError(f"Pick a numeric setting of {tdef.title} to sweep (the 'param' dropdown)")
    n = int(steps)
    vals = []
    for i in range(n):
        v = _coerce(wdef, start + (stop - start) * i / (n - 1))
        if v not in vals:
            vals.append(v)
    current = _coerce(wdef, (nodes[target].get("widgets") or {}).get(param))

    lm0 = get_model(model.base)
    ids = lm0.tokenizer(text)["input_ids"][:512]
    if len(ids) < 2:
        raise ValueError("Reference text is too short")
    lp_ref, ref_ppl = None, None
    if reference is not None:
        with materialize(reference) as lm:
            lp_ref = A.score(lm, ids, 1).cpu()
        tgt = torch.tensor(ids[1:])[:, None]
        ref_ppl = math.exp(-lp_ref.gather(1, tgt).mean().item())

    items, metas, norm = _eval_items(eval) if eval != "none" else (None, None, False)
    acc_key = "acc_norm" if norm else "acc"
    ref_acc = _score(reference, items, metas, norm)[acc_key] if (items and reference is not None) else None

    points, keys = [], set()
    tgt = torch.tensor(ids[1:])[:, None]
    eff_prompts = [p for p in EFFICIENCY_PROMPTS.splitlines() if p.strip()]
    for i, v in enumerate(vals):
        _ctx.progress(i, len(vals), f"{param} = {v}")
        g2 = copy.deepcopy(nodes)
        g2[target].setdefault("widgets", {})[param] = v
        ev, _ = _evaluator(g2, lambda e: None)
        try:
            spec = ev(str(link[0]))[int(link[1])]
        except NodeError as e:
            points.append({"v": v, "error": str(e)})
            continue
        keys.add(spec.key)
        pt = {"v": v}
        with materialize(spec) as lm:
            lp = A.score(lm, ids, 1).cpu()
            nll = -lp.gather(1, tgt).mean().item()
            pt["ppl"] = _r(math.exp(min(nll, 50)))
            if lp_ref is not None:
                m = min(lp.shape[-1], lp_ref.shape[-1])
                a, b = lp_ref[:, :m], lp[:, :m]
                pt["kl"] = _r((a.exp() * (a - b)).sum(-1).clamp_min(0).mean().item())
                pt["agree"] = _r((a.argmax(-1) == b.argmax(-1)).float().mean().item())
            if sample_tokens > 0:
                pids = A.build_prompt_ids(lm, prompt, True)
                _, txt, _ = A.generate(lm, pids, int(sample_tokens), 0.0, 1.0, 0)
                pt["sample"] = txt
            if items:
                pt["acc"] = _r(A.grade(items, A.score_choices(lm, items), metas, norm)[acc_key])
            if efficiency:
                from .efficiency import measure_loaded
                es = measure_loaded(lm, spec, eff_prompts, 160, True, "bfloat16", 0)["summary"]
                pt["tokens"] = _r(es["answer_tokens"])
                if es["j_per_answer"] is not None:
                    pt["joules"] = _r(es["j_per_answer"])
        points.append(pt)
    _ctx.progress(len(vals), len(vals), "")
    if len(keys) == 1 and len(vals) > 1:
        raise ValueError(f"Changing {tdef.title} → {param} doesn't change the model at the Sweep's input. "
                         "Is that node upstream of it?")
    return (), {"kind": "sweep", "target": target, "target_title": tdef.title, "param": param,
                "current": current, "points": points, "has_ref": reference is not None,
                "ref_ppl": _r(ref_ppl) if ref_ppl else None, "eval": eval if items else None,
                "ref_acc": _r(ref_acc) if ref_acc is not None else None,
                "efficiency": bool(efficiency)}


@node("Export", "Export Model", "Output", [("model", "MODEL")], [],
      [W_text("name", "my-edit", hint="folder name under exports/ (overwritten if it exists)"),
       W_choice("dtype", "float16", ["float16", "bfloat16", "float32"]),
       W_bool("verify", True, hint="reload the files and check they reproduce the in-app model"),
       W_choice("gguf", "off", ["off", "f16", "bf16", "q8_0"],
                hint="also write a GGUF: needs a llama.cpp checkout, set with the LLAMA_CPP_DIR environment variable")],
      output_node=True, manual=True,
      desc="Save the edited model as a standard Hugging Face folder (safetensors + config + tokenizer) "
           "with a Modelfile for Ollama. Steering and skipped layers are baked in where possible.")
def n_export(model, name, dtype, verify, gguf, _ctx):
    from .export import export_model

    r = export_model(model, name, dtype, verify, gguf, lambda d, t, note="": _ctx.progress(d, t, note))
    return (), {"kind": "export", **r}


# ===========================================================================
# Connections: hosted models (Claude, GPT, Gemini, Grok, Hermes, ...) and agents
from . import connections as CONN  # noqa: E402

API_MODEL_SUGGESTIONS = [
    "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2",
    "gpt-5", "gpt-5-mini", "gemini-2.5-pro", "gemini-2.5-flash", "grok-4",
    "nousresearch/hermes-4-405b", "nousresearch/hermes-4-70b", "Hermes-4-405B", "llama3.2", "qwen3:8b",
]


@node("APIModel", "API Model", "Connections", outputs=[("llm", "LLM")],
      widgets=[W_text("connection", "anthropic", suggestions=list(CONN.PRESETS),
                      hint="a connection id from the Connections panel (anthropic, openai, gemini, xai, openrouter, "
                           "nous, ollama, ... or one you added)"),
               W_text("model", "claude-opus-5-5", suggestions=API_MODEL_SUGGESTIONS,
                      hint="the provider's model id; the Connections panel lists them"),
               W_choice("effort", "default", ["default", "low", "medium", "high", "xhigh", "max"],
                        hint="Claude only: how hard it thinks (default = the model's own default)")],
      desc="A frontier or hosted model reached through a connection. Feed it to Ask, Agent, or a Refusal Rate judge.")
def n_api_model(connection, model, effort):
    c = CONN.get(connection)
    if c["kind"] not in CONN.CHAT_KINDS:
        raise ValueError(f"{c['name']} is a web-search connection, not a model")
    if not model.strip():
        raise ValueError("Pick a model id")
    ref = CONN.LLMRef(c["id"], model.strip(), effort)
    return (ref,), {"kind": "llm", **ref.describe(), "ready": bool(CONN.key_for(c)[1]) or bool(c.get("no_key"))
                    or c["kind"] == "anthropic"}


@node("AskLLM", "Ask API Model", "Connections", [("llm", "LLM"), ("prompt", "TEXT")], [("text", "TEXT")],
      [W_text("system", "", multiline=True, hint="optional system prompt"),
       W_num("max_tokens", 2000, 16, 32000, 16, slider=False)],
      output_node=True, heavy=True,
      desc="Send a prompt to a hosted model. Its answer is TEXT, so it can become the prompt of a local Generate. "
           "Answers are cached: the same prompt isn't paid for twice. Live mode skips it.")
def n_ask(llm, prompt, system, max_tokens):
    r = CONN.chat(llm, prompt, system, max_tokens)
    if r["stop"] == "refusal" and not r["text"]:
        raise RuntimeError("The model declined" + (f": {r['refusal']}" if r.get("refusal") else ""))
    return (r["text"],), {"kind": "ask", **r, "llm": llm.describe()}


@node("Agent", "Agent", "Connections",
      [("llm", "LLM"), ("task", "TEXT"), ("model", "MODEL?"), ("reference", "MODEL?")], [("answer", "TEXT")],
      [W_bool("waits_tools", True, hint="let it ask, benchmark and measure the connected local model(s)"),
       W_bool("web", True, hint="let it search the web and read pages (Claude: Anthropic's hosted web tools; "
                                "others: fetch_url, plus web_search if a Brave or Tavily connection is set up)"),
       W_text("system", "", multiline=True, hint="optional instructions; empty = a short default for model research"),
       W_num("max_steps", 12, 1, 40, 1, hint="model calls before it has to stop"),
       W_num("max_tokens", 8000, 256, 64000, 256, slider=False)],
      output_node=True, manual=True,
      desc="A hosted model working in a loop with tools: it can query, benchmark and measure the local models wired in, "
           "and search and read the web. It gets no files or commands on this computer. Runs only when you click.")
def n_agent(llm, task, model, reference, waits_tools, web, system, max_steps, max_tokens, _ctx):
    from .agents import run_agent, waits_tools as make_tools

    tools = make_tools(model, reference, lambda note: _ctx.progress(0, 0, note)) if waits_tools else []
    r = run_agent(llm, task, system, tools, web, max_steps, max_tokens,
                  lambda s: _ctx.emit({"event": "agent_step", "node": _ctx.node_id, "step": s}))
    return (r["answer"],), {"kind": "agent", **r, "llm": llm.describe(), "task": task}


@node("Serve", "Serve Model", "Output", [("model", "MODEL")], [],
      [W_text("name", "my-edit", hint="served as waits/<name> on the OpenAI-compatible endpoint")],
      output_node=True, manual=True,
      desc="Publish the edited model on Waits' OpenAI-compatible endpoint (/v1) so outside agents such as Hermes Agent "
           "can use it, for as long as Waits is open. The address and key are in the Connections panel.")
def n_serve(model, name):
    from . import serve

    mid = serve.publish(name, model)
    return (), {"kind": "serve", "id": mid, "base": model.base, "edits": model.describe()}


# ===========================================================================
# Executor
_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_CACHE_MAX = 512


def _vkey(v: Any) -> Any:
    if hasattr(v, "key"):
        return v.key
    return v


def _coerce(wdef: dict, v):
    if v is None:
        v = wdef["default"]
    k = wdef["kind"]
    if k in ("slider", "number"):
        v = float(v)
        if v != v:  # NaN
            v = float(wdef["default"])
        # limits are enforced here too, not just by the UI (a crafted graph could ask for huge jobs)
        if wdef.get("min") is not None:
            v = max(v, float(wdef["min"]))
        if wdef.get("max") is not None:
            v = min(v, float(wdef["max"]))
        if wdef.get("step", 1) >= 1 and float(wdef["default"]).is_integer():
            v = int(round(v))
        return v
    if k == "bool":
        return bool(v)
    return str(v)


class NodeError(Exception):
    def __init__(self, node_id, msg):
        super().__init__(msg)
        self.node_id = node_id


def run_graph(graph: dict, emit: Callable[[dict], None], only=None, skip_heavy=False):
    """graph = {"nodes": {id: {"type", "widgets": {}, "inputs": {name: [src_id, slot]}}}}

    only: run just these node ids (and what they depend on).
    skip_heavy: leave out heavy nodes (Live mode). Manual nodes run only when listed in `only`.
    """
    nodes = graph["nodes"]
    CANCEL.clear()
    ev, visiting = _evaluator(nodes, emit)

    if only:
        targets = [str(x) for x in only if str(x) in nodes]
    else:
        targets = []
        for nid, n in nodes.items():
            nd = NODES.get(n.get("type"))
            if not nd or not nd.output_node or nd.manual or (skip_heavy and nd.heavy):
                continue
            targets.append(nid)
        # load models first so first-run downloads show up on the Load node
        targets = [nid for nid, n in nodes.items() if n.get("type") == "LoadModel"] + targets
    ok = 0
    for nid in targets:
        try:
            ev(nid)
            ok += 1
        except Cancelled:
            emit({"event": "cancelled"})
            break
        except NodeError as e:
            visiting.clear()
            emit({"event": "error", "node": e.node_id, "message": str(e)})
    emit({"event": "done", "ok": ok, "total": len(targets)})


def diff_map(graph: dict, node_id: str) -> dict:
    """Relative weight change per parameter for the MODEL output of one node."""
    ev, _ = _evaluator(graph["nodes"], lambda e: None)
    outs = ev(str(node_id))
    spec = next((o for o in outs if isinstance(o, ModelSpec)), None)
    if spec is None:
        raise ValueError("node has no MODEL output")
    ops = spec.describe()
    activation = [o["op"] for o in ops if o["op"] in ("steer", "skip")]
    rel = {}
    with materialize(spec) as lm:
        ids = {id(p): (p, orig) for p, orig in lm.touched.values()}
        for name, p in lm.model.named_parameters():
            if id(p) in ids:
                orig = ids[id(p)][1]
                rel[name] = ((p.float() - orig.float()).norm() / (orig.float().norm() + 1e-12)).item()
    return {"base": spec.base, "n_ops": len(ops), "ops": ops, "activation": activation, "rel": rel}


def _evaluator(nodes: dict, emit: Callable[[dict], None]):
    memo: dict[str, tuple] = {}
    visiting: set = set()

    def ev(nid: str):
        if nid in memo:
            return memo[nid]
        if nid in visiting:
            raise NodeError(nid, "Cycle in graph")
        visiting.add(nid)
        n = nodes.get(nid)
        if n is None:
            raise NodeError(nid, "Missing node")
        nd = NODES.get(n["type"])
        if nd is None:
            raise NodeError(nid, f"Unknown node type {n['type']}")
        args = {}
        for name, typ in nd.inputs:
            link = (n.get("inputs") or {}).get(name)
            if not link:
                if typ.endswith("?"):
                    args[name] = None
                    continue
                raise NodeError(nid, f"Input '{name}' is not connected")
            outs = ev(str(link[0]))
            args[name] = outs[int(link[1])]
        for w in nd.widgets:
            args[w["name"]] = _coerce(w, (n.get("widgets") or {}).get(w["name"]))
        key = hashlib.sha1(json.dumps([nd.type, {k: _vkey(v) for k, v in args.items()}],
                                      sort_keys=True, default=str).encode(), usedforsecurity=False).hexdigest()
        if nd.wants_ctx:
            args["_ctx"] = Ctx(nid, nodes, emit)
        if not nd.manual and key in _CACHE and _still_valid(_CACHE[key][0]):
            _CACHE.move_to_end(key)
            outs, ui = _CACHE[key]
            if ui is not None:
                emit({"event": "result", "node": nid, "ui": ui, "cached": True})
        else:
            check_cancel()
            emit({"event": "start", "node": nid, "title": nd.title})
            try:
                outs, ui = nd.fn(**args)
            except (NodeError, Cancelled):
                raise
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                raise NodeError(nid, f"{type(e).__name__}: {e}") from e
            _CACHE[key] = (outs, ui)
            while len(_CACHE) > _CACHE_MAX:
                _CACHE.popitem(last=False)
            if ui is not None:
                emit({"event": "result", "node": nid, "ui": ui, "cached": False})
        visiting.discard(nid)
        memo[nid] = outs
        return outs

    return ev, visiting


def _still_valid(outs: tuple) -> bool:
    # a cached Direction whose tensor was dropped must be recomputed
    return all(not isinstance(o, Direction) or o.key in DIRECTIONS for o in outs)


def nodes_public():
    return [n.public() for n in NODES.values()]
