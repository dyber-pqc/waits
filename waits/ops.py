"""Edit operations and the `materialize` context that applies them reversibly.

A model flowing through the graph is a ModelSpec: a base model id plus an ordered
list of ops. Nothing is copied until a node actually needs to run the model; then
`materialize` snapshots only the tensors the ops touch, applies the ops (weight
edits in place, activation edits as forward hooks), yields, and restores.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .analysis import token_mean_dir
from .models import MODEL_LOCK, Arch, Loaded, get_model, parse_index_set

# Directions are tensors; ops reference them by key so specs stay hashable JSON.
DIRECTIONS: dict[str, torch.Tensor] = {}


def _h(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode(), usedforsecurity=False).hexdigest()[:16]


@dataclass(frozen=True)
class ModelSpec:
    base: str
    ops: tuple = ()  # tuple of canonical JSON strings

    def with_op(self, **op) -> "ModelSpec":
        return ModelSpec(self.base, self.ops + (json.dumps(op, sort_keys=True),))

    @property
    def key(self) -> str:
        return _h({"base": self.base, "ops": list(self.ops)})

    def describe(self) -> list[dict]:
        return [json.loads(o) for o in self.ops]

    def to_obj(self) -> dict:
        return {"base": self.base, "ops": list(self.ops)}

    @staticmethod
    def from_obj(o: dict) -> "ModelSpec":
        return ModelSpec(o["base"], tuple(o["ops"]))


TOPICS: dict[str, dict] = {}  # topic direction key -> {threshold, layer}


@dataclass(frozen=True)
class Direction:
    key: str
    layer: int
    norm: float


# ---------------------------------------------------------------------------
# helpers
def _named_params(lm: Loaded):
    seen = set()
    for name, p in lm.model.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            continue
        seen.add(id(p))
        yield name, p


def select_params(lm: Loaded, pattern: str, layers: str):
    rx = re.compile(pattern) if pattern else None
    all_layers = (layers or "all").strip().lower() in ("", "all", "*")
    layer_set = None if all_layers else set(parse_index_set(layers, lm.arch.n_layers))
    hits = []
    for name, p in _named_params(lm):
        if rx and not rx.search(name):
            continue
        if layer_set is not None:
            li = Arch.layer_of(name)
            if li is None or li not in layer_set:
                continue
        hits.append((name, p))
    if not hits:
        raise ValueError(f"No parameters match pattern {pattern!r} in layers {layers!r}")
    return hits


def _unit_dir(key: str, lm: Loaded) -> torch.Tensor:
    if key not in DIRECTIONS:
        raise ValueError("Direction not computed yet (re-run its node)")
    d = DIRECTIONS[key].to(lm.device, torch.float32)
    return d / (d.norm() + 1e-8)


def _hidden_of(output):
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden(output, new):
    if isinstance(output, tuple):
        return (new,) + tuple(output[1:])
    return new


# ---------------------------------------------------------------------------
# op implementations: fn(lm, op, touch, hooks)
def op_scale(lm, op, touch, hooks):
    for _, p in select_params(lm, op["pattern"], op["layers"]):
        touch(p)
        p.mul_(op["factor"])


def op_noise(lm, op, touch, hooks):
    g = torch.Generator(device="cpu").manual_seed(int(op["seed"]))
    for _, p in select_params(lm, op["pattern"], op["layers"]):
        touch(p)
        n = torch.randn(p.shape, generator=g, dtype=torch.float32)
        p.add_((n * op["std"] * p.float().std()).to(p.device, p.dtype))


def op_prune(lm, op, touch, hooks):
    s = float(op["sparsity"])
    if s <= 0:
        return
    for _, p in select_params(lm, op["pattern"], op["layers"]):
        touch(p)
        a = p.detach().float().abs().flatten()
        k = max(1, min(a.numel(), int(s * a.numel())))
        thr = a.kthvalue(k).values
        p.masked_fill_(p.abs() <= thr.to(p.dtype), 0)


def op_quantize(lm, op, touch, hooks):
    bits = int(op["bits"])
    qmax = 2 ** (bits - 1) - 1
    for _, p in select_params(lm, op["pattern"], op["layers"]):
        touch(p)
        w = p.detach().float()
        if w.dim() >= 2:
            scale = w.abs().amax(dim=-1, keepdim=True) / max(qmax, 1)
        else:
            scale = w.abs().max() / max(qmax, 1)
        scale = scale.clamp_min(1e-12)
        q = (w / scale).round().clamp(-qmax - 1, qmax) if bits > 1 else torch.sign(w)
        p.copy_((q * scale).to(p.dtype))


def op_lowrank(lm, op, touch, hooks):
    keep = float(op["keep"])
    for _, p in select_params(lm, op["pattern"], op["layers"]):
        if p.dim() != 2:
            continue
        touch(p)
        U, S, Vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
        k = max(1, round(keep * S.numel()))
        p.copy_(((U[:, :k] * S[:k]) @ Vh[:k]).to(p.dtype))


def op_heads(lm, op, touch, hooks):
    a = lm.arch
    for li in parse_index_set(op["layers"], a.n_layers):
        W, axis = a.attn_out(li)
        touch(W)
        for h in parse_index_set(op["heads"], a.n_heads):
            sl = slice(h * a.head_dim, (h + 1) * a.head_dim)
            (W[:, sl] if axis == 1 else W[sl, :]).mul_(op["factor"])


def op_neurons(lm, op, touch, hooks):
    a = lm.arch
    for li in parse_index_set(op["layers"], a.n_layers):
        W, axis = a.mlp_out(li)
        touch(W)
        idx = torch.tensor(parse_index_set(op["neurons"], W.shape[axis]), device=W.device)
        if idx.numel() == 0:
            continue
        if axis == 1:
            W[:, idx] *= op["factor"]
        else:
            W[idx, :] *= op["factor"]


def op_orthogonalize(lm, op, touch, hooks):
    r = _unit_dir(op["dir"], lm)
    strength = float(op["strength"])
    layer_set = set(parse_index_set(op["layers"], lm.arch.n_layers))
    for name, t, axis in lm.arch.resid_writers(include_embed=bool(op.get("embed"))):
        li = Arch.layer_of(name)
        if li is not None and li not in layer_set:
            continue
        touch(t)
        w = t.detach().float()
        if w.dim() == 1:
            w = w - strength * (w @ r) * r
        elif axis == 0:  # [hidden, in]
            w = w - strength * torch.outer(r, r @ w)
        else:  # [*, hidden]
            w = w - strength * torch.outer(w @ r, r)
        t.copy_(w.to(t.dtype))


def op_skip(lm, op, touch, hooks):
    def hook(mod, args, kwargs, output):
        hs = args[0] if args else kwargs["hidden_states"]
        return _replace_hidden(output, hs)

    for li in parse_index_set(op["layers"], lm.arch.n_layers):
        hooks.append(lm.arch.layers[li].register_forward_hook(hook, with_kwargs=True))


def op_steer(lm, op, touch, hooks):
    raw = DIRECTIONS.get(op["dir"])
    if raw is None:
        raise ValueError("Direction not computed yet (re-run its node)")
    vec = raw.to(lm.device, lm.dtype) * float(op["strength"])

    def hook(mod, args, output):
        return _replace_hidden(output, _hidden_of(output) + vec)

    li = parse_index_set(str(op["layer"]), lm.arch.n_layers)
    for i in li:
        hooks.append(lm.arch.layers[i].register_forward_hook(hook))


def op_csteer(lm, op, touch, hooks):
    """Steer only the sequences a topic direction flags.

    At the topic layer, each sequence's unit-scaled token residuals are averaged and projected on the
    topic direction; above the threshold (or below it, for "off topic") the sequence is flagged.
    The decision is made on the full-prompt pass and kept for the tokens generated after it.
    """
    raw = DIRECTIONS.get(op["dir"])
    if raw is None or op["topic"] not in DIRECTIONS:
        raise ValueError("Direction or topic not computed yet (re-run their nodes)")
    vec = raw.to(lm.device, lm.dtype) * float(op["strength"])
    topic = _unit_dir(op["topic"], lm)
    tl = int(op["topic_layer"])
    layers = parse_index_set(str(op["layer"]), lm.arch.n_layers)
    if any(li < tl for li in layers):
        raise ValueError(f"The topic is read at layer {tl}, after the steering layer {min(layers)}. "
                         "Use a Topic Detector layer at or before the steering layer.")
    off = op.get("when") == "off topic"
    thr_chat = float(op["threshold"])
    thr_plain = float(op.get("threshold_plain", thr_chat))
    marker = op.get("chat_marker")
    skip_plain = marker is not None and op.get("plain", "skip") == "skip"
    pad = lm.tokenizer.pad_token_id if lm.tokenizer.pad_token_id is not None else 0
    state = {"flag": None, "chat": None, "mask": None}

    def read_ids(mod, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None and ids.dim() == 2 and (ids.shape[1] > 1 or state["chat"] is None
                                                   or state["chat"].shape[0] != ids.shape[0]):
            state["chat"] = (ids == marker).any(1) if marker is not None else torch.zeros(ids.shape[0], dtype=torch.bool)
            # batched scoring pads on the right; a real token equal to the pad id only matters at the very end
            real = ids != pad
            real[:, 0] = True
            state["mask"] = real if bool((~real).any()) else None

    def read_topic(mod, args, output):
        h = _hidden_of(output)
        if h.shape[1] > 1 or state["flag"] is None or state["flag"].shape[0] != h.shape[0]:
            mask = state["mask"] if state["mask"] is not None and state["mask"].shape == h.shape[:2] else None
            score = token_mean_dir(h, mask) @ topic
            chat = state["chat"] if state["chat"] is not None and state["chat"].shape[0] == h.shape[0] \
                else torch.ones(h.shape[0], dtype=torch.bool)
            thr = torch.where(chat.to(score.device), torch.tensor(thr_chat), torch.tensor(thr_plain)).to(score)
            flag = (score < thr) if off else (score > thr)
            state["flag"] = flag & chat.to(flag.device) if skip_plain else flag

    def steer(mod, args, output):
        f = state["flag"]
        if f is None or not bool(f.any()):
            return None
        h = _hidden_of(output)
        return _replace_hidden(output, h + vec * f.to(h.dtype)[:, None, None])

    hooks.append(lm.model.register_forward_pre_hook(read_ids, with_kwargs=True))  # chat-formatted or plain text?
    hooks.append(lm.arch.layers[tl].register_forward_hook(read_topic))  # registered first: reads before steering
    for li in layers:
        hooks.append(lm.arch.layers[li].register_forward_hook(steer))


def op_blend(lm, op, touch, hooks):
    """Apply `inner` ops, then move each touched weight to orig + alpha*(edited-orig)."""
    local: dict[int, tuple] = {}

    def t2(p):
        touch(p)
        if id(p) not in local:
            local[id(p)] = (p, p.detach().clone())

    for o in op["inner"]:
        apply_op(lm, json.loads(o), t2, hooks)
    alpha = float(op["alpha"])
    for p, orig in local.values():
        p.copy_(orig + alpha * (p - orig))


# ---------------------------------------------------------------------------
# merging: the other model's weights are computed up front (see _prefetch) and
# kept as CPU copies, because the other model may share this live model.
_WEIGHTS: "OrderedDict[str, dict]" = OrderedDict()
_WEIGHTS_MAX = 3


def weights_of(spec: ModelSpec) -> dict[str, torch.Tensor]:
    if spec.key in _WEIGHTS:
        _WEIGHTS.move_to_end(spec.key)
        return _WEIGHTS[spec.key]
    with materialize(spec) as lm:
        w = {n: p.detach().to("cpu").clone() for n, p in lm.model.named_parameters()}
    _WEIGHTS[spec.key] = w
    while len(_WEIGHTS) > _WEIGHTS_MAX:
        _WEIGHTS.popitem(last=False)
    return w


def _prefetch(ops):
    for o in ops:
        o = json.loads(o) if isinstance(o, str) else o
        if o["op"] == "merge":
            weights_of(ModelSpec.from_obj(o["other"]))
            if o.get("base_model"):
                weights_of(ModelSpec.from_obj(o["base_model"]))
        elif o["op"] == "blend":
            _prefetch(o["inner"])


def _slerp(a, b, t):
    af, bf = a.flatten(), b.flatten()
    an, bn = af / (af.norm() + 1e-12), bf / (bf.norm() + 1e-12)
    dot = (an @ bn).clamp(-1, 1)
    omega = torch.arccos(dot)
    if omega.abs() < 1e-4:
        return (1 - t) * a + t * b
    so = torch.sin(omega)
    return (torch.sin((1 - t) * omega) / so) * a + (torch.sin(t * omega) / so) * b


def _trim(d, density):
    if density >= 1:
        return d
    k = max(1, int(d.numel() * (1 - density)))
    thr = d.abs().flatten().kthvalue(k).values
    return torch.where(d.abs() > thr, d, torch.zeros_like(d))


def merge_tensor(method, a, b, base, t, density, scale, gen):
    if method == "linear":
        return (1 - t) * a + t * b
    if method == "slerp":
        return _slerp(a, b, t) if a.dim() > 0 and a.numel() > 1 else (1 - t) * a + t * b
    da, db = a - base, b - base
    if method == "task_arithmetic":  # A plus t x B's task vector
        return a + scale * t * db
    if method == "dare":
        def drop(d):
            if density >= 1:
                return d
            keep = (torch.rand(d.shape, generator=gen) < density).to(d.dtype)
            return d * keep / density
        return base + scale * ((1 - t) * drop(da) + t * drop(db))
    if method == "ties":
        wa, wb = 1 - t, t
        ta, tb = _trim(da, density) * wa, _trim(db, density) * wb
        sign = torch.sign(ta + tb)
        ma = (torch.sign(ta) == sign) & (ta != 0)
        mb = (torch.sign(tb) == sign) & (tb != 0)
        num = torch.where(ma, ta, 0) + torch.where(mb, tb, 0)
        den = ma * wa + mb * wb
        merged = torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))
        return base + scale * merged
    raise ValueError(f"unknown merge method {method}")


def op_merge(lm, op, touch, hooks):
    other = weights_of(ModelSpec.from_obj(op["other"]))
    basew = weights_of(ModelSpec.from_obj(op["base_model"])) if op.get("base_model") else None
    method = op["method"]
    if method in ("task_arithmetic", "ties", "dare") and basew is None:
        raise ValueError(f"'{method}' needs the common base model connected to the 'base' input")
    gen = torch.Generator().manual_seed(int(op.get("seed", 0)))
    n = 0
    for name, p in select_params(lm, op["pattern"], op["layers"]):
        if name not in other:
            raise ValueError(f"Model B has no parameter {name}; merges need the same architecture")
        b = other[name]
        if tuple(b.shape) != tuple(p.shape):
            raise ValueError(f"Shape mismatch at {name}: {tuple(p.shape)} vs {tuple(b.shape)}")
        base = basew[name].float() if basew is not None else None
        touch(p)
        out = merge_tensor(method, p.detach().float().cpu(), b.float(), base, float(op["t"]),
                           float(op["density"]), float(op["scale"]), gen)
        p.copy_(out.to(p.device, p.dtype))
        n += 1


OPS = {
    "scale": op_scale, "noise": op_noise, "prune": op_prune, "quantize": op_quantize,
    "lowrank": op_lowrank, "heads": op_heads, "neurons": op_neurons,
    "orthogonalize": op_orthogonalize, "skip": op_skip, "steer": op_steer, "csteer": op_csteer, "blend": op_blend,
    "merge": op_merge,
}


def apply_op(lm, op, touch, hooks):
    OPS[op["op"]](lm, op, touch, hooks)


@contextmanager
def materialize(spec: ModelSpec):
    lm = get_model(spec.base)
    with MODEL_LOCK:
        saved: dict[int, tuple] = {}
        hooks: list = []

        def touch(p):
            if id(p) not in saved:
                saved[id(p)] = (p, p.detach().clone())

        try:
            # weights of other models a merge needs, computed before this model is touched
            _prefetch(spec.ops)
            with torch.no_grad():
                for o in spec.ops:
                    apply_op(lm, json.loads(o), touch, hooks)
            lm.touched = saved  # id(param) -> (param, original) for diff views
            with torch.no_grad():
                yield lm
        finally:
            lm.touched = {}
            for h in hooks:
                h.remove()
            with torch.no_grad():
                for p, orig in saved.values():
                    p.copy_(orig)
