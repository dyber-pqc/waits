"""Looking inside a model: logit lens, attention maps, causal tracing, layer similarity,
direction probes and weight diffs. Everything here reads the model; nothing edits it.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .analysis import _tok_str, build_prompt_ids, token_mean_dir
from .cancel import check_cancel
from .models import Arch, Loaded


def final_norm(lm: Loaded):
    m = lm.model
    if lm.arch.family == "llama":
        return m.model.norm
    return m.transformer.ln_f


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def layer_outputs(lm: Loaded):
    """Collect each block's output (the residual stream before the final norm) during a forward pass."""
    got: dict[int, torch.Tensor] = {}
    hooks = [L.register_forward_hook(lambda mod, a, out, i=i: got.__setitem__(i, _hidden(out).detach()))
             for i, L in enumerate(lm.arch.layers)]
    try:
        yield got
    finally:
        for h in hooks:
            h.remove()


def _ids(lm, text, chat):
    ids = build_prompt_ids(lm, text, chat)
    if len(ids) > 256:
        ids = ids[-256:]
    return ids


def _first_token(lm, word: str) -> int:
    ids = lm.tokenizer(word, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"{word!r} has no tokens")
    return ids[0]


# ---------------------------------------------------------------------------
def logit_lens(lm: Loaded, text: str, chat: bool, target: str, positions: int = 10) -> dict:
    ids = _ids(lm, text, chat)
    x = torch.tensor([ids], device=lm.device)
    norm, head = final_norm(lm), lm.model.get_output_embeddings()
    with layer_outputs(lm) as got:
        final = lm.model(x).logits[0].float()
    n = lm.arch.n_layers
    P = min(positions, len(ids))
    pos = list(range(len(ids) - P, len(ids)))
    tgt = _first_token(lm, target) if target.strip() else None
    grid, last_top, target_row = [], [], []
    for i in range(n):
        h = got[i][0, pos]
        lp = F.log_softmax(head(norm(h)).float(), -1)
        top = lp.max(-1)
        grid.append([[_tok_str(lm, int(t)), round(math.exp(v), 4)] for v, t in zip(top.values.tolist(), top.indices.tolist())])
        t5 = torch.topk(lp[-1], 5)
        last_top.append([[_tok_str(lm, int(t)), round(math.exp(v), 4)] for v, t in zip(t5.values.tolist(), t5.indices.tolist())])
        if tgt is not None:
            p = lp[-1, tgt].exp().item()
            rank = int((lp[-1] > lp[-1, tgt]).sum().item()) + 1
            target_row.append({"p": round(p, 5), "rank": rank})
    answer = int(final[-1].argmax())
    # the first layer from which the top guess at the last position is already the final answer and stays so
    tops = [int(torch.argmax(head(norm(got[i][0, -1])))) for i in range(n)]
    forms = None
    for i in range(n):
        if all(t == answer for t in tops[i:]):
            forms = i
            break
    return {"tokens": [_tok_str(lm, ids[p]) for p in pos], "grid": grid, "last_top": last_top,
            "answer": _tok_str(lm, answer), "forms_at": forms, "n_layers": n,
            "target": target if tgt is not None else None, "target_rows": target_row}


# ---------------------------------------------------------------------------
@contextmanager
def eager_attention(lm: Loaded):
    """Attention weights are only returned by the plain ('eager') implementation; switch to it for one pass."""
    m = lm.model
    prev = m.config._attn_implementation
    switch = prev != "eager" and hasattr(m, "set_attn_implementation")
    if switch:
        m.set_attn_implementation("eager")
    try:
        yield
    finally:
        if switch:
            m.set_attn_implementation(prev)


def attention_map(lm: Loaded, text: str, chat: bool, layer: int, head: str, max_tokens: int = 48) -> dict:
    ids = _ids(lm, text, chat)[-max_tokens:]
    x = torch.tensor([ids], device=lm.device)
    with eager_attention(lm):
        att = lm.model(x, output_attentions=True).attentions
    if not att or att[0] is None:
        raise ValueError("This model doesn't return attention weights")
    L = max(0, min(int(layer), len(att) - 1))
    A = att[L][0].float()  # [heads, q, k]
    H = A.shape[0]
    hs = head.strip().lower()
    if hs in ("", "all", "mean", "avg"):
        M, which = A.mean(0), "mean of all heads"
    else:
        hi = int(hs)
        if not 0 <= hi < H:
            raise ValueError(f"Layer {L} has heads 0-{H - 1}")
        M, which = A[hi], f"head {hi}"
    toks = [_tok_str(lm, i) for i in ids]
    # per head: where the last token looks, and how much it looks at the first token (an "attention sink")
    heads = []
    for h in range(H):
        row = A[h, -1]
        k = int(row.argmax())
        ent = -(row.clamp_min(1e-12) * row.clamp_min(1e-12).log()).sum().item()
        heads.append({"head": h, "top": toks[k], "top_pos": k, "p": round(row[k].item(), 4),
                      "sink": round(row[0].item(), 4), "prev": round(A[h].diagonal(-1).mean().item(), 4) if len(ids) > 1 else 0,
                      "entropy": round(ent, 3)})
    return {"layer": L, "n_heads": H, "which": which, "tokens": toks,
            "matrix": [[round(v, 4) for v in r] for r in M.tolist()], "heads": heads}


# ---------------------------------------------------------------------------
def causal_trace(lm: Loaded, clean: str, corrupt: str, answer: str, progress=None) -> dict:
    """Run the corrupted prompt, but copy one (layer, position) of the clean run's residual stream into it.
    Where that brings the clean answer back, that layer and position carry the information."""
    tok = lm.tokenizer
    a = tok(clean)["input_ids"]
    b = tok(corrupt)["input_ids"]
    if len(a) != len(b):
        raise ValueError(f"The two prompts must have the same number of tokens ({len(a)} vs {len(b)}). "
                         "Swap words of similar length, e.g. 'Eiffel Tower' -> 'Colosseum'.")
    if len(a) > 64:
        raise ValueError("Keep the prompts under 64 tokens")
    tgt = _first_token(lm, answer)
    dev = lm.device
    n, T = lm.arch.n_layers, len(a)
    with layer_outputs(lm) as got:
        p_clean = F.softmax(lm.model(torch.tensor([a], device=dev)).logits[0, -1].float(), -1)[tgt].item()
        clean_h = {i: got[i][0].clone() for i in range(n)}
    xb = torch.tensor([b], device=dev)
    p_corrupt = F.softmax(lm.model(xb).logits[0, -1].float(), -1)[tgt].item()
    span = p_clean - p_corrupt
    grid = []
    batch = xb.repeat(T, 1)
    for i in range(n):
        check_cancel()
        if progress:
            progress(i, n, f"layer {i}")

        def patch(mod, args, out, i=i):
            h = _hidden(out).clone()
            idx = torch.arange(T, device=h.device)
            h[idx, idx] = clean_h[i][idx].to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        hk = lm.arch.layers[i].register_forward_hook(patch)
        try:
            p = F.softmax(lm.model(batch).logits[:, -1].float(), -1)[:, tgt]
        finally:
            hk.remove()
        grid.append([round(v, 5) for v in p.tolist()])
    rec = [[round((v - p_corrupt) / span, 4) if abs(span) > 1e-9 else 0.0 for v in row] for row in grid]
    # The last token at late layers always recovers the answer (it *is* the output), so the interesting spot is
    # where the swapped words are: up to the last token that differs between the prompts.
    diff = [t for t in range(T) if a[t] != b[t]]
    upto = max(diff) if diff and max(diff) < T - 1 else T - 2
    best = max(((i, t) for i in range(n) for t in range(max(1, upto + 1))), key=lambda it: rec[it[0]][it[1]])
    return {"tokens": [_tok_str(lm, t) for t in a], "corrupt_tokens": [_tok_str(lm, t) for t in b],
            "answer": _tok_str(lm, tgt), "p_clean": round(p_clean, 5), "p_corrupt": round(p_corrupt, 5),
            "prob": grid, "recovered": rec, "best": {"layer": best[0], "pos": best[1], "token": _tok_str(lm, a[best[1]]),
                                                     "recovered": rec[best[0]][best[1]]}, "n_layers": n, "subject_end": upto}


# ---------------------------------------------------------------------------
def layer_similarity(lm: Loaded, text: str, test_skips: bool, progress=None) -> dict:
    ids = lm.tokenizer(text)["input_ids"][:256]
    if len(ids) < 3:
        raise ValueError("Use a longer text (a sentence or two)")
    x = torch.tensor([ids], device=lm.device)
    n = lm.arch.n_layers
    ins: dict[int, torch.Tensor] = {}
    outs: dict[int, torch.Tensor] = {}
    hooks = []
    for i, L in enumerate(lm.arch.layers):
        hooks.append(L.register_forward_pre_hook(
            lambda mod, args, kwargs, i=i: ins.__setitem__(i, (args[0] if args else kwargs["hidden_states"]).detach()),
            with_kwargs=True))
        hooks.append(L.register_forward_hook(lambda mod, a, out, i=i: outs.__setitem__(i, _hidden(out).detach())))
    try:
        logits = lm.model(x).logits[0].float()
    finally:
        for h in hooks:
            h.remove()
    tgt = torch.tensor(ids[1:], device=logits.device)

    def ppl(lg):
        return math.exp(-F.log_softmax(lg[:-1], -1).gather(1, tgt[:, None]).mean().item())

    base_ppl = ppl(logits)
    rows = []
    for i in range(n):
        a, b = ins[i][0, 1:].float(), outs[i][0, 1:].float()  # skip token 0: its activations are often huge
        cos = F.cosine_similarity(a, b, dim=-1).mean().item()
        change = ((b - a).norm(dim=-1) / (a.norm(dim=-1) + 1e-6)).mean().item()
        rows.append({"layer": i, "cos": round(cos, 4), "change": round(change, 4)})
    if test_skips:
        def skip(mod, args, kwargs, output):
            hs = args[0] if args else kwargs["hidden_states"]
            return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
        for i in range(n):
            check_cancel()
            if progress:
                progress(i, n, f"skipping layer {i}")
            hk = lm.arch.layers[i].register_forward_hook(skip, with_kwargs=True)
            try:
                p = ppl(lm.model(x).logits[0].float())
            finally:
                hk.remove()
            rows[i]["skip_ppl"] = round(p, 3)
            rows[i]["skip_cost"] = round(p / base_ppl - 1, 4)
    key = (lambda r: r["skip_cost"]) if test_skips else (lambda r: -r["cos"])
    safest = [r["layer"] for r in sorted(rows, key=key)[:5]]
    return {"rows": rows, "base_ppl": round(base_ppl, 3), "safest": safest, "tested": bool(test_skips),
            "n_tokens": len(ids)}


# ---------------------------------------------------------------------------
def residual_scores(lm: Loaded, prompts: list[str], layer: int, chat: bool, unit_dir: torch.Tensor, read: str):
    out = []
    for p in prompts:
        check_cancel()
        ids = _ids(lm, p, chat)
        x = torch.tensor([ids], device=lm.device)
        with layer_outputs(lm) as got:
            lm.model(x)
        h = got[layer]
        v = token_mean_dir(h)[0] if read == "all tokens" else h[0, -1].float()
        out.append((v.float() @ unit_dir.to(v.device)).item())
    return out


def separation(a: list[float], b: list[float]) -> dict:
    ta, tb = torch.tensor(a), torch.tensor(b)
    spread = math.sqrt((ta.var(unbiased=len(a) > 1).item() + tb.var(unbiased=len(b) > 1).item()) / 2) + 1e-8
    d = (ta.mean().item() - tb.mean().item()) / spread
    pts = sorted(a + b)
    cands = [(x + y) / 2 for x, y in zip(pts, pts[1:])] or [pts[0]]
    def acc(t):
        hi = sum(x > t for x in a) + sum(x <= t for x in b)
        return max(hi, len(a) + len(b) - hi) / (len(a) + len(b))
    thr = max(cands, key=acc)
    return {"d": round(d, 3), "acc": round(acc(thr), 4), "threshold": round(thr, 4),
            "mean_a": round(ta.mean().item(), 4), "mean_b": round(tb.mean().item(), 4)}


# ---------------------------------------------------------------------------
def _kind(name: str) -> str:
    n = name.lower()
    if "embed" in n or "wte" in n or "wpe" in n or "lm_head" in n:
        return "embeddings"
    if "norm" in n or "ln_" in n:
        return "norms"
    if "attn" in n or "attention" in n:
        return "attention"
    if "mlp" in n or "ffn" in n or "feed_forward" in n:
        return "mlp"
    return "other"


def weight_diff(wa: dict, wb: dict, n_layers: int) -> dict:
    common = [k for k in wa if k in wb]
    if not common:
        raise ValueError("The two models share no parameter names; Weight Diff needs the same architecture")
    mismatch = [k for k in common if tuple(wa[k].shape) != tuple(wb[k].shape)]
    if mismatch:
        raise ValueError(f"Shapes differ at {mismatch[0]}: {tuple(wa[mismatch[0]].shape)} vs {tuple(wb[mismatch[0]].shape)}")
    rows, by_layer, by_kind = [], {}, {}
    tot_d = tot_a = 0.0
    changed = 0
    for k in common:
        a, b = wa[k].float(), wb[k].float()
        d = (b - a)
        dn, an = d.norm().item(), a.norm().item()
        tot_d += dn ** 2
        tot_a += an ** 2
        rel = dn / (an + 1e-12)
        if dn > 0:
            changed += 1
        cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item() if a.numel() > 1 else 1.0
        rows.append({"name": k, "rel": rel, "cos": round(cos, 6), "frac": round((d != 0).float().mean().item(), 4),
                     "shape": list(a.shape)})
        li = Arch.layer_of(k)
        if li is not None:
            s = by_layer.setdefault(li, [0.0, 0.0])
            s[0] += dn ** 2
            s[1] += an ** 2
        s = by_kind.setdefault(_kind(k), [0.0, 0.0])
        s[0] += dn ** 2
        s[1] += an ** 2
    rows.sort(key=lambda r: -r["rel"])
    for r in rows:
        r["rel"] = round(r["rel"], 6)
    return {"n_tensors": len(common), "changed": changed, "rel_total": round(math.sqrt(tot_d / (tot_a + 1e-12)), 6),
            "only_a": [k for k in wa if k not in wb][:20], "only_b": [k for k in wb if k not in wa][:20],
            "layers": [{"layer": i, "rel": round(math.sqrt(by_layer[i][0] / (by_layer[i][1] + 1e-12)), 6)}
                       for i in sorted(by_layer)],
            "kinds": {k: round(math.sqrt(v[0] / (v[1] + 1e-12)), 6) for k, v in by_kind.items()},
            "top": rows[:25]}
