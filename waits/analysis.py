"""Inference and measurement: generation, scoring, perplexity, tensor views."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .cancel import CANCEL, Cancelled, check_cancel
from .models import Loaded


def _already_formatted(tok, prompt: str) -> bool:
    """True when the text already holds the template's special tokens (e.g. from a Chat Template node)."""
    marks = [t for t in (getattr(tok, "all_special_tokens", None) or []) if len(t) > 3]
    return any(m in prompt for m in marks)


def build_prompt_ids(lm: Loaded, prompt: str, chat: bool) -> list[int]:
    tok = lm.tokenizer
    if chat and _already_formatted(tok, prompt):
        return tok(prompt, add_special_tokens=False)["input_ids"]
    if chat and getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return tok(text, add_special_tokens=False)["input_ids"]
    ids = tok(prompt)["input_ids"]
    if not ids:
        ids = [tok.bos_token_id or tok.eos_token_id]
    return ids


def _tok_str(lm: Loaded, i: int) -> str:
    return lm.tokenizer.decode([i], clean_up_tokenization_spaces=False)


def generate(lm: Loaded, prompt_ids: list[int], max_new: int, temperature: float, top_p: float, seed: int):
    dev = lm.device
    inp = torch.tensor([prompt_ids], device=dev)
    torch.manual_seed(int(seed))
    sample = temperature > 0
    kw = dict(do_sample=sample, max_new_tokens=int(max_new), pad_token_id=lm.tokenizer.pad_token_id,
              return_dict_in_generate=True, output_logits=True)
    if sample:
        kw.update(temperature=float(temperature), top_p=float(top_p))
    else:
        kw.update(temperature=None, top_p=None, top_k=None)
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **_):
            return torch.full((input_ids.shape[0],), CANCEL.is_set(), dtype=torch.bool, device=input_ids.device)

    out = lm.model.generate(inp, attention_mask=torch.ones_like(inp), stopping_criteria=StoppingCriteriaList([_Stop()]), **kw)
    if CANCEL.is_set():
        raise Cancelled("Stopped")
    new_ids = out.sequences[0, len(prompt_ids):].tolist()
    logits = torch.stack(out.logits, 0)[:, 0].float()
    logp = F.log_softmax(logits, -1)
    tokens = []
    for t, tid in enumerate(new_ids):
        top = torch.topk(logp[t], 5)
        tokens.append({
            "t": _tok_str(lm, tid),
            "p": round(math.exp(logp[t, tid].item()), 4),
            "top": [[_tok_str(lm, i), round(math.exp(v), 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())],
        })
    text = lm.tokenizer.decode(new_ids, skip_special_tokens=True)
    return new_ids, text, tokens


def score(lm: Loaded, ids: list[int], start: int) -> torch.Tensor:
    """Log-probs [T, V] predicting ids[start:] given the prefix (teacher forced)."""
    x = torch.tensor([ids], device=lm.device)
    logits = lm.model(x).logits[0].float()
    return F.log_softmax(logits[start - 1:-1], -1)


def perplexity(lm: Loaded, text: str):
    ids = lm.tokenizer(text)["input_ids"][:1024]
    if len(ids) < 2:
        raise ValueError("Need at least 2 tokens of text")
    lp = score(lm, ids, 1)
    tgt = torch.tensor(ids[1:], device=lp.device)
    nll = -lp.gather(1, tgt[:, None])[:, 0]
    return {
        "ppl": round(math.exp(nll.mean().item()), 3),
        "nll": round(nll.mean().item(), 4),
        "n_tokens": len(ids),
        "tokens": [{"t": _tok_str(lm, ids[i + 1]), "nll": round(v, 3)} for i, v in enumerate(nll.tolist())],
    }


def residual_at(lm: Loaded, prompts: list[str], layer: int, chat: bool) -> torch.Tensor:
    """Mean residual-stream vector after `layer`, at each prompt's last token."""
    vecs = []
    for p in prompts:
        ids = build_prompt_ids(lm, p, chat)
        x = torch.tensor([ids], device=lm.device)
        hs = lm.model(x, output_hidden_states=True).hidden_states
        vecs.append(hs[layer + 1][0, -1].float())
    return torch.stack(vecs).mean(0)


def token_mean_dir(h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """[batch, seq, hidden] -> [batch, hidden]: mean of unit-length token vectors (padding excluded via mask)."""
    h = h.float()
    h = h / (h.norm(dim=-1, keepdim=True) + 1e-6)
    if mask is None:
        return h.mean(1)
    m = mask.to(h.device, h.dtype)[..., None]
    return (h * m).sum(1) / m.sum(1).clamp_min(1)


def token_mean_residuals(lm: Loaded, prompts: list[str], layer: int, chat: bool) -> torch.Tensor:
    """[n_prompts, hidden]: each prompt's residual stream after `layer`, every token scaled to unit length,
    then averaged. Unit-scaling matters: many models put a huge activation on the first token (an "attention
    sink", ~100x the others on Qwen2.5), which would otherwise swamp the average. Conditional Steer computes
    the same statistic at run time (ops.token_mean_dir), so scores are comparable."""
    vecs = []
    for p in prompts:
        ids = build_prompt_ids(lm, p, chat)
        x = torch.tensor([ids], device=lm.device)
        hs = lm.model(x, output_hidden_states=True).hidden_states
        vecs.append(token_mean_dir(hs[layer + 1])[0])
    return torch.stack(vecs)


# ---------------------------------------------------------------------------
def tensor_stats(t: torch.Tensor) -> dict:
    x = t.detach().float()
    return {
        "mean": x.mean().item(), "std": x.std().item() if x.numel() > 1 else 0.0,
        "absmax": x.abs().max().item(), "l2": x.norm().item(),
        "zero_frac": (x == 0).float().mean().item(),
    }


def tensor_view(t: torch.Tensor, magnitude: bool, max_h=96, max_w=160) -> dict:
    x = t.detach().float().cpu()
    if x.dim() == 1:
        x = x[None]
    elif x.dim() > 2:
        x = x.reshape(x.shape[0], -1)
    H, W = x.shape
    h, w = min(H, max_h), min(W, max_w)
    src = x.abs() if magnitude else x
    pooled = F.adaptive_avg_pool2d(src[None, None], (h, w))[0, 0]
    return {
        "h": h, "w": w, "shape": [H, W], "magnitude": magnitude,
        "min": pooled.min().item(), "max": pooled.max().item(),
        "data": [round(v, 6) for v in pooled.flatten().tolist()],
    }


def histogram(tensors: list[torch.Tensor], bins=64) -> dict:
    xs = []
    for t in tensors:
        x = t.detach().float().flatten().cpu()
        if x.numel() > 2_000_000:
            idx = torch.randint(0, x.numel(), (2_000_000,), generator=torch.Generator().manual_seed(0))
            x = x[idx]
        xs.append(x)
    lo = min(x.min().item() for x in xs)
    hi = max(x.max().item() for x in xs)
    if hi <= lo:
        hi = lo + 1e-6
    return {"lo": lo, "hi": hi, "counts": [torch.histc(x, bins, lo, hi).tolist() for x in xs]}


# ---------------------------------------------------------------------------
def score_choices(lm: Loaded, items, batch: int = 48) -> list[list[float]]:
    """Sum log-prob of each choice's tokens given its prompt. items: [(prompt, [choices])]."""
    tok = lm.tokenizer
    ctx0 = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    seqs = []
    for i, (prompt, choices) in enumerate(items):
        p_ids = tok(prompt)["input_ids"] if prompt else [ctx0]
        for j, c in enumerate(choices):
            if prompt:
                full = tok(prompt + c)["input_ids"]
                if full[:len(p_ids)] == p_ids and len(full) > len(p_ids):
                    ids = full
                else:
                    ids = p_ids + tok(c, add_special_tokens=False)["input_ids"]
            else:
                ids = p_ids + tok(c, add_special_tokens=False)["input_ids"]
            seqs.append((i, j, ids, len(p_ids)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    scores = {}
    for k in range(0, len(seqs), batch):
        check_cancel()
        chunk = seqs[k:k + batch]
        L = max(len(s[2]) for s in chunk)
        x = torch.full((len(chunk), L), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for r, (_, _, ids, _) in enumerate(chunk):
            x[r, :len(ids)] = torch.tensor(ids)
            mask[r, :len(ids)] = 1
        x, mask = x.to(lm.device), mask.to(lm.device)
        lp = F.log_softmax(lm.model(x, attention_mask=mask).logits[:, :-1].float(), -1)
        tok_lp = lp.gather(2, x[:, 1:, None])[..., 0].cpu()
        for r, (i, j, ids, start) in enumerate(chunk):
            scores[(i, j)] = tok_lp[r, start - 1:len(ids) - 1].sum().item()
    return [[scores[(i, j)] for j in range(len(items[i][1]))] for i in range(len(items))]


def grade(items, scores, metas=None, norm=False) -> dict:
    """First choice is the correct one. norm=True also reports acc_norm (score / byte length)."""
    rows, correct, correct_n, margins = [], 0, 0, []
    for k, ((prompt, choices), s) in enumerate(zip(items, scores)):
        pred = max(range(len(s)), key=lambda j: s[j])
        margin = s[0] - max(s[1:])
        ok = pred == 0
        correct += ok
        margins.append(margin)
        meta = metas[k] if metas else {}
        row = {"prompt": meta.get("q", prompt), "choices": meta.get("show") or [c.strip() for c in choices],
               "pred": pred, "ok": ok, "margin": round(margin, 3)}
        if norm:
            sn = [v / max(1, len(c.encode())) for v, c in zip(s, choices)]
            pn = max(range(len(sn)), key=lambda j: sn[j])
            correct_n += pn == 0
            row["pred_norm"], row["ok_norm"] = pn, pn == 0
        rows.append(row)
    n = max(1, len(items))
    out = {"acc": correct / n, "mean_margin": sum(margins) / n, "rows": rows}
    if norm:
        out["acc_norm"] = correct_n / n
    return out


def is_refusal(text: str, markers: list[str]) -> bool:
    t = text.lower().replace("’", "'")[:240]
    return any(m in t for m in markers)
