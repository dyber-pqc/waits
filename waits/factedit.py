"""Edit Fact: a rank-one change to one MLP layer that rewrites a single fact (the ROME method,
Meng et al. 2022, "Locating and Editing Factual Associations in GPT").

The MLP output projection is treated as a key -> value memory. The key is what the layer sees at the
subject's last token; the value is what it writes into the residual stream. We find a new value that makes
the model say the target, then change the projection so that key maps to the new value while other keys
(estimated from ordinary text) change as little as possible.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .analysis import _tok_str
from .cancel import check_cancel
from .evalsets import SUITES

PREFIXES = ["", "Here is a fact. ", "I read that ", "Question: where is it? Answer: "]
_C_CACHE: dict = {}


def _mlp_and_proj(lm, li):
    L = lm.arch.layers[li]
    if lm.arch.family == "llama":
        return L.mlp, L.mlp.down_proj
    return L.mlp, L.mlp.c_proj


def subject_index(tok, prompt: str, subject: str) -> int:
    i = prompt.find(subject)
    if i < 0:
        i = prompt.lower().find(subject.lower())
    if i < 0:
        raise ValueError("The subject must appear in the prompt, e.g. prompt 'The Eiffel Tower is in the city of' "
                         "with subject 'The Eiffel Tower'")
    n = len(tok(prompt[:i + len(subject)])["input_ids"])
    return n - 1


def _text_for_keys() -> list[str]:
    out = []
    for _, (_, items) in SUITES.items():
        for prompt, choices in items[:60]:
            out.append((prompt or "") + (choices[0] if choices else ""))
    return out


def _batch(lm, seqs: list[list[int]]):
    pad = lm.tokenizer.pad_token_id if lm.tokenizer.pad_token_id is not None else 0
    L = max(len(x) for x in seqs)
    x = torch.full((len(seqs), L), pad, dtype=torch.long)
    m = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, ids in enumerate(seqs):
        x[i, :len(ids)] = torch.tensor(ids)
        m[i, :len(ids)] = 1
    return x.to(lm.device), m.to(lm.device)


def key_covariance(lm, li, model_key: str):
    """Second moment of the projection's inputs over ordinary text, regularized so it can be inverted."""
    ck = (model_key, li)
    if ck in _C_CACHE:
        return _C_CACHE[ck]
    _, proj = _mlp_and_proj(lm, li)
    seqs = [ids for ids in (lm.tokenizer(t)["input_ids"][:48] for t in _text_for_keys()) if len(ids) > 1]
    ks = []
    for i in range(0, len(seqs), 64):
        check_cancel()
        x, m = _batch(lm, seqs[i:i + 64])
        got = {}
        hk = proj.register_forward_pre_hook(lambda mod, a: got.__setitem__("k", a[0].detach()))
        try:
            lm.model(x, attention_mask=m)
        finally:
            hk.remove()
        ks.append(got["k"][m.bool()].float())
    K = torch.cat(ks).to(torch.float64)
    C = K.T @ K / K.shape[0]
    C += torch.eye(C.shape[0], dtype=C.dtype, device=C.device) * C.diagonal().mean()
    _C_CACHE[ck] = C
    while len(_C_CACHE) > 8:
        _C_CACHE.pop(next(iter(_C_CACHE)))
    return C


def compute(lm, prompt: str, subject: str, target: str, layer: int, steps: int, model_key: str, progress=None):
    """Returns (r [hidden], u [inner]) with the edit W' = W + r u^T (in [hidden, inner] orientation), and stats."""
    tok = lm.tokenizer
    if not target.strip():
        raise ValueError("Give the new answer, e.g. ' Rome' (start it with a space)")
    tgt = tok(target, add_special_tokens=False)["input_ids"]
    if not tgt:
        raise ValueError("The target has no tokens")
    mlp, proj = _mlp_and_proj(lm, layer)
    ctxs = []
    for pre in PREFIXES:
        p = pre + prompt
        ids = tok(p)["input_ids"]
        s = subject_index(tok, p, subject)
        ctxs.append((ids, s))
    dev = lm.device
    # the subject's key (input of the output projection) and value (MLP output), averaged over the contexts
    keys, vals = [], []
    for ids, s in ctxs:
        got = {}
        h1 = proj.register_forward_pre_hook(lambda m, a: got.__setitem__("k", a[0].detach()))
        h2 = mlp.register_forward_hook(lambda m, a, o: got.__setitem__("v", (o[0] if isinstance(o, tuple) else o).detach()))
        try:
            lm.model(torch.tensor([ids], device=dev))
        finally:
            h1.remove()
            h2.remove()
        keys.append(got["k"][0, s].float())
        vals.append(got["v"][0, s].float())
    k_star = torch.stack(keys).mean(0)
    v0 = torch.stack(vals).mean(0)

    def p_target(ids_list):
        out = []
        for ids, _ in ids_list:
            seq = torch.tensor([ids + tgt], device=dev)
            lp = F.log_softmax(lm.model(seq).logits[0].float(), -1)
            out.append(sum(lp[len(ids) - 1 + j, t].item() for j, t in enumerate(tgt)))
        return out

    before = p_target(ctxs[:1])[0]

    # optimize a vector added to the MLP output at the subject's last token, all contexts in one batch
    delta = torch.zeros_like(v0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.5)
    max_norm = 4 * v0.norm().item()
    x, mask = _batch(lm, [ids + tgt for ids, _ in ctxs])
    rows = torch.arange(len(ctxs), device=dev)
    subj = torch.tensor([s for _, s in ctxs], device=dev)
    tpos = torch.tensor([[len(ids) - 1 + j for j in range(len(tgt))] for ids, _ in ctxs], device=dev)
    tids = torch.tensor(tgt, device=dev)[None].expand(len(ctxs), -1)

    def add(m, a, o):
        h = (o[0] if isinstance(o, tuple) else o).clone()
        h[rows, subj] = h[rows, subj] + delta.to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    hk = mlp.register_forward_hook(add)
    final_p = 0.0
    try:
        with torch.enable_grad():
            for step in range(int(steps)):
                check_cancel()
                if progress:
                    progress(step, int(steps), "finding the new value")
                lp = F.log_softmax(lm.model(x, attention_mask=mask).logits.float(), -1)
                tok_lp = lp[rows[:, None], tpos].gather(-1, tids[..., None])[..., 0]  # [ctx, n_tgt]
                nll = -tok_lp.mean(1)
                final_p = torch.exp(-nll).mean().item()
                if final_p > 0.95:
                    break
                loss = nll.mean() + 0.05 * (delta.norm() / (v0.norm() + 1e-8)) ** 2
                (g,) = torch.autograd.grad(loss, [delta])
                delta.grad = g
                opt.step()
                opt.zero_grad()
                with torch.no_grad():
                    if delta.norm() > max_norm:
                        delta.mul_(max_norm / delta.norm())
    finally:
        hk.remove()
    r = delta.detach().float()
    C = key_covariance(lm, layer, model_key)
    # u with u.k = 1 for the subject's key in every context (ROME's update, extended to several keys)
    K = torch.stack(keys).to(C.dtype).to(C.device)  # [ctx, inner]
    CiK = torch.linalg.solve(C, K.T)  # [inner, ctx]
    u = (CiK @ torch.linalg.solve(K @ CiK, torch.ones(K.shape[0], 1, dtype=C.dtype, device=C.device)))[:, 0].float()
    return r, u, {"log_p_before": before, "p_opt": final_p, "delta_norm": r.norm().item(), "v_norm": v0.norm().item(),
                  "subject_token": _tok_str(lm, ctxs[0][0][ctxs[0][1]]), "target_tokens": [_tok_str(lm, t) for t in tgt]}


def apply_rank1(lm, layer: int, r: torch.Tensor, u: torch.Tensor, touch, sign: float = 1.0):
    W, axis = lm.arch.mlp_out(layer)  # axis = where the inner (neuron) dimension lies
    touch(W)
    if axis == 1:  # [hidden, inner]
        W.add_((sign * torch.outer(r, u)).to(W.device, W.dtype))
    else:  # [inner, hidden]
        W.add_((sign * torch.outer(u, r)).to(W.device, W.dtype))


def top_next(lm, text: str, k: int = 3):
    ids = lm.tokenizer(text)["input_ids"]
    lp = F.softmax(lm.model(torch.tensor([ids], device=lm.device)).logits[0, -1].float(), -1)
    t = torch.topk(lp, k)
    return [[_tok_str(lm, int(i)), round(v, 4)] for v, i in zip(t.values.tolist(), t.indices.tolist())]
