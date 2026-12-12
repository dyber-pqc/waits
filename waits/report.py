"""Turn a workflow's results into one Markdown report.

Reports are meant to be shared, so they never include paths on this computer: exports are named, not located.
"""
from __future__ import annotations

import time


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _n(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return str(x)


def _edits(e):
    if not e:
        return "the unedited model"
    return ", ".join(o.get("op", "?") for o in e)


def _cell(s, w=80):
    s = str(s).replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= w else s[: w - 1] + "…"


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return out


def _quote(text, limit=1200):
    t = (text or "").strip() or "(empty)"
    if len(t) > limit:
        t = t[:limit] + "…"
    return ["> " + line for line in t.splitlines()]


def section(kind: str, ui: dict) -> list[str]:
    k = kind
    if k == "model":
        s = ui["summary"]
        return [f"`{s['id']}`: {s['n_params'] / 1e6:.0f}M parameters, {s['n_layers']} layers, {s['n_heads']} heads."]
    if k == "generation":
        return [f"Model: {_edits(ui.get('edits'))}.", ""] + _quote(ui["text"])
    if k == "compare":
        return [f"Mean KL {_n(ui['mean_kl'])}, top-1 agreement {_pct(ui['agree'])}, first different token: "
                f"{ui['first_divergence'] if ui['first_divergence'] is not None else 'none'}.", "", "**A**", ""] + \
            _quote(ui["text_a"]) + ["", "**B**", ""] + _quote(ui["text_b"])
    if k == "perplexity":
        return [f"Perplexity **{_n(ui['ppl'], 4)}** over {ui['n_tokens']} tokens ({_edits(ui.get('edits'))})."]
    if k == "eval":
        line = f"{ui['suite']}: **{_pct(ui['acc'])}** of {ui['n']} correct"
        if ui.get("acc_norm") is not None:
            line += f" (length-normalized {_pct(ui['acc_norm'])})"
        if ui.get("ref_acc") is not None:
            line += f"; reference {_pct(ui['ref_acc'])}. The edit broke {ui['broke']} and fixed {ui['fixed']}."
        return [line + "."]
    if k == "refusal":
        line = f"Refused **{_pct(ui['rate'])}** of {ui['n']} prompts"
        if ui.get("ref_rate") is not None:
            line += f" (reference: {_pct(ui['ref_rate'])})"
        rows = [[r["prompt"], "refused" if r["refused"] else "answered", r["text"]] for r in ui["rows"][:8]]
        return [line + ".", ""] + _table(["Prompt", "Result", "Reply"], rows)
    if k == "efficiency":
        m = ui["model"]
        rows = [["Edited", _n(m.get("answer_tokens")), _n(m.get("tok_per_s")), _n(m.get("j_per_answer"))]]
        if ui.get("ref"):
            r = ui["ref"]
            rows.append(["Reference", _n(r.get("answer_tokens")), _n(r.get("tok_per_s")), _n(r.get("j_per_answer"))])
        return _table(["", "Tokens per answer", "Tokens/s", "Joules per answer"], rows)
    if k == "sweep":
        cols = ["v", "ppl", "kl", "acc", "tokens", "joules"]
        cols = [c for c in cols if any(c in p for p in ui["points"])]
        rows = [[_n(p.get(c)) for c in cols] for p in ui["points"]]
        return [f"Sweep of {ui['target_title']} → {ui['param']}.", ""] + _table(cols, rows)
    if k == "export":
        lines = [f"Exported as `{ui['name']}` ({ui['size_mb']} MB, {len(ui['files'])} files)."]
        if ui.get("check"):
            c = ui["check"]
            lines.append(f"Reload check: top-1 agreement {_pct(c['top1_agree'])}, max logit difference {c['max_logit_diff']}.")
        if ui.get("licenses"):
            lines.append("License: " + "; ".join(f"{l['model']}: {l['license']}" for l in ui["licenses"]) + ".")
        lines += [f"- {w}" for w in ui.get("warnings", [])]
        return lines
    if k == "topic":
        return [f"Topic detector at layer {ui['layer']}: training accuracy {_pct(ui['train_acc'])}, "
                f"separation {_n(ui['separation'])}."]
    if k == "logitlens":
        line = f"Final answer `{ui['answer']}`"
        line += f", settled from layer {ui['forms_at']} of {ui['n_layers']}." if ui["forms_at"] is not None else "."
        lines = [line]
        if ui.get("target_rows"):
            rows = [[i, r["rank"], _n(r["p"])] for i, r in enumerate(ui["target_rows"])]
            lines += ["", f"Rank of `{ui['target']}` after each layer:", ""] + _table(["Layer", "Rank", "p"], rows)
        return lines
    if k == "attention":
        rows = [[h["head"], h["top"], _n(h["p"]), _n(h["sink"])] for h in ui["heads"]]
        return [f"Layer {ui['layer']}, {ui['which']}. Where the last token looks, per head:", ""] + \
            _table(["Head", "Most attended", "Weight", "On first token"], rows)
    if k == "trace":
        b = ui["best"]
        return [f"Answer `{ui['answer']}`: p = {_n(ui['p_clean'])} on the clean prompt, {_n(ui['p_corrupt'])} on the "
                f"corrupted one. The strongest recovery ({_pct(b['recovered'])}) comes from layer {b['layer']} at "
                f"token `{b['token']}`."]
    if k == "layersim":
        rows = [[r["layer"], _n(r["cos"]), _n(r["change"]), _n(r.get("skip_ppl"))] for r in ui["rows"]]
        return [f"Safest layers to skip: {', '.join(map(str, ui['safest']))} (perplexity unedited: {ui['base_ppl']}).", ""] + \
            _table(["Layer", "In/out similarity", "Relative change", "Perplexity if skipped"], rows)
    if k == "probe":
        lines = [f"Layer {ui['layer']}, {ui['read']}."]
        if "d" in ui:
            lines.append(f"Separation d = {ui['d']}, best-threshold accuracy {_pct(ui['acc'])}.")
        rows = [["A", p, _n(x)] for p, x in ui["a"]] + [["B", p, _n(x)] for p, x in ui["b"]]
        return lines + [""] + _table(["Group", "Prompt", "Score"], rows)
    if k == "wdiff":
        rows = [[r["name"], _n(r["rel"]), _n(r["cos"])] for r in ui["top"][:12]]
        return [f"{ui['changed']} of {ui['n_tensors']} tensors differ; overall relative change {_n(ui['rel_total'])}.",
                ""] + _table(["Tensor", "Relative change", "Cosine"], rows)
    if k == "fact":
        rows = [[r["prompt"], r["before"][0][0], r["after"][0][0]] for r in ui["rows"]]
        return [f"Edited `{ui['subject']}` → `{ui['target'].strip()}` at layer {ui['layer']}.", ""] + \
            _table(["Prompt", "Before", "After"], rows)
    if k == "lora":
        return [f"Applied adapter `{ui['adapter']}` (rank {', '.join(map(str, ui['r']))}, {ui['n_modules']} modules)."]
    if k == "lora_out":
        return [f"Extracted a rank-{ui['rank']} adapter `{ui['name']}` ({ui['n_modules']} modules, {ui['size_mb']} MB), "
                f"keeping {_pct(ui['kept'])} of the difference on average."]
    if k == "stack":
        return [f"Stacked {ui['layers']} layers ({ui['from_a']} from A, {ui['from_b']} from B), about {ui['params_m']}M parameters."]
    if k == "bake":
        return [f"Steering baked into the {ui['method']} at layer {ui['layer']}" + ("." if ui["exact"] else
                f", approximately ({_pct(ui['reach'])} of the vector).")]
    if k == "merge":
        return [f"Merged with {ui['method']} at t = {ui['t']}."]
    if k == "promptset":
        return [f"{ui['n']} prompts."]
    if k == "chat":
        return [f"Chat-formatted prompt, {ui['n_tokens']} tokens."]
    if k == "ask":
        return [f"{ui.get('model', '')} answered:", ""] + _quote(ui.get("text"))
    if k == "agent":
        return [f"The agent ({ui['llm']['model']}) answered:", ""] + _quote(ui.get("answer"), 3000)
    if k == "serve":
        return [f"Served as `{ui['id']}`."]
    if k == "inspect":
        return [f"`{ui['param']}` {'×'.join(map(str, ui['shape']))}: relative change {_pct(ui['rel_change'])}."]
    if k == "direction":
        return [f"Direction at layer {ui['layer']}, length {_n(ui['norm'])}."]
    if k == "push":
        return [f"Uploaded to {ui['url']}."]
    return [f"{k} result."]


def render(title: str, notes: str, results: list[dict]) -> str:
    lines = [f"# {title.strip() or 'Waits report'}", "",
             f"Made with [Waits](https://waits.build) on {time.strftime('%Y-%m-%d %H:%M')}.", ""]
    if notes.strip():
        lines += [notes.strip(), ""]
    shown = [r for r in results if r["ui"] is not None]
    missing = [r for r in results if r["ui"] is None]
    if not shown:
        lines.append("No results yet: run the workflow first.")
    for r in shown:
        lines += [f"## {r['title']}", ""]
        try:
            lines += section(r["ui"].get("kind", ""), r["ui"])
        except (KeyError, TypeError, ValueError):
            lines.append("(This result couldn't be summarized.)")
        lines.append("")
    if missing:
        lines += ["## Not included", "", "These nodes had no result yet: " + ", ".join(r["title"] for r in missing) + "."]
    return "\n".join(lines).rstrip() + "\n"
