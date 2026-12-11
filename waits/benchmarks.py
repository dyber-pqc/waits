"""Standard benchmarks (MMLU, HellaSwag, ARC) fetched from the Hugging Face dataset
rows API as JSON (no `datasets`/pyarrow needed) and cached on disk.

Formats follow lm-evaluation-harness zero-shot conventions:
  * MMLU: question + lettered options, score " A".." D" (acc).
  * HellaSwag: activity label + context, score each ending (acc and length-normalized acc_norm).
  * ARC: "Question: ...\\nAnswer:", score each option text (acc and acc_norm).
"""
from __future__ import annotations

import json
import math
import random
import re
import urllib.parse
import urllib.request

from .paths import CACHE_DIR

API = "https://datasets-server.huggingface.co/rows"
PAGE = 100

BENCHMARKS = {
    "mmlu": {"dataset": "cais/mmlu", "config": "all", "split": "test", "norm": False,
             "title": "MMLU", "desc": "57 academic subjects, 4 lettered options"},
    "hellaswag": {"dataset": "Rowan/hellaswag", "config": "default", "split": "validation", "norm": True,
                  "title": "HellaSwag", "desc": "pick the sensible continuation of an everyday scene"},
    "arc_easy": {"dataset": "allenai/ai2_arc", "config": "ARC-Easy", "split": "test", "norm": True,
                 "title": "ARC-Easy", "desc": "grade-school science questions"},
    "arc_challenge": {"dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test", "norm": True,
                      "title": "ARC-Challenge", "desc": "harder grade-school science questions"},
}

MMLU_SUBJECTS = """abstract_algebra anatomy astronomy business_ethics clinical_knowledge college_biology
college_chemistry college_computer_science college_mathematics college_medicine college_physics computer_security
conceptual_physics econometrics electrical_engineering elementary_mathematics formal_logic global_facts
high_school_biology high_school_chemistry high_school_computer_science high_school_european_history
high_school_geography high_school_government_and_politics high_school_macroeconomics high_school_mathematics
high_school_microeconomics high_school_physics high_school_psychology high_school_statistics high_school_us_history
high_school_world_history human_aging human_sexuality international_law jurisprudence logical_fallacies
machine_learning management marketing medical_genetics miscellaneous moral_disputes moral_scenarios nutrition
philosophy prehistory professional_accounting professional_law professional_medicine professional_psychology
public_relations security_studies sociology us_foreign_policy virology world_religions""".split()


def _fetch_page(dataset: str, config: str, split: str, offset: int) -> dict:
    cdir = CACHE_DIR / "benchmarks"
    cdir.mkdir(parents=True, exist_ok=True)
    f = cdir / f"{dataset.replace('/', '__')}__{config}__{split}__{offset}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": PAGE})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "waits-desktop"})
    try:
        # Bandit B310 reviewed: a fixed https URL of the Hugging Face datasets API
        with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Couldn't download {dataset} ({config}) from Hugging Face: {e}") from e
    out = {"total": data["num_rows_total"], "rows": [x["row"] for x in data["rows"]]}
    f.write_text(json.dumps(out), encoding="utf-8")
    return out


def sample_rows(bench: str, subject: str, n: int, seed: int, progress=None) -> list[dict]:
    b = BENCHMARKS[bench]
    config = b["config"]
    if bench == "mmlu" and subject.strip() not in ("", "all"):
        if subject.strip() not in MMLU_SUBJECTS:
            raise ValueError(f"Unknown MMLU subject {subject!r}")
        config = subject.strip()
    first = _fetch_page(b["dataset"], config, b["split"], 0)
    total = first["total"]
    n_pages = math.ceil(total / PAGE)
    rng = random.Random(seed)
    # spread the sample over several pages (MMLU 'all' is sorted by subject)
    want = n_pages if n >= total else min(n_pages, max(1, math.ceil(n / 10)))
    pages = sorted(rng.sample(range(n_pages), want))
    pool = []
    for i, p in enumerate(pages):
        if progress:
            progress(i, len(pages), f"downloading {b['title']}")
        pool += first["rows"] if p == 0 else _fetch_page(b["dataset"], config, b["split"], p * PAGE)["rows"]
    return rng.sample(pool, min(n, len(pool)))


def _hs_clean(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def to_items(bench: str, rows: list[dict]):
    """-> (items, metas). items: [(prompt, choices with the correct one first)]; metas: display info."""
    items, metas = [], []
    for r in rows:
        if bench == "mmlu":
            letters = ["A", "B", "C", "D"]
            subj = r["subject"].replace("_", " ")
            opts = "\n".join(f"{L}. {c}" for L, c in zip(letters, r["choices"]))
            prompt = f"The following is a multiple choice question about {subj}.\n\n{r['question'].strip()}\n{opts}\nAnswer:"
            ans = int(r["answer"])
            texts, cont = r["choices"], [f" {L}" for L in letters]
            q = f"[{subj}] {r['question'].strip()}"
        elif bench == "hellaswag":
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            prompt = _hs_clean(r["activity_label"] + ": " + ctx)
            ans = int(r["label"])
            texts = [_hs_clean(e) for e in r["endings"]]
            cont = [" " + t for t in texts]
            q = prompt
        else:  # arc
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            prompt = f"Question: {r['question'].strip()}\nAnswer:"
            ans = labels.index(r["answerKey"])
            cont = [" " + t for t in texts]
            q = r["question"].strip()
        order = [ans] + [i for i in range(len(cont)) if i != ans]
        items.append((prompt, [cont[i] for i in order]))
        metas.append({"q": q, "show": [texts[i] for i in order]})
    return items, metas


def load_benchmark(bench: str, n: int, subject: str = "all", seed: int = 0, progress=None):
    return to_items(bench, sample_rows(bench, subject, n, seed, progress))
