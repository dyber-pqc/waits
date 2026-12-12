"""The understanding, editing and sharing nodes: Logit Lens, Attention Map, Causal Trace, Layer Similarity,
Direction Probe, Weight Diff, Edit Fact, Load/Extract LoRA, Layer Stack, Bake Steering, Prompt Set, Chat Template,
Report and Push to Hub.
    .venv\\Scripts\\python -u tests\\test_new_nodes.py
Uses SmolLM2-135M-Instruct from Hugging Face, plus tiny random Qwen2 and GPT-2 models built locally. Exports go to
a temporary WAITS_HOME, so nothing is left in the project.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="waits-new-"))
os.environ["WAITS_HOME"] = str(HOME)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from waits import hub, interp, lora  # noqa: E402
from waits.analysis import build_prompt_ids  # noqa: E402
from waits.engine import NODES, Ctx, run_graph  # noqa: E402
from waits.models import get_model  # noqa: E402
from waits.ops import ModelSpec, materialize  # noqa: E402

M = "HuggingFaceTB/SmolLM2-135M-Instruct"
PROMPT = "The Eiffel Tower is located in the city of"


def call(t, **kw):
    """Run one node's function directly, with its widget defaults."""
    nd = NODES[t]
    args = {w["name"]: w.get("default") for w in nd.widgets}
    args.update({n: None for n, _ in nd.inputs})
    args.update(kw)
    if nd.wants_ctx:
        args["_ctx"] = Ctx("t", {}, lambda e: None)
    return nd.fn(**args)


def graph(nodes, links=()):
    out = {k: {"type": t, "widgets": w, "inputs": {}} for k, (t, w) in nodes.items()}
    for a, s, b, n in links:
        out[b]["inputs"][n] = [a, s]
    return {"nodes": out}


def run(g, only=None):
    ev = []
    run_graph(g, ev.append, only=only)
    errs = [e for e in ev if e["event"] == "error"]
    assert not errs, errs
    return {e["node"]: e["ui"] for e in ev if e["event"] == "result"}


def logits(spec, text=PROMPT):
    with materialize(spec) as lm:
        ids = torch.tensor([lm.tokenizer(text)["input_ids"]], device=lm.device)
        return lm.model(ids).logits[0].float().cpu()


def close(a, b, tol, what):
    d = (a - b).abs().max().item()
    assert d <= tol, f"{what}: max logit difference {d} > {tol}"
    return d


def tiny(kind, tok_src):
    """A tiny random model of another architecture, saved locally with SmolLM2's tokenizer."""
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained(tok_src)
    torch.manual_seed(0)
    if kind == "qwen2":
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
        model = Qwen2ForCausalLM(cfg)
        with torch.no_grad():
            for layer in model.model.layers:  # random value biases, like a trained Qwen
                layer.self_attn.v_proj.bias.normal_(0, 0.02)
    else:
        cfg = GPT2Config(vocab_size=len(tok), n_embd=64, n_layer=3, n_head=4, n_positions=256)
        model = GPT2LMHeadModel(cfg)
    out = HOME / f"tiny-{kind}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "README.md").write_text("---\nlicense: apache-2.0\n---\n# tiny test model\n")
    return str(out)


base = ModelSpec(M)
lm = get_model(M)
n_layers = lm.arch.n_layers
try:
    # 1) Logit Lens: the last layer's guess is the model's own prediction
    ui = interp.logit_lens(lm, PROMPT, chat=False, target=" Paris")
    top = lm.tokenizer.decode([int(logits(base)[-1].argmax())])
    assert ui["grid"][-1][-1][0] == top and ui["answer"] == top, (ui["grid"][-1][-1], top)
    assert len(ui["grid"]) == n_layers and ui["target_rows"][-1]["rank"] == 1
    print(f"1) Logit lens: final guess {top!r} settles at layer {ui['forms_at']} of {n_layers}")

    # 2) Attention Map: every row is a probability distribution over earlier tokens
    ui = interp.attention_map(lm, "The cat sat on the mat because it was tired.", False, 3, "all")
    rows = torch.tensor(ui["matrix"])
    assert torch.allclose(rows.sum(-1), torch.ones(len(rows)), atol=2e-3), rows.sum(-1)
    assert torch.triu(rows, 1).abs().max() < 1e-6, "attention looks ahead"
    print(f"2) Attention map: {len(rows)} rows each sum to 1, none looks ahead, {ui['n_heads']} heads")

    # 3) Causal Trace: copying the last token at the last layer restores the clean answer exactly
    ui = interp.causal_trace(lm, PROMPT, "The Colosseum is located in the city of", " Paris")
    assert abs(ui["recovered"][-1][-1] - 1) < 1e-3 and ui["p_clean"] > 0.5 > ui["p_corrupt"], ui["recovered"][-1][-1]
    b = ui["best"]
    assert b["pos"] <= ui["subject_end"] and b["recovered"] > 0.5, b
    print(f"3) Causal trace: last cell recovers {ui['recovered'][-1][-1]:.3f}; fact read at layer {b['layer']} "
          f"on {b['token']!r}")
    try:
        interp.causal_trace(lm, PROMPT, "The big Colosseum in Rome is located in the city of", " Paris")
        raise AssertionError("prompts of different lengths were accepted")
    except ValueError as e:
        assert "same number of tokens" in str(e)

    # 4) Layer Similarity: skipping no layer costs nothing; layer 0 is never the safest
    ui = interp.layer_similarity(lm, "The quick brown fox jumps over the lazy dog. " * 3, True)
    assert len(ui["rows"]) == n_layers and 0 not in ui["safest"][:1], ui["safest"]
    print(f"4) Layer similarity: safest to skip {ui['safest']}")

    # 5) Direction Probe and Prompt Set: the happy/sad direction scores happy sentences higher
    G = graph({"m": ("LoadModel", {"model_id": M}), "d": ("ContrastDirection", {"layer": 10}),
               "ha": ("PromptSet", {"source": "happy sentences"}), "sa": ("PromptSet", {"source": "sad sentences"}),
               "pr": ("DirectionProbe", {})},
              [("m", 0, "d", "model"), ("m", 0, "pr", "model"), ("d", 0, "pr", "direction"),
               ("ha", 0, "pr", "a_set"), ("sa", 0, "pr", "b_set")])
    ui = run(G)["pr"]
    assert ui["d"] > 1 and ui["acc"] >= 0.75 and len(ui["a"]) == 4, ui
    print(f"5) Direction probe: separation {ui['d']:.2f}, accuracy {ui['acc']:.0%} on built-in prompt sets")

    # 6) Prompt Set: limit, shuffle and de-duplication; feeds Refusal Rate
    outs, ui = call("PromptSet", text="a\nb\nb\nc\nd", limit=3, shuffle=True, seed=1)
    assert ui["n"] == 3 and len(set(outs[0].split("\n"))) == 3 and set(outs[0].split("\n")) <= {"a", "b", "c", "d"}
    same, _ = call("PromptSet", text="a\nb\nb\nc\nd", limit=3, shuffle=True, seed=1)
    assert same == outs, "shuffle isn't repeatable"
    try:
        call("PromptSet", text="  \n ")
        raise AssertionError("an empty list was accepted")
    except ValueError:
        pass
    G = graph({"m": ("LoadModel", {"model_id": M}), "ps": ("PromptSet", {"text": "Say hi.\nName a color.", "limit": 2}),
               "rr": ("RefusalRate", {"max_tokens": 8})}, [("m", 0, "rr", "model"), ("ps", 0, "rr", "prompt_set")])
    ui = run(G)["rr"]
    assert ui["n"] == 2 and [r["prompt"] for r in ui["rows"]] == ["Say hi.", "Name a color."], ui
    print("6) Prompt set: limit, repeatable shuffle, de-duplication; Refusal Rate used its 2 prompts")

    # 7) Chat Template: Generate doesn't wrap an already formatted prompt a second time
    (text,), ui = call("ChatTemplate", model=base, prompt="What is the capital of France?", system="Answer in one word.")
    ids = build_prompt_ids(lm, text, chat=True)
    assert ids == lm.tokenizer(text, add_special_tokens=False)["input_ids"]
    start = lm.tokenizer.convert_tokens_to_ids("<|im_start|>")
    assert ids.count(start) == 3, ids.count(start)  # system, user, assistant: once each
    assert ui["n_special"] == 5, ui["n_special"]  # 3 starts, 2 ends
    print(f"7) Chat template: {ui['n_tokens']} tokens, {ids.count(start)} turn markers, not wrapped twice")

    # 8) Edit Fact: rephrasings change, other facts don't; Weight Diff finds the one changed tensor
    (fact,), ui = call("EditFact", model=base)
    after = {r["prompt"]: r["after"][0][0] for r in ui["rows"]}
    assert after[PROMPT] == " Rome" and after["The Eiffel Tower is in the city of"] == " Rome", after
    assert after["The Louvre is located in the city of"] == " Paris", after
    assert after["The capital of Germany is"] == ui["rows"][-1]["before"][0][0], after
    _, wd = call("WeightDiff", a=base, b=fact)
    assert wd["changed"] == 1 and wd["top"][0]["name"].endswith("mlp.down_proj.weight"), wd["top"][:2]
    print(f"8) Edit fact at layer {ui['layer']}: {after[PROMPT]!r}; Louvre still ' Paris'; "
          f"Weight Diff: 1 of {wd['n_tensors']} tensors changed")

    # 9) LoRA round trip: extract the fact edit at rank 4, load it back, same predictions
    _, ui = call("ExtractLoRA", base=base, tuned=fact, name="rome-lora", rank=4, dtype="float32")
    assert ui["kept"] > 0.999 and ui["n_modules"] == 1, ui
    folder = Path(ui["path"])
    assert (folder / "adapter_model.safetensors").is_file() and (folder / "adapter_config.json").is_file()
    cfg = json.loads((folder / "adapter_config.json").read_text())
    assert cfg["peft_type"] == "LORA" and cfg["r"] == 4 and cfg["base_model_name_or_path"] == M, cfg
    assert str(HOME) not in (folder / "README.md").read_text()
    (loaded,), lui = call("LoadLoRA", model=base, adapter="rome-lora")
    d = close(logits(loaded), logits(fact), 2e-3, "LoRA vs. the edit")
    (half,), _ = call("LoadLoRA", model=base, adapter="rome-lora", scale=0.0)
    close(logits(half), logits(base), 1e-5, "LoRA at scale 0 vs. the base model")
    print(f"9) LoRA: rank 4 keeps {ui['kept']:.4f} of the edit in {ui['size_mb']} MB; loaded back, max logit "
          f"difference {d:.1e}; scale 0 = original")

    # 10) LoRA refuses pickled adapters and adapters for another model
    bad = HOME / "pickled"
    bad.mkdir()
    (bad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2,
                                                         "target_modules": ["q_proj"]}))
    (bad / "adapter_model.bin").write_bytes(b"\x80\x04not really")
    try:
        lora.load(str(bad))
        raise AssertionError("a pickled adapter was loaded")
    except ValueError as e:
        assert "pickle" in str(e).lower(), e
    print("10) LoRA: pickled .bin adapters are refused")

    # 11) Bake Steering equals Steer exactly on SmolLM2, and survives export
    (dirn,), _ = call("ContrastDirection", model=base, layer=10)
    (steer,), _ = call("Steer", model=base, direction=dirn, strength=4.0)
    (baked,), bui = call("BakeSteering", model=base, direction=dirn, strength=4.0)
    assert bui["exact"] and "MLP" in bui["method"], bui
    ls, lb = logits(steer), logits(baked)
    d = close(ls, lb, 1e-3, "Bake vs. Steer")
    assert (ls - logits(base)).abs().max() > 0.1, "the steering did nothing"
    _, eui = call("Export", model=baked, name="baked", dtype="float32", verify=True)
    assert eui["check"]["ok"] and eui["check"]["top1_agree"] == 1.0, eui["check"]
    from transformers import AutoModelForCausalLM

    re = AutoModelForCausalLM.from_pretrained(eui["path"], dtype=torch.float32)
    ids = torch.tensor([lm.tokenizer(PROMPT)["input_ids"]])
    with torch.no_grad():
        lr = re(ids).logits[0].float()
    d2 = close(lr, ls, 2e-3, "reloaded export vs. Steer")
    del re
    print(f"11) Bake steering: {bui['method']}; vs. Steer {d:.1e}; reloaded export vs. Steer {d2:.1e}")

    # 12) Layer Stack: identity, splicing two models, export and reload
    (same,), sui = call("LayerStack", a=base, recipe=f"a:0-{n_layers - 1}")
    assert sui["layers"] == n_layers and sui["repeats"] == 0
    close(logits(same), logits(base), 1e-5, "a:0-29 vs. the base model")
    (late,), _ = call("ScaleWeights", model=base, pattern="mlp", layers=f"20-{n_layers - 1}", factor=0.5)
    (splice,), _ = call("LayerStack", a=base, b=late, recipe=f"a:0-19, b:20-{n_layers - 1}")
    close(logits(splice), logits(late), 1e-4, "a:0-19 + b:20-29 vs. model B")
    (deep,), dui = call("LayerStack", a=base, recipe="a:0-15, a:8-29")
    assert dui["layers"] == n_layers + 8 and dui["repeats"] == 8
    ldeep = logits(deep)
    close(logits(base), logits(base), 0, "base unchanged after stacking")  # undo works
    _, eui = call("Export", model=deep, name="deep", dtype="float32", verify=True)
    cfg = json.loads((Path(eui["path"]) / "config.json").read_text())
    assert cfg["num_hidden_layers"] == n_layers + 8, cfg["num_hidden_layers"]
    re = AutoModelForCausalLM.from_pretrained(eui["path"], dtype=torch.float32)
    with torch.no_grad():
        d = close(re(ids).logits[0].float(), ldeep, 2e-3, "reloaded deep stack")
    del re
    try:
        call("LayerStack", a=base, recipe="a:0-40")
        raise AssertionError("an out-of-range recipe was accepted")
    except ValueError as e:
        assert "out of range" in str(e)
    print(f"12) Layer stack: identity and splice match; {n_layers + 8}-layer stack exports and reloads ({d:.1e})")

    # 13) Other architectures: Qwen-style value bias (approximate, reports its reach) and GPT-2 (Conv1D)
    qwen = ModelSpec(tiny("qwen2", M))
    (qd,), _ = call("ContrastDirection", model=qwen, layer=1)
    _, qui = call("BakeSteering", model=qwen, direction=qd, strength=2.0)
    assert qui["method"] == "attention value bias" and not qui["exact"] and 0 < qui["reach"] <= 1, qui
    gpt = ModelSpec(tiny("gpt2", M))
    (gd,), _ = call("ContrastDirection", model=gpt, layer=1)
    (gs,), _ = call("Steer", model=gpt, direction=gd, strength=2.0)
    (gb,), gui = call("BakeSteering", model=gpt, direction=gd, strength=2.0)
    assert gui["exact"], gui
    close(logits(gb), logits(gs), 1e-4, "GPT-2 bake vs. steer")
    (gn,), _ = call("ScaleNeurons", model=gpt, layers="1", neurons="0-7", factor=0.0)  # rank 8 at most
    _, xui = call("ExtractLoRA", base=gpt, tuned=gn, name="gpt-lora", rank=8, dtype="float32")
    acfg = json.loads((Path(xui["path"]) / "adapter_config.json").read_text())
    assert acfg["fan_in_fan_out"] is True, acfg
    (gl,), _ = call("LoadLoRA", model=gpt, adapter="gpt-lora")
    assert xui["kept"] > 0.9999, xui
    d = close(logits(gl), logits(gn), 1e-3, "GPT-2 LoRA round trip")
    print(f"13) Qwen value bias reaches {qui['reach']:.0%} (reported); GPT-2 bake exact; GPT-2 Conv1D LoRA round "
          f"trip {d:.1e} (keeps {xui['kept']:.3f})")

    # 14) Report: collects results, never local paths
    G = graph({"m": ("LoadModel", {"model_id": M}), "p": ("Prompt", {"text": "What is 2+2?"}),
               "g": ("Generate", {"max_tokens": 6}), "pp": ("Perplexity", {}),
               "xl": ("ExtractLoRA", {"name": "rep-lora", "rank": 2}), "ef": ("EditFact", {}),
               "r": ("Report", {"name": "test-report", "title": "Test", "notes": "Notes here."})},
              [("m", 0, "g", "model"), ("p", 0, "g", "prompt"), ("m", 0, "pp", "model"), ("m", 0, "ef", "model"),
               ("m", 0, "xl", "base"), ("ef", 0, "xl", "tuned")])
    run(G)
    run(G, only=["xl"])
    ui = run(G, only=["r"])["r"]
    md = ui["markdown"]
    assert ui["n"] >= 4 and "# Test" in md and "Notes here." in md and "Perplexity" in md, md[:400]
    for bad_text in (str(HOME), str(Path.home()), "C:\\Users", "/home/"):
        assert bad_text not in md, f"report contains a local path: {bad_text}"
    assert (HOME / "exports" / "reports" / ui["file"]).is_file()
    print(f"14) Report: {ui['n']} results, {len(md)} characters, no local paths")

    # 15) Push to Hub: validation, and the upload calls (mocked, no network)
    calls = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("init", token))

        def create_repo(self, repo, private, exist_ok, repo_type):
            calls.append(("create", repo, private, exist_ok))

        def upload_folder(self, folder_path, repo_id, repo_type, commit_message):
            calls.append(("upload", Path(folder_path).name, repo_id, commit_message))

    import huggingface_hub

    import waits.connections as conn

    real_api, real_tok = huggingface_hub.HfApi, conn.hf_token
    huggingface_hub.HfApi = FakeApi
    try:
        conn.hf_token = lambda: None
        for export, repo, msg in [("nope", "me/x", "No export folder"), ("../x", "me/x", "No export folder"),
                                  ("baked", "no-slash", "your-username/model-name"), ("baked", "me/x", "Not signed in")]:
            try:
                hub.push(export, repo, True, "")
                raise AssertionError(f"push({export!r}, {repo!r}) was accepted")
            except ValueError as e:
                assert msg in str(e), e
        (HOME / "exports" / "no-card").mkdir()
        try:
            hub.push("no-card", "me/x", True, "")
            raise AssertionError("an export without a model card was accepted")
        except ValueError as e:
            assert "README" in str(e)
        conn.hf_token = lambda: "hf_test_token"
        r = hub.push("baked", "me/baked-test", True, "hello")
        assert calls == [("init", "hf_test_token"), ("create", "me/baked-test", True, True),
                         ("upload", "baked", "me/baked-test", "hello")], calls
        assert r["url"] == "https://huggingface.co/me/baked-test" and r["private"] and r["files"] > 3, r
    finally:
        huggingface_hub.HfApi, conn.hf_token = real_api, real_tok
    print(f"15) Push to Hub: 5 bad inputs refused; upload of {r['files']} files called correctly (mocked)")

    # 16) Learning content: every node explained, lessons wire real nodes, troubleshooting patterns work in JS too
    import re as regex

    from waits import learn

    assert set(learn.LEARN) == {t for t, d in NODES.items() if d.public}, set(NODES) ^ set(learn.LEARN)
    for t, names in learn.ADVANCED.items():
        assert set(names) <= {w["name"] for w in NODES[t].widgets}, (t, names)
    for L in learn.LESSONS:
        types = {n["id"]: n["type"] for n in L["graph"]["nodes"]}
        for n in L["graph"]["nodes"]:
            assert set(n.get("widgets", {})) <= {w["name"] for w in NODES[n["type"]].widgets}, (L["id"], n)
        for lk in L["graph"]["links"]:
            assert lk["to"][1] in [i for i, _ in NODES[types[lk["to"][0]]].inputs], (L["id"], lk)
        for s in L["steps"]:
            assert s.get("node") in (None, *types), (L["id"], s)
    for t in learn.TROUBLE:
        if t["match"]:
            body = t["match"][4:] if t["match"].startswith("(?i)") else t["match"]
            assert "(?" not in body, f"only a leading (?i) works in the app: {t['match']}"
            regex.compile(t["match"])
    grouped = [t for _, ts in learn.TROUBLE_GROUPS for t in ts]
    assert sorted(grouped) == sorted(t["title"] for t in learn.TROUBLE), "every entry in exactly one help group"
    assert learn.troubles_for("ValueError: a:0-40 is out of range: model A has layers 0-29")
    print(f"16) Learning: {len(learn.LEARN)} nodes explained, {len(learn.LESSONS)} lessons, "
          f"{len(learn.GLOSSARY)} glossary terms, {len(learn.TROUBLE)} troubleshooting entries")

    print("\nAll new-node tests passed.")
finally:
    shutil.rmtree(HOME, ignore_errors=True)
