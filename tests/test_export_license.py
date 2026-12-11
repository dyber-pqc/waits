"""Exports carry their source model's license: files, README model card, Modelfile, notes and warnings.
    .venv\\Scripts\\python -u tests\\test_export_license.py
Uses SmolLM2-135M (Apache-2.0) from Hugging Face, plus local folders for a Llama-licensed model and an unlicensed one.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waits import licenses  # noqa: E402
from waits.export import export_model  # noqa: E402
from waits.ops import ModelSpec  # noqa: E402

SMOL, SMOL_I = "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"
tmp = Path(tempfile.mkdtemp(prefix="waits-lic-"))


def card(text):
    return licenses._card_fields(text)


try:
    # 1) a Hugging Face model: its card's license
    t = licenses.model_terms(SMOL)
    assert t["error"] is None and t["license"] == "apache-2.0", t
    print("1) SmolLM2 card license:", t["license"], "| files:", list(t["files"]) or "none in the repo")

    # 2) a local Llama-licensed folder: files copied to the top, README names it, the naming note appears
    llama = tmp / "llama-src"
    llama.mkdir()
    (llama / "README.md").write_text("---\nlicense: llama3.2\nlicense_link: https://example.test/l\n---\n# x\n")
    (llama / "LICENSE.txt").write_text("LLAMA 3.2 COMMUNITY LICENSE AGREEMENT ...")
    (llama / "USE_POLICY.md").write_text("Acceptable Use Policy ...")
    out = tmp / "out1"
    out.mkdir()
    s = licenses.write(out, ModelSpec(str(llama)), [{"op": "scale", "pattern": "mlp"}], "my-edit")
    assert sorted(s["license_files"]) == ["LICENSE.txt", "USE_POLICY.md"], s
    meta = card((out / "README.md").read_text(encoding="utf-8"))
    assert meta["license"] == "llama3.2" and meta["license_link"] == "https://example.test/l", meta
    assert "base_model" not in meta  # a local folder isn't a hub id
    assert any('"Llama"' in n for n in s["license_notes"]), s["license_notes"]
    mf = licenses.modelfile("FROM .\n", s["modelfile_license"])
    assert mf.startswith("FROM .\nLICENSE \"\"\"") and "LLAMA 3.2" in mf and "Acceptable Use" in mf
    print("2) Llama-licensed source: files", s["license_files"], "| card license", meta["license"], "| naming note")

    # 3) a folder with no license: a warning, the card says other/unknown
    bare = tmp / "bare-src"
    bare.mkdir()
    (bare / "config.json").write_text("{}")
    out = tmp / "out2"
    out.mkdir()
    s = licenses.write(out, ModelSpec(str(bare)), [], "bare")
    assert s["warnings"] and "doesn't state a license" in s["warnings"][0], s
    assert card((out / "README.md").read_text(encoding="utf-8"))["license"] == "other"
    print("3) unlicensed source:", s["warnings"][0][:70], "...")

    # 4) a merge: every source is listed, files under licenses/<model>/, base_model lists both hub ids
    merged = ModelSpec(SMOL).with_op(op="merge", method="linear", other=ModelSpec(str(llama)).to_obj(),
                                     base_model=ModelSpec(SMOL_I).to_obj())
    assert licenses.source_models(merged) == [SMOL, str(llama), SMOL_I]
    out = tmp / "out3"
    out.mkdir()
    s = licenses.write(out, merged, merged.describe(), "merged")
    meta = card((out / "README.md").read_text(encoding="utf-8"))
    assert meta["license"] == "other" and "llama3.2" in meta["license_name"] and "apache-2.0" in meta["license_name"]
    assert meta["base_model"] == [SMOL, SMOL_I] and meta["base_model_relation"] == "merge", meta
    assert sorted(s["license_files"]) == sorted([  # each source's own files, Apache text where a repo has none
        f"licenses/{SMOL.replace('/', '__')}/LICENSE", "licenses/llama-src/LICENSE.txt",
        "licenses/llama-src/USE_POLICY.md", f"licenses/{SMOL_I.replace('/', '__')}/LICENSE"]), s["license_files"]
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert str(tmp) not in readme and "local folder llama-src" in readme  # no private paths in shared files
    print("4) merge:", meta["license_name"])

    # 5) a real export of SmolLM2: README card with apache-2.0, base_model, and the result reports it
    events = []
    r = export_model(ModelSpec(SMOL).with_op(op="scale", pattern="mlp.down_proj", layers="0", factor=0.9),
                     "waits-license-test", "float32", False, "off", lambda *a: events.append(a))
    out = Path(r["path"])
    meta = card((out / "README.md").read_text(encoding="utf-8"))
    assert meta["license"] == "apache-2.0" and meta["base_model"] == SMOL, meta
    assert r["licenses"] == [{"model": SMOL, "license": "apache-2.0", "link": None}], r["licenses"]
    edit = json.loads((out / "waits_edit.json").read_text())
    assert edit["licenses"][0]["license"] == "apache-2.0"
    assert "README.md" in r["files"] and "LICENSE" in r["files"], r["files"]  # Apache-2.0 text added
    assert "Apache License" in (out / "LICENSE").read_text(encoding="utf-8")
    mf = (out / "Modelfile").read_text(encoding="utf-8")
    assert mf.startswith("FROM .\nLICENSE \"\"\"") and "Apache License" in mf
    print("5) export:", r["files"], "| license", r["licenses"][0]["license"], "| warnings", r["warnings"])
    shutil.rmtree(out)

    # 6) re-editing an export keeps the license chain: the export folder is itself a licensed source
    out1 = tmp / "out1"
    t = licenses.model_terms(str(out1))
    assert t["license"] == "llama3.2" and "LICENSE.txt" in t["files"], t
    print("6) an export used as a source still carries llama3.2 and its files")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("\nEXPORT LICENSE OK")
