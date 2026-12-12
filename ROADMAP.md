# Waits roadmap

Where Waits is going next, in order. Each item is a GitHub issue under a milestone, so you can follow it, comment on it,
or pick it up: see [milestones](https://github.com/dyber-pqc/waits/milestones) and
[open issues](https://github.com/dyber-pqc/waits/issues).

The order can change. Something that's broken for people who use Waits today comes before anything new, and
security fixes come before both. To suggest something, [open an issue](https://github.com/dyber-pqc/waits/issues/new)
that says what you were trying to do and where Waits got in the way.

## 0.5.1: tighten what shipped

Small fixes and gaps found while building and measuring 0.5.0.

- **Stop showing internal error details.** Two error paths in `waits/server.py` can return a Python stack trace to
  the page, and one model path in `waits/models.py` is built from user input without a check that it stays inside
  the models folder. Found by code scanning; fix them before anything else.
- **Pin the build's dependencies.** Some GitHub Actions steps and the Dockerfile install tools by name rather than
  by a fixed version or hash. Pinning them keeps a release build from changing under us.
- **Recipes that don't carry over between models.** On SmolLM2 360M, "Add a restriction" and "Restrict one topic"
  produced no extra refusals: their settings were scaled from Qwen2.5 by depth and not retuned (see the
  [Results page](https://waits.build/results/)). Retune them per model, and have the app say when a recipe hasn't
  been checked on the model you loaded.
- **Test the Report node's efficiency summary.** Answer tokens, tokens per second and energy per answer aren't
  covered by a test yet.
- **Make lesson 3's mood steering easy to see.** On the small lesson model the effect is real but subtle, which
  is the wrong first impression for a beginner. Use a larger model, or settings that show a clear change.
- **An interface size setting.** Zooming now only zooms the graph (page zoom used to hide the controls), so people
  who want larger text and buttons need a setting for it.
- **Keep the website and benchmarks in version control.** The waits.build source and the benchmark harness behind
  the Results page only exist on one machine, so neither can be rebuilt anywhere else.

## 0.6: bigger models

Waits runs on the CPU only, which keeps it to small models. That's also why some effects are faint.

- **GPU builds.** CUDA builds for Windows and Linux as a separate download. The CPU build stays the default.
- **A memory check before a model loads.** Estimate what a model needs, compare it with what the computer has,
  and say so clearly instead of failing partway through a load.
- **Saved workflows as files.** Workflows saved in the app live in the app window's own storage. Keep them as
  `.json` files in the Waits data folder instead, so they survive a reinstall, can be backed up, and can be
  shared by copying a file.

## 0.7: reach and trust

- **A signed Windows installer.** The app isn't code-signed, so Windows SmartScreen warns the first time it runs.
- **A macOS build.** The release has Windows and Linux downloads only. Apple silicon, using its GPU through
  PyTorch's MPS backend.

## Later: look deeper

- **Sparse autoencoder (SAE) features.** Load published SAEs (Neuronpedia-compatible) and show which features fire
  on a prompt, next to the logit lens, attention, tracing and probe views. Steer or ablate a feature like a
  direction.

## Done recently

- **0.5.0:** fourteen new nodes (logit lens, attention map, causal trace, layer similarity, direction probe,
  weight diff, LoRA load and extract, fact editing, layer stacking, bake steering, prompt sets, chat templates,
  reports, push to Hugging Face Hub), Beginner mode, six guided lessons, a glossary and a
  [troubleshooting guide](docs/TROUBLESHOOTING.md).
- **On main, after 0.5.0:** right-click a workflow tab (or a saved workflow) to rename, save, save a copy,
  duplicate, download or close it, and double-click a tab to rename it in place. Zooming with Ctrl+wheel, a
  touchpad pinch or Ctrl +/- now zooms the graph only and no longer magnifies the whole window.
