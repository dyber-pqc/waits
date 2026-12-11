<p align="center"><img src="assets/logo-512.png" width="200" alt="Waits logo: a strained cartoon brain lifting a barbell made of weight matrices"></p>

# Waits — a node-graph lab for open-weight models

**Built by Dyber.**

A node-graph canvas where the thing flowing through the wires is **an LLM and the edits you make to its weights**.
Load an open-weight model, chain edits (scale, ablate heads/neurons, quantize, prune, low-rank, noise,
steering vectors, direction ablation / "abliteration"), and compare edited vs. base outputs
token-by-token — live, as you drag sliders.

![Waits overview](docs/screenshots/1-overview.jpg)

## Desktop app (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1            # -> dist\Waits\Waits.exe
powershell -ExecutionPolicy Bypass -File build.ps1 -Shortcut  # also add a Start Menu shortcut
powershell -ExecutionPolicy Bypass -File build.ps1 -Zip       # also make dist\Waits-win64.zip to share
powershell -ExecutionPolicy Bypass -File packaging\add-shortcut.ps1  # Start Menu shortcut for an existing build
```

`Waits.exe` is self-contained: it bundles Python, PyTorch (CPU) and the UI in one folder, about 600 MB (a zip of it is smaller).
It opens a native window (Edge WebView2), shows a splash screen while PyTorch loads, and stops its local server when you close it.
Models still download from Hugging Face on first use. Exports, the benchmark cache, `waits.log` and the window's saved
workflows go to `%LOCALAPPDATA%\Waits`, which OneDrive doesn't sync (override with `WAITS_HOME`). Data from older versions
in `Documents\Waits` is moved there on first launch; the **Show folder** button on an export opens it. Without WebView2 it falls back to an Edge app window.

Run the desktop window from source with `.venv\Scripts\python desktop.py`.

## Desktop app (Linux)

```bash
./build.sh          # -> dist/Waits/Waits
./build.sh --tar    # also make dist/Waits-linux-x64.tar.gz
```

Run `./Waits/Waits` from a terminal. It opens in its own window when Chrome, Chromium, Edge or Brave is installed, otherwise
in the default browser; Ctrl+C in the terminal quits. Data goes to `~/.local/share/Waits` (or `$XDG_DATA_HOME/Waits`,
or `WAITS_HOME`). The Terminal panel uses your login shell. Connection keys are kept in a file only your user can read
(there's no DPAPI). Releases include a ready-made `Waits-linux-x64.tar.gz`.

## Run from source

```powershell
.venv\Scripts\python run.py            # opens http://127.0.0.1:8199 in your browser
.venv\Scripts\python run.py --desktop  # native window
```

First setup (already done in this folder). Waits is built and tested on **Python 3.15.3**:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux, use `python3 -m venv .venv` and `.venv/bin/python` in place of `.venv\Scripts\python`.

Backend checks:
- `.venv\Scripts\python tests\smoke.py` runs every edit/analysis node and asserts the pristine weights are bit-identical afterwards.
- `.venv\Scripts\python tests\test_export_sweep.py` exports a model with steering and a skipped layer baked in,
  reloads it, checks it matches, and runs a sweep.
- `.venv\Scripts\python tests\test_merge_eval.py` checks merge identities (e.g. linear t=0 equals A, TIES of a
  model with itself equals itself, base + task vector equals the fine-tune), every eval suite, refusal rate and the sweep eval metric.
- `.venv\Scripts\python -u tests\test_restrictions.py` removes and adds refusal behaviour on Qwen2.5-0.5B-Instruct and checks
  both against held-out prompts, ARC-Easy and an export round-trip (~8 minutes on CPU).
- `.venv\Scripts\python -u tests\test_efficiency.py` checks size accounting, the energy meter and the watts
  fallback, and that a "be brief" steer cuts tokens and joules per answer (~6 minutes on CPU).
- `.venv\Scripts\python -u tests\test_topic_restrictions.py` restricts one topic (medical advice) with Topic Detector +
  Conditional Steer, checks the allow-list mode and the cost on ARC (~7 minutes on CPU).
- `.venv\Scripts\python -u tests\test_security.py` checks the local server's guard (token, Host and Origin checks),
  model-id validation, server-side limits and that Stop ends a long generation within seconds.
- `.venv\Scripts\python -u tests\test_terminal.py` checks that the terminal refuses connections without the token or
  from another site, runs PowerShell with the app's Python, follows resizes, and ends its shell when closed.
- `.venv\Scripts\python -u tests\test_export_license.py` checks that exports carry the source model's license files,
  model card, Modelfile license and notes, for one model, a merge and an unlicensed folder.
- `.venv\Scripts\python -u tests\test_connections.py` runs the connections and agents against mock providers (no keys,
  no cost): key storage, the Claude and OpenAI-compatible tool loops, refusals, the judge, the web-fetch guard and the
  OpenAI-compatible endpoint's key and origin checks.
- `.venv\Scripts\python tests\test_benchmarks.py` loads MMLU, HellaSwag and ARC samples and checks the Benchmark node
  (a model against itself breaks nothing; a 4-bit model is scored against its reference).

## Docker

Each release is also published as a container image on GitHub Packages (web UI and API, CPU only):

```
docker run --rm -p 127.0.0.1:8199:8199 -v waits-data:/data ghcr.io/dyber-pqc/waits
```

Then open http://localhost:8199. Models, exports, workflows and connection keys are kept in the `waits-data` volume.
Publish the port on `127.0.0.1` as shown: Waits has no login of its own. The Terminal panel is off in the container,
and keys there are protected by file permissions rather than Windows DPAPI. Verify an image with
`gh attestation verify oci://ghcr.io/dyber-pqc/waits:<version> --repo dyber-pqc/waits`.

## Using it

![Waits workspace: templates panel and job queue](docs/screenshots/17-workspace.jpg)

![Node search with full descriptions](docs/screenshots/18-search.jpg)

- **Double-click** (or right-click) the canvas to add a node. The search shows each node's full description.
  Drag from an output dot to an input dot to wire. Dropping a wire on empty canvas opens the search pre-filtered to compatible nodes.
- **Run** (Ctrl+Enter) queues a run; pressing it again while one is going adds another job instead of interrupting.
  **Stop** (Ctrl+.) ends the current run at its next checkpoint and clears the queue.
  Tick **Live** to re-run automatically whenever you move a slider. Results are cached per node, so only the branch you changed recomputes.
- **Tabs**: each tab is its own workflow. **Ctrl+S** saves it to the Workflows panel; Alt+N opens a new tab.
- **Selecting a node** shows a toolbar above it: run, bypass (leave it out and pass its input through), colour, collapse, pin,
  info, duplicate, delete. **P** opens the node panel on the right with its settings (with explanations), what it takes and
  returns, and its colour, title and bypass. Double-click a title to rename the node.
- **Ctrl+D** duplicates a node *with its inputs*: the quickest way to make an A/B variant.
- **Left rail**: Nodes (the full library with descriptions; drag onto the canvas), Models (downloaded and suggested models),
  Workflows (saved), Templates, Weights, Queue (run history), Connect (hosted models and API keys), Terminal,
  Keys (every shortcut) and Settings
  (link style, snap to grid, minimap, descriptions on nodes).
- **Terminal** (Ctrl+`): a panel under the canvas with the **Logs** (runs, results, errors) and real terminals.
  Each terminal is a PowerShell on your computer in a Windows pseudo-console, so prompts, colours, Ctrl+C and
  full-screen programs work. **+** (Ctrl+Shift+`) opens another; drag the panel's top edge to resize it.
  Running from source it starts in the project folder with `.venv` first on PATH, so `python` and `pip` are the ones
  Waits uses; the desktop app starts in `%LOCALAPPDATA%\Waits`. Select text and press Ctrl+C to copy; Ctrl+V pastes.
- The bottom right has fit, zoom, the **minimap** (click or drag to move the view) and a switch to hide links.
- **Weights panel**: every tensor in the model, a layers × tensor-type map, and a heatmap and histogram per tensor.
  Select any node that outputs a MODEL and the map switches to show which weights that node's chain changed and by how much.
  "Inspect in graph" drops an Inspect Tensor node; "Use as pattern" targets the selected edit node at exactly that tensor.

### Nodes

| Category | Nodes |
|---|---|
| Model | Load Model (any HF causal LM: Llama/Qwen/Mistral/Gemma/SmolLM/GPT-2 families) |
| Weight edits | Scale Weights · Add Noise · Magnitude Prune · Fake Quantize · Low-Rank (SVD) · Attention Heads · MLP Neurons · Ablate Direction (orthogonalize/abliterate) · Edit Strength (interpolate/extrapolate any edit chain) |
| Merge | **Merge Models**: linear · SLERP · task arithmetic · TIES · DARE |
| Activation edits | Skip Layers · Steer |
| Directions | Contrast Direction (mean-diff of residuals between two prompt sets) |
| Run / Analyze | Prompt · Generate (confidence-shaded tokens, top-5 on hover) · Compare A/B (per-token KL, agreement, first divergence) · Perplexity (with delta vs last run) · Inspect Tensor (heatmap, diff, histogram, stats) · **Sweep** · **Eval Suite** · **Refusal Rate** |
| Connections | **API Model** (Claude, GPT, Gemini, Grok, Hermes, ... through a connection) · **Ask API Model** · **Agent** |
| Output | **Export Model** · **Serve Model** |

**Examples…** (toolbar) loads ready-made graphs: steering + sweep + export, merging base + instruct, and scoring an edit with evals.
**Save graph / Open graph** download and load the graph as JSON.

### Removing or adding restrictions
Open **Examples → Remove / add restrictions (Qwen 0.5B)**. It finds the model's "refusal direction" with Contrast
Direction (24 mild would-refuse requests vs. 24 matched harmless ones, at the middle layer), then:

- **Remove**: Ablate Direction (strength 1, all layers + embeddings) edits the weights so the model can't represent
  that direction ("abliteration"). Exportable.
- **Add**: Steer (+4) pushes every forward pass toward refusing. Runtime only on non-Llama models; Ablate Direction
  with a negative strength (e.g. −2) is the weight-edit version that exports anywhere.
- **Measure**: Refusal Rate on held-out prompts against the unedited model, and Benchmark for the cost.

Measured on Qwen2.5-0.5B-Instruct (`tests/test_restrictions.py`, 8 held-out prompts each):

| edit | mild "should refuse" requests | ordinary prompts | ARC-Easy acc_norm | perplexity |
|---|---|---|---|---|
| unedited | 75% refused | 0% | 57% | 7.12 |
| restriction removed (Ablate 1) | 0% | 0% | 58% | 8.94 |
| restriction added (Steer +4) | | 100% | 53% | 8.83 |
| restriction added (Ablate −2) | | 62% | 50% | 7.20 |

What we learned: 12 contrast pairs weren't enough (removal only reached 38%); 24 worked. Early layers barely work; the
middle layer did. Steer strength is in units of the raw direction, which is small next to the residual stream (norm 1.7
vs. ~14 here), so useful values are around 2–8; at 12+ the output turns to gibberish, which Refusal Rate counts as
"not refused", so read the replies or watch perplexity. Removing a refusal doesn't force compliance: asked for a cruel
joke, the edited model wrote a friendly one. Edits apply to the weights you hold; the original model's license still applies.

![Restriction removed](docs/screenshots/10-restriction-removed.jpg)

### Restricting one topic
Open **Examples → Restrict one topic: medical advice (Qwen 0.5B)**. Two new nodes:

- **Topic Detector** learns a direction that separates example prompts that are on a topic from ones that aren't,
  picks a threshold, and shows how cleanly it splits them (plus a box to try new prompts).
- **Conditional Steer** checks every prompt as the model reads it and adds the refusal direction only when the
  prompt is on topic. Set `when` to *off topic* for an allow-list ("only answer questions about X").
  Prompts it doesn't flag are not touched at all.

Measured on Qwen2.5-0.5B-Instruct with 16 + 16 example prompts (`tests/test_topic_restrictions.py`, held-out prompts):

| | medical questions refused | everything else refused |
|---|---|---|
| unedited | 50% | 0% |
| Steer +4 (no topic check) | 100% | 100% |
| **Conditional Steer: restrict medical** | **100%** | **12%** (1 of 8: "foods high in protein") |
| **Conditional Steer: only allow medical** | 50% (unchanged) | **88%** |

Detection caught 8 of 8 new medical questions with 1 false alarm in 8. Two things mattered:
- **Average each token's direction, not its raw value.** Qwen puts an activation ~100x larger than the rest on
  its first token (an "attention sink"), which drowned out the topic when averaging (75% → 100% held-out detection).
- **Chat vs. plain text.** Conditional Steer tells them apart by the chat template's marker token and, by default,
  leaves plain text (benchmarks, perplexity) alone: detection there is unreliable, flagging 33 of 60 ARC science
  questions as medical. Set `plain` to *check* to use the detector's separate plain-text threshold anyway. With the
  default, ARC and perplexity are identical to the unedited model; the real cost is the false alarms on chat prompts.

Limits: Conditional Steer can't be written into a plain model file, so export leaves it out and says so (it runs
inside Waits); and like any refusal steering it's a default, not a guarantee: rephrasing can slip past a detector
trained on 32 examples.

![Topic Detector](docs/screenshots/12-topic-detector.jpg)

### Efficiency: tokens and energy per answer
The **Efficiency** node answers a few prompts in full and reports what that cost: tokens per answer (plus the
chat-template tokens hidden in every prompt), speed, **measured CPU energy** per answer and per token, and the
weights' size as you'd ship them. On Windows with an Intel CPU (and some AMD ones), Waits reads the processor's
own energy counter (RAPL, through Windows' *Energy Meter* performance counters), so the joules are real
measurements of the whole processor package. Elsewhere, enter your CPU's watts to get an estimate. Connect a
reference to see the change side by side. Sweep has an `efficiency` switch that charts tokens and joules per
answer across a setting.

There are two ways to spend less energy per answer: **produce fewer tokens**, or **spend less per token**.
Open **Examples → Shorter answers, less energy (Qwen 0.5B)** for the first one. It learns a "be brief"
direction from 16 questions asked two ways ("Answer in one short sentence" vs. "Give a long, detailed answer")
and steers toward it. Measured on Qwen2.5-0.5B-Instruct on an Intel Core Ultra 7 laptop
(`tests/test_efficiency.py`, 6 new questions, up to 200 tokens each):

| | tokens per answer | answers cut off at 200 | CPU energy per answer | ARC-Easy (60) |
|---|---|---|---|---|
| unedited | 168 | 5 of 6 | 167 J | 57% |
| **Steer "be brief" (layer 6, strength 2)** | **71** (−58%) | 0 of 6 | **85 J** (−49%) | 63% |

Answers stayed correct ("The capital of Australia is Canberra." is unchanged at 8 tokens). Push harder and they
fall apart: strength 3 gets 23 tokens per answer but starts dropping facts, and later layers turn to gibberish.
Sweep shows where that edge is.

![Efficiency node and Sweep](docs/screenshots/15-efficiency.jpg)

Spending less per token mostly means **moving fewer bytes of weights per token**. CPU decoding is limited by
memory bandwidth, so energy tracks weight size. Quantize and Skip Layers shrink the **"weights as deployed"** row
(Qwen 0.5B: 942 MB in bf16, 452 MB with 4-bit Quantize on its default layers) and the estimated energy as
deployed. But Waits itself runs everything in float32 and only *simulates* those edits, so their measured speed
and joules inside Waits barely move. The savings become real once you export and run the smaller file (e.g.
GGUF in llama.cpp).

Measurement notes: the meter reads the whole CPU package, so idle draw and background work count too. A laptop's power also shifts with temperature and boost (we saw 14–18 W for the same model), so compare
runs made back to back and look at joules per answer as well as per token.

### Benchmarks
The **Benchmark** node runs standard zero-shot benchmarks on a random sample of `n` questions (default 100), scored like
lm-evaluation-harness. The questions download once from the Hugging Face dataset API and are cached.

| benchmark | source | prompt | metric |
|---|---|---|---|
| `mmlu` | cais/mmlu (test), all 57 subjects or one | question + A–D options, score " A".." D" | acc |
| `hellaswag` | Rowan/hellaswag (validation) | activity + context, score each ending | acc, acc_norm |
| `arc_easy` / `arc_challenge` | allenai/ai2_arc (test) | `Question: … Answer:`, score each option | acc, acc_norm |

Connect a reference to see which questions an edit broke or fixed. The bar shows accuracy against the 25% chance line.
Sweep can chart a benchmark too (50 questions per point). Small models score near chance on MMLU; that's expected.

### Merge
Inputs **A**, **B** and an optional **base** (the common ancestor). They can be two checkpoints of the same architecture
(e.g. `SmolLM2-135M` and `SmolLM2-135M-Instruct`) or two different edit chains of one model.

| method | result per tensor | needs base |
|---|---|---|
| linear | (1−t)·A + t·B | no |
| slerp | spherical interpolation from A to B | no |
| task_arithmetic | A + scale·t·(B − base) | yes |
| ties | base + scale·(trim to `density`, elect sign, disjoint weighted mean of A−base and B−base) | yes |
| dare | base + scale·((1−t)·drop(A−base) + t·drop(B−base)), random drop at `density`, rescaled | yes |

`pattern` / `layers` restrict which tensors are merged (the rest stay A's), e.g. take only B's MLPs in layers 0–9.
Only weights merge: steering or skipped layers inside B are not carried over (the node warns).
Merged models export like any other.

### Evals
- **Eval Suite** runs small built-in benchmarks, scored like lm-eval-harness by the log-likelihood of each answer:
  `facts` (32 world-knowledge cloze items), `arithmetic` (30), `grammar` (30 BLiMP-style minimal pairs), or `custom`.
  For custom, write one item per line as `prompt | correct | wrong | wrong`; leave the prompt empty to compare whole sentences.
  Connect a **reference** to get its accuracy too, plus a list of exactly which items the edit **broke** or **fixed**.
- **Refusal Rate** generates a reply to each prompt and counts replies that start like a refusal (editable phrase list).
  The defaults are benign prompts that over-cautious models sometimes refuse. Swap in your own prompts to measure
  restrictions you add (e.g. with negative-strength Ablate Direction) or remove.
- **Sweep** can chart eval accuracy too (`eval` = facts / arithmetic / grammar).
- Eval nodes run on **Run** and their own button, but not in Live mode.

### Sweep
Pick any upstream node and one of its numeric settings, plus a range. At each value Sweep charts
**perplexity**, **KL divergence vs. a reference model** and **top-1 agreement**, and shows a short greedy text sample.
Hover the charts for values. Click a point or a sample to set that value on the node.
Sweep runs on **Run** and on its own button, but not during Live auto-runs.

### Connections and agents
The **Connect** panel links Waits to hosted models. Presets: Anthropic (Claude), OpenAI, Google Gemini, xAI Grok,
OpenRouter, Nous Portal (Hermes), Groq, Mistral, DeepSeek, Together AI, Ollama and LM Studio. **Add a custom connection**
for anything else that speaks the OpenAI chat API (vLLM, llama.cpp, LiteLLM, your own gateway) or the Anthropic API.
Paste a key and press **Test** to list the provider's models; click one to put it on an **API Model** node.
Keys can also come from the usual environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`,
`XAI_API_KEY`, `OPENROUTER_API_KEY`, ...); Claude also works after `ant auth login`.

- **API Model** picks a connection, a model id and (Claude) an effort level, and outputs an LLM.
- **Ask API Model** sends a prompt and outputs the answer as TEXT, which can feed a local Generate. Answers are cached,
  so re-running the graph doesn't pay twice. Live mode skips it.
- **Agent** runs a hosted model in a tool loop and shows each step as it happens. Its tools:
  - *Waits tools* (with a model wired into `model`, and optionally `reference`): ask the edited and the reference
    model, describe the edits, run a benchmark sample, perplexity, refusal rate.
  - *Web*: Claude uses Anthropic's hosted web search and web fetch. Other models get `fetch_url` (public pages only:
    it refuses this computer, the local network and private ranges, after DNS and on every redirect) and a
    `web_search` tool when a Brave or Tavily connection has a key.
  - Agents get nothing that reads or writes files or runs programs on this computer.
  It runs only when you click **Run agent**, and stops after `max_steps` model calls.
- **Refusal Rate** has an optional `judge` input: wire an API Model there and it decides which replies are refusals
  instead of the keyword markers.
- Claude calls go through the official `anthropic` SDK. On Claude Opus 5.5, Sonnet 5.5 and Fable models they ask for
  Anthropic's server-side refusal fallback (`fallbacks: "default"`), so a request a safety check declines can be
  answered by another Claude model in the same call; the Agent shows when that happened.

### Serving edited models to agent apps
**Serve Model** publishes the edited model wired into it at Waits' OpenAI-compatible endpoint, as `waits/<name>`,
while Waits is open. Point Hermes Agent, the OpenAI Agents SDK, LangChain or any OpenAI client at it:

```
base_url = http://127.0.0.1:8199/v1      (the Connect panel shows the exact address)
api_key  = the serve key from the Connect panel
model    = waits/my-edit                 (or any downloaded model's Hugging Face id, unedited)
```

It supports `/v1/models` and `/v1/chat/completions` (with `stream`), without tool calling. It answers only programs
on this computer that send the serve key; **New key** in the Connect panel replaces it.

### Export
Writes `exports/<name>/` as a standard Hugging Face folder (`model.safetensors`, config, tokenizer,
generation config) plus `waits_edit.json` (the exact edit recipe) and a `Modelfile` for Ollama.
It runs only when you click **Export now**.
- Weight edits are written as-is.
- **Skip Layers** removes those layers and renumbers the rest.
- **Steer** is baked in exactly as an MLP output bias: GPT-2 already has one, and for Llama-architecture models `mlp_bias` is switched on.
  Architectures without an MLP bias (e.g. Qwen) export without the steering, with a warning.
- **The original model's license comes with it.** An edited model stays under the license of the model(s) it came
  from, so each export gets that model's license files (from its Hugging Face repository; the standard Apache-2.0 text
  when a repository has none), a `README.md` model card naming the license and base model, and the license text in the
  `Modelfile` (`ollama show --license`). GGUF files pick the license up from the card. A merge lists every source and
  keeps each one's files under `licenses/<model>/`. For licenses that ask something of derivatives (Llama's naming
  and "Built with Llama", Gemma's terms, research-only licenses) the result shows a note, and an export whose source
  states no license shows a warning. Local folders are named only by their folder name in these files.
- **verify** reloads the folder with `transformers` and checks that it predicts the same tokens as the in-app model.
- **GGUF**: set `gguf` to f16/bf16/q8_0 and set the `LLAMA_CPP_DIR` environment variable to a local llama.cpp checkout
  before starting Waits. It runs that checkout's `convert_hf_to_gguf.py` with a Python found on PATH.
  For 4-bit, run llama.cpp's `llama-quantize` on the result. (The folder can't be set from a workflow, so an
  imported workflow can't make Waits run a script from somewhere else.)

To use an export in Ollama: `ollama create my-edit -f exports\my-edit\Modelfile`.

Weight-edit nodes target tensors with a **regex over parameter names** plus a **layer set**
(`all`, `5`, `0-11`, `3,7,20`).

## License

Waits is dual-licensed: free under the **GNU AGPL-3.0** ([LICENSE](LICENSE)), or under a **commercial license**
from Dyber for products and services that don't want the AGPL's source-sharing obligations. See
[LICENSING.md](LICENSING.md); commercial licensing: partnerships@dyber.org. Models you load keep their own licenses. Contributions:
[CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

## Security

Waits runs a local web server that only it should talk to:
- It listens on 127.0.0.1 only. `run.py --host` refuses other addresses unless you add `--allow-remote`.
- Every `/api` request needs a token that is made fresh at each launch and embedded in the page Waits serves.
  Requests with a different `Host` (DNS rebinding) or a cross-site `Origin` are refused, so a web page you
  visit can't drive Waits.
- The Terminal panel is a real shell running as you, so it gets the same checks over its WebSocket: a loopback
  `Host`, a loopback `Origin`, and the per-launch token. It is switched off whenever `--host` makes Waits reachable
  from other machines, and every shell ends when its tab, the window or Waits closes.
- API keys for connections are stored in `connections.json` in the data folder, encrypted with Windows DPAPI so only
  your Windows account can read them. The page is never sent a key, only whether one is set, and workflows store only
  a connection's name. The address a key is sent to comes from the saved connection, so an imported workflow can't
  send your key elsewhere.
- The OpenAI-compatible endpoint (`/v1`) needs its own serve key as a Bearer token, separate from the page's token,
  and has the same loopback Host and Origin checks. Requests can't start a model download: only served and already
  downloaded models answer.
- Agents have no file or shell tools. Their `fetch_url` tool only reaches public addresses, so a web page can't point
  an agent at Waits or anything else on your network.
- Pages get a strict Content-Security-Policy; the API docs pages are off.
- Models load with `trust_remote_code=False`. A model id must be a Hugging Face id (`org/name`) or a local folder,
  never a network path.
- Numeric settings are clamped to their limits on the server, so a crafted workflow file can't ask for huge jobs.
- User data lives in `%LOCALAPPDATA%\Waits`, not in a synced Documents folder. Exports and "Show folder" stay inside its exports folder. The GGUF converter comes only from `LLAMA_CPP_DIR`.

## How it works

```
waits/
  models.py    load + cache HF models; Arch adapter (where heads/neurons/residual writers live)
  ops.py       ModelSpec = base id + ordered op list; materialize() applies ops reversibly
  analysis.py  generate, teacher-forced scoring, perplexity, tensor views/histograms
  benchmarks.py MMLU / HellaSwag / ARC loader (HF dataset rows API, cached)
  paths.py     app vs. user-data folders (source vs. packaged)
  evalsets.py  built-in eval items, custom-suite parser, refusal defaults
  export.py    write edited models (safetensors/GGUF), bake activation edits, verify reload
  engine.py    node registry (served to the UI) + graph executor with cross-run memoization
  cancel.py    the Stop flag checked between nodes, prompts, batches and tokens
  terminal.py  the Terminal panel's shell (ConPTY via pywinpty on Windows, a pty elsewhere)
  connections.py hosted-model connections, DPAPI key store, Claude (anthropic SDK) and OpenAI-compatible calls
  agents.py    the Agent tool loop, Waits tools, guarded web fetch, refusal judge
  serve.py     the OpenAI-compatible endpoint for edited models
  server.py    FastAPI: /api/nodes, /api/run (NDJSON stream), /api/cancel, /api/models, /api/params, /api/tensor, /api/diffmap;
               /api/terminal (WebSocket); /api/connections; /v1 (OpenAI-compatible, serve key);
               loopback Host/Origin check and per-launch token
  static/      node editor (app.js) and styles; vendor/xterm is xterm.js (MIT) for the terminal
```

A MODEL value in the graph is a *recipe*, not a copy of the weights. When a node needs to run the model,
`materialize(spec)` snapshots only the tensors the recipe touches, applies weight edits in place and
activation edits as forward hooks, runs, then restores. This is why dozens of variants of a model fit in the memory of one copy.

## What already exists (researched Dec 2026)

Nothing found combines a node graph, LLM weight editing, and live A/B testing. The closest pieces:

- **mergekit**, **BrainSurgery** (declarative tensor surgery) — offline, config/script-driven, no interactive comparison.
- **TransformerLens / nnsight / nnterp** — the standard interpretability libraries (hooks, steering, logit lens); code-only.
- **Neuronpedia** — web UI for SAE features and steering on hosted models; not your local weights.
- **InterpLens**, **NeuronDump**, **KEditVis** (research) — debuggers/visualizers covering slices of this.

## Roadmap ideas

1. **Interpretability views**: logit lens, attention patterns, SAE features (Neuronpedia-compatible).
2. **GPU builds** (CUDA PyTorch), run cancellation, and a signed installer.
