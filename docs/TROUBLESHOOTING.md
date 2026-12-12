# Troubleshooting and help

Common problems and how to fix them. The same tips appear in the app: in the **Learn** panel, and under a node's
error when it fails with a known problem. The website has this page too: [waits.build/help](https://waits.build/help).

New to Waits? Open the **Learn** panel and turn on **Beginner mode**, or start the first lesson. See
[Learning Waits](../README.md#learning-waits).

## Installing and starting

### The app window doesn't open (Windows)

Waits uses Microsoft Edge WebView2, which comes with Windows 10 and 11. If it's missing, install the 'Evergreen WebView2 Runtime' from Microsoft. Waits also writes a log to %LOCALAPPDATA%\Waits\waits.log.

### Linux: nothing opens, or 'Missing X server'

Waits opens in a Chrome, Chromium, Edge or Brave app window, or your default browser. On a machine with no screen it keeps running and prints its address: open that address in a browser on the same computer.

## Models

### A model won't download

Check your internet connection. Some models (Llama, Gemma) are gated: accept their terms on the model's Hugging Face page and sign in with 'hf auth login' first. Once downloaded, models work offline.

### 'Not a Hugging Face model id'

Write the id as organization/name, for example Qwen/Qwen2.5-0.5B-Instruct, or paste the full path of a folder on this computer that has config.json and the weights.

### Out of memory, or the computer slows to a crawl

Models need about 4 bytes of memory per parameter on the CPU: a 1.5B model needs about 6 GB. Use a smaller model, close other apps, and avoid Weight Diff, Merge and Layer Stack on big models (they hold extra copies).

## Building and running workflows

### 'Input ... is not connected'

Drag a wire from an output dot of the right color into that input. Dots of the same color fit together.

### 'Direction not computed yet'

Run the whole workflow (Ctrl+Enter) so the Contrast Direction, Topic Detector or Edit Fact node runs before the nodes that use it.

### A run takes very long

Benchmarks, sweeps, Causal Trace and Layer Similarity run the model many times. Use a smaller model, fewer questions or steps, and turn Live off while you set things up. Stop a run with Ctrl+. or the stop button.

### Live mode doesn't update a node

Slow nodes (marked 'skipped by Live') and click-to-run nodes (Export, Report, Push to Hub) don't run in Live mode. Use their own Run button.

### Results look like gibberish after an edit

The edit is too strong. Lower the strength or factor, or wire it through Edit Strength and try alpha 0.3. Use Sweep to find where quality falls off.

## Specific nodes

### Causal Trace: prompts must have the same number of tokens

Swap words of similar length, so both prompts split into the same number of tokens. Try different names until the counts match.

### Edit Fact: 'The subject must appear in the prompt'

Copy the subject exactly as it appears in the prompt, including capital letters.

### Load LoRA: shape doesn't fit, or no modules match

An adapter only works on the model it was trained on (or one with the same architecture and size). Check the adapter's page for its base model and load that model.

### Load LoRA: 'pickled .bin file'

Pickled files can run code when loaded, so Waits refuses them. Look for a version of the adapter with adapter_model.safetensors, or convert it yourself with PEFT in a trusted environment.

### Layer Stack: 'out of range'

Layer numbers start at 0. A 30-layer model has layers 0-29. Load Model's result shows the layer count.

### Bake Steering: 'no bias it could carry the steering in'

Some architectures (Mistral, Gemma) have no bias weights. Use Ablate Direction (weights) for a permanent edit, or keep using Steer inside Waits.

### GGUF export skipped

GGUF conversion uses llama.cpp. Clone llama.cpp, install its Python requirements, set the LLAMA_CPP_DIR environment variable to that folder, and restart Waits. The Hugging Face files are written either way.

## Connections and sharing

### A hosted model (API Model) fails

Add your key in the Connections panel and press Test. Keys are stored encrypted on this computer and never put in workflows.

### Push to Hub: not signed in

Create a write token at huggingface.co/settings/tokens and add it in Connections > Hugging Face, or run 'hf auth login' in a terminal. Waits never puts keys in workflows.

## Questions

### Does Waits change the model files I downloaded?

No. Edits are applied in memory and undone after each run. Only Export Model, Extract LoRA and Report write files,
into the `exports` folder.

### Do I need a graphics card?

No. Waits runs on the CPU. Models up to about 1.5B parameters are comfortable on a laptop with 16 GB of memory;
start with SmolLM2-135M-Instruct, which the lessons use.

### Does anything I do leave my computer?

Only what you ask for: model downloads from Hugging Face, calls to hosted models you connect (API Model, Agent), web
search for agents if you set it up, and Push to Hub. API keys are stored encrypted on your computer and never saved in
workflows.

### Which models work?

Hugging Face causal language models in the Llama, Qwen, Mistral, Gemma, SmolLM and GPT-2 families, in safetensors
format. Waits never runs a model's own code (`trust_remote_code` is off) and never loads pickled weights.

### Can I use an edited model in Ollama, llama.cpp or LM Studio?

Yes. Export Model writes standard Hugging Face files and, with llama.cpp set up, a GGUF file, plus a Modelfile for
Ollama. Steering is baked into the weights where the architecture allows it (see Bake Steering). Or use Serve Model
to give other apps an OpenAI-compatible address without exporting.

### Where are my files?

- Running from source: `exports/` and `connections.json` in the project folder.
- Desktop app on Windows: `%LOCALAPPDATA%\Waits` (exports, the log `waits.log`, and saved settings).
- Desktop app on Linux: `~/.local/share/Waits`.
- Set the `WAITS_HOME` environment variable to use another folder.

## Still stuck?

1. Open the **Terminal** panel (Ctrl+`) and look at **Logs** for the full error.
2. Search the [issues](https://github.com/dyber-pqc/waits/issues), or open a new one with the error, your operating
   system, the model id, and the steps that cause it. Don't include API keys or personal files.
3. Security problems: please follow [SECURITY.md](../SECURITY.md) instead of opening a public issue.
