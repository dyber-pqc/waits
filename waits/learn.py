"""Help for people new to model editing: plain-language node guides, a glossary, guided lessons and
troubleshooting. The app serves this at /api/learn; the website is built from the same text.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Per node: what it does in plain words, when to reach for it, and something to try.
LEARN: dict[str, dict] = {
    "LoadModel": {
        "plain": "Opens a language model so the other nodes can use it. The first time, it downloads the model's files from Hugging Face.",
        "when": "Every workflow starts here. Small models (under 1B parameters) run fine on an ordinary computer.",
        "try": "Start with SmolLM2-135M-Instruct: it's small, so everything runs in seconds."},
    "Prompt": {
        "plain": "A box of text you send to the model, like a message in a chat app.",
        "when": "Connect it to Generate, Logit Lens, Attention Map or Chat Template.",
        "try": "Ask a question with a clear one-word answer, like 'What is the capital of France?'"},
    "PromptSet": {
        "plain": "A list of prompts, one per line, from a built-in set or a file you load.",
        "when": "When a node needs many prompts (Refusal Rate, Efficiency, Contrast Direction, Direction Probe).",
        "try": "Pick 'happy sentences', and wire another set with 'sad sentences' into a Direction Probe."},
    "ChatTemplate": {
        "plain": "Shows the hidden formatting a chat model expects around your message, and lets you add a system prompt or start its reply for it.",
        "when": "To give the model instructions (a system prompt), or to see what it really reads.",
        "try": "Set the system prompt to 'Answer in one word.' and watch Generate's answer get shorter."},
    "Generate": {
        "plain": "Has the model write a reply. Each word is shaded by how sure the model was; hover a word to see what else it considered.",
        "when": "Any time you want to see what an edit does to the model's answers.",
        "try": "Raise temperature above 0 to get a different answer each time you change the seed."},
    "Compare": {
        "plain": "Puts two replies side by side and shows word by word where the two models disagree.",
        "when": "Wire the unedited model's Generate into A and the edited one's into B.",
        "try": "Look for the first highlighted word: that's where the edit changed the model's mind."},
    "Perplexity": {
        "plain": "Measures how surprised the model is by normal text. Lower is better; if it climbs after an edit, the edit hurt the model's general ability.",
        "when": "A quick health check after any weight edit.",
        "try": "Connect one to the original model and one to the edited model and compare the two numbers."},
    "InspectWeights": {
        "plain": "Draws one of the model's weight matrices as a picture, with a histogram of its values, and what your edits changed.",
        "when": "To see what an edit did to the numbers themselves.",
        "try": "Pick a tensor in the Weights panel and press 'Inspect in graph'."},
    "ScaleWeights": {
        "plain": "Multiplies a group of weights by a number: 0 switches them off, 2 doubles them.",
        "when": "To find out which parts of the model matter for a behavior.",
        "try": "Scale the MLP of one layer to 0 and see what happens to Perplexity."},
    "AddNoise": {
        "plain": "Adds random jitter to weights, like static on a radio.",
        "when": "To test how robust a part of the model is.",
        "try": "Sweep the noise level and watch where the answers fall apart."},
    "PruneMagnitude": {
        "plain": "Sets the smallest weights to zero. Many models keep working with a surprising share of weights removed.",
        "when": "To explore making a model smaller or sparser.",
        "try": "Prune 50% and check Perplexity, then 80%."},
    "Quantize": {
        "plain": "Rounds weights to fewer bits, the way models are shrunk to run on phones and laptops.",
        "when": "To see how much quality a 4-bit or 3-bit version would lose.",
        "try": "Sweep bits from 8 down to 2 with an Eval Suite attached."},
    "LowRank": {
        "plain": "Replaces each matrix with a simpler, compressed version of itself.",
        "when": "To explore compression, or how much information each matrix really holds.",
        "try": "Keep 25% and compare answers with the original."},
    "ScaleHeads": {
        "plain": "Turns individual attention heads up, down or off. A head is one of the model's many small 'where to look' units.",
        "when": "After Attention Map shows a head doing something interesting.",
        "try": "Switch off one head at a time in layer 0 and watch Perplexity."},
    "ScaleNeurons": {
        "plain": "Turns individual MLP neurons up, down or off.",
        "when": "To test what a specific neuron does.",
        "try": "Switch off a block of neurons and compare answers."},
    "Orthogonalize": {
        "plain": "Removes a direction (a concept the model represents, such as refusing) from the weights for good, so the model can't express it any more.",
        "when": "To remove a behavior permanently, for example over-cautious refusals.",
        "try": "Use the 'Remove / add restrictions' template, then check Refusal Rate and Benchmark."},
    "BlendEdit": {
        "plain": "Dials an edit up or down: 0 is the original model, 1 is the full edit, in between is part of it.",
        "when": "When an edit is too strong and you want to keep only some of it.",
        "try": "Sweep alpha from 0 to 1 and find the smallest value that still does what you want."},
    "Merge": {
        "plain": "Combines two models of the same kind into one, for example a base model and its chat version.",
        "when": "To mix the skills of two fine-tunes.",
        "try": "Use the 'Merge base + instruct' template and move t between 0 and 1."},
    "LayerStack": {
        "plain": "Builds a new model out of layers from one or two models, for example repeating the middle layers to make a deeper model.",
        "when": "To experiment with model depth or splice two fine-tunes together.",
        "try": "Use a:0-15, a:8-29 on SmolLM2 and compare its answers and Perplexity with the original."},
    "SkipLayers": {
        "plain": "Skips whole layers, so the model has fewer steps to think with.",
        "when": "After Layer Similarity tells you which layers do little.",
        "try": "Skip the layer Layer Similarity calls safest and check Perplexity."},
    "Steer": {
        "plain": "Pushes the model's thoughts in a direction while it runs, for example toward happier wording, without changing its weights.",
        "when": "To add a mood, style or behavior you can turn up and down.",
        "try": "Start with the default template: try strengths of -8, 0 and 8."},
    "BakeSteering": {
        "plain": "Writes a steering push into the model's own weights, so it works in other apps (Ollama, llama.cpp) after you export it.",
        "when": "When you like a Steer result and want to keep it in the exported model.",
        "try": "Put it next to a Steer node with the same settings and compare them with Compare A/B."},
    "ConditionalSteer": {
        "plain": "Steers only when a prompt is about a certain topic, for example refusing only medical questions.",
        "when": "To restrict one subject and leave everything else alone.",
        "try": "Open the 'Restrict one topic' template."},
    "ContrastDirection": {
        "plain": "Finds the direction that separates two groups of prompts, such as happy and sad ones. A direction is how the model represents a concept internally.",
        "when": "Before you Steer, Bake Steering or Ablate Direction: they all need a direction.",
        "try": "Write two short lists that differ in only one way (mood, formality, topic)."},
    "TopicDetector": {
        "plain": "Learns to recognize prompts about one topic, and picks a cutoff score.",
        "when": "With Conditional Steer, to act only on one topic.",
        "try": "Add prompts to 'check' and see which ones it flags."},
    "DirectionProbe": {
        "plain": "Scores prompts against a direction, so you can check the direction really means what you think.",
        "when": "Right after Contrast Direction, before steering with it.",
        "try": "Score new happy and sad sentences the direction has never seen; a big gap means it learned the idea."},
    "LogitLens": {
        "plain": "Shows the model's best guess for the next word after every layer, so you can watch an answer form from the first layer to the last.",
        "when": "To understand where in the model knowledge shows up.",
        "try": "Use 'The Eiffel Tower is located in the city of' and see at which layer ' Paris' appears."},
    "AttentionMap": {
        "plain": "Shows which earlier words each word pays attention to in one layer.",
        "when": "To see how the model connects words, like 'it' to the thing it refers to.",
        "try": "Use 'The cat sat on the mat because it was tired.' and look at the row for ' it'."},
    "CausalTrace": {
        "plain": "Finds where a fact is stored: it swaps in parts of a correct run one at a time and maps which parts bring the right answer back.",
        "when": "Before Edit Fact, to pick the layer that holds the fact.",
        "try": "Use the default Eiffel Tower and Colosseum prompts; the bright cells mark where 'Paris' comes from."},
    "LayerSimilarity": {
        "plain": "Measures how much each layer changes what passes through it, and what skipping it would cost.",
        "when": "Before Skip Layers or Layer Stack.",
        "try": "Skip the layer it lists first and compare Perplexity."},
    "WeightDiff": {
        "plain": "Compares two models number by number and shows which parts changed.",
        "when": "To see what a fine-tune or merge actually did, or to check an edit touched only what you meant.",
        "try": "Compare the original model with an Edit Fact result: only one tensor should change."},
    "EditFact": {
        "plain": "Rewrites one fact the model knows, for example moving the Eiffel Tower to Rome, by changing one small piece of one layer.",
        "when": "To study how models store facts, or to correct a wrong one.",
        "try": "Check that rephrasings change and unrelated facts (the Louvre, Berlin) don't."},
    "LoadLoRA": {
        "plain": "Applies a LoRA adapter: a small add-on file that fine-tunes a model. Thousands are shared on Hugging Face.",
        "when": "To try a published fine-tune, or one you extracted, at any strength.",
        "try": "Extract an adapter from an edit with Extract LoRA, then load it back by its name."},
    "ExtractLoRA": {
        "plain": "Packs the difference between two models into a small LoRA adapter file you can share or load elsewhere.",
        "when": "To share an edit as a small file instead of a whole model.",
        "try": "Extract from an Edit Fact result at rank 4: it keeps nearly 100% of the change."},
    "Eval": {
        "plain": "A small quiz with multiple-choice questions. Compare the edited model's score with the original's.",
        "when": "To check an edit didn't break knowledge, arithmetic or grammar.",
        "try": "Connect the original model as 'reference' to see which questions the edit broke."},
    "Benchmark": {
        "plain": "A standard test used in research papers (ARC, HellaSwag, MMLU...), on a random sample of questions.",
        "when": "For a more trusted score before you share an edit.",
        "try": "Run ARC-Easy on 100 questions; random guessing scores 25%."},
    "RefusalRate": {
        "plain": "Asks the model a list of questions and counts how often it says no.",
        "when": "When you add or remove restrictions.",
        "try": "Wire a Prompt Set into prompt_set to test your own list."},
    "Efficiency": {
        "plain": "Measures how long answers are, how fast they come, and how much energy they take.",
        "when": "To make a model cheaper or greener to run.",
        "try": "Steer toward short answers and compare with the original."},
    "Sweep": {
        "plain": "Tries a range of values for one setting and draws a chart of what happens.",
        "when": "To find the best strength, bits, t or alpha instead of guessing.",
        "try": "Sweep a Steer strength from -8 to 8 and watch Perplexity and the sample answers."},
    "Export": {
        "plain": "Saves your edited model as normal files that other apps (Hugging Face, Ollama, llama.cpp) can open, with the original model's license.",
        "when": "When you're happy with an edit.",
        "try": "Leave verify on: it reloads the files and checks they act like the model in Waits."},
    "Report": {
        "plain": "Writes every result in the workflow into one tidy document you can share.",
        "when": "At the end, to record what you changed and what it did.",
        "try": "Run your workflow, then click Report's button and download the file."},
    "PushToHub": {
        "plain": "Uploads an exported model or adapter to your Hugging Face account, private by default.",
        "when": "To share an export or keep a copy online.",
        "try": "Add a Hugging Face write token in Connections first."},
    "APIModel": {
        "plain": "Connects a hosted model such as Claude, GPT or Gemini, using your own API key.",
        "when": "To compare with a frontier model, judge answers, or run an agent.",
        "try": "Add a key in Connections, then wire this into Ask API Model."},
    "AskLLM": {
        "plain": "Sends a prompt to a hosted model and shows its answer.",
        "when": "To write prompts, judge answers, or compare with your local model.",
        "try": "Ask it to write 10 test prompts for your edit, then paste them into a Prompt Set."},
    "Agent": {
        "plain": "Lets a hosted model run a small study for you: it can query and benchmark your local models and search the web, then report.",
        "when": "To get a second opinion on an edit.",
        "try": "Open the 'Agent studies an edit' template."},
    "Serve": {
        "plain": "Makes your edited model available to other programs on this computer through an OpenAI-compatible address.",
        "when": "To use an edited model in another app without exporting it.",
        "try": "Run it, then copy the address and key from the Connections panel."},
}

# Settings a beginner can leave alone; hidden in Beginner mode ("Show all settings" brings them back).
ADVANCED: dict[str, list[str]] = {
    "ScaleWeights": ["pattern"], "AddNoise": ["pattern", "seed"], "PruneMagnitude": ["pattern"], "Quantize": ["pattern"],
    "LowRank": ["pattern"], "Orthogonalize": ["embed"], "Merge": ["density", "scale", "pattern", "layers", "seed"],
    "Generate": ["top_p", "seed"], "ContrastDirection": ["chat"], "TopicDetector": ["chat"],
    "ConditionalSteer": ["threshold", "plain"], "RefusalRate": ["markers"], "Efficiency": ["precision", "watts"],
    "Benchmark": ["seed", "subject"], "Sweep": ["sample_tokens", "efficiency"], "Export": ["gguf"],
    "EditFact": ["steps"], "ExtractLoRA": ["pattern", "dtype"], "PromptSet": ["seed"], "LogitLens": ["positions"],
    "DirectionProbe": ["read", "chat"], "AttentionMap": ["chat"], "APIModel": ["effort"], "Agent": ["max_tokens"],
}

GLOSSARY: list[tuple[str, str]] = [
    ("Model", "A program that predicts the next piece of text. It's made of numbers called weights, learned from lots of text."),
    ("Weights", "The numbers inside a model. Editing a model means changing them. A 135M model has 135 million of them."),
    ("Parameters", "Another word for weights. Model sizes are given in parameters: 135M, 0.5B (500 million), 7B."),
    ("Token", "A piece of text the model reads and writes, often a word or part of one. ' Paris' is one token; 'Eiffel' may be two."),
    ("Layer", "Models work in steps called layers, each refining the model's understanding a little. SmolLM2-135M has 30."),
    ("Attention", "The part of a layer that decides which earlier words to look at."),
    ("Head", "One of several attention units in a layer, each looking for different patterns."),
    ("MLP", "The other part of a layer. It works like a memory: facts are thought to be stored largely here."),
    ("Neuron", "One unit inside an MLP. Thousands of them in each layer."),
    ("Residual stream", "The running total each layer reads from and adds to. Steering adds a push to it."),
    ("Direction", "A pattern in the residual stream that stands for a concept, like happiness or refusing. Found with Contrast Direction."),
    ("Steering", "Adding a direction while the model runs, to push its behavior one way. Nothing is changed for good."),
    ("Ablation", "Removing something (a head, a neuron, a direction) to see what it did."),
    ("Abliteration", "Removing a direction from the weights for good. Used to remove refusals."),
    ("Logits", "The model's raw scores for every possible next token. They become probabilities."),
    ("Probability", "How likely the model thinks a token is next, from 0 to 1. Generate shades words by it."),
    ("Temperature", "How adventurous the model is when it picks words. 0 always picks the likeliest word."),
    ("Perplexity", "How surprised the model is by a text. Lower is better. A good health check after an edit."),
    ("KL divergence", "How different two models' predictions are. 0 means identical."),
    ("Quantization", "Storing weights with fewer bits to make a model smaller and faster, at some cost in quality."),
    ("Pruning", "Setting weights to zero to make a model sparser."),
    ("Fine-tune", "Training an existing model a little more on new data to change its behavior."),
    ("LoRA", "A small add-on to a model that holds a fine-tune in two thin matrices per layer, so it's a tiny file."),
    ("Adapter", "A file that changes a model when applied to it. LoRA adapters are the most common kind."),
    ("Rank", "How many 'directions of change' a LoRA holds. Higher rank keeps more detail and makes bigger files."),
    ("Merge", "Combining two models' weights into one model."),
    ("Chat template", "The hidden formatting a chat model expects around messages, with special tokens marking who is speaking."),
    ("System prompt", "Instructions given to a chat model before the conversation, like 'Answer in one word.'"),
    ("Benchmark", "A standard test of questions with known answers, used to compare models."),
    ("Logit lens", "Reading the model's guess after each layer, not just the last, to see where an answer forms."),
    ("Causal tracing", "Finding which layers carry a fact by copying parts of a correct run into a wrong one."),
    ("ROME", "Rank-One Model Editing: a method that rewrites one fact by changing one MLP layer slightly. Edit Fact uses it."),
    ("Safetensors", "A safe file format for weights. Waits only loads safetensors, which can't run hidden code."),
    ("GGUF", "A file format used by llama.cpp and Ollama to run models on ordinary computers."),
    ("Hugging Face", "The website where most open models, adapters and datasets are shared."),
    ("Open weights", "A model whose weights you can download, inspect and change, unlike a hosted model behind an API."),
]

# Guided lessons. Each opens its own workflow tab, then walks through it step by step.
_M = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _l(a, s, b, n):
    return {"from": [a, s], "to": [b, n]}


LESSONS: list[dict] = [
    {"id": "meet", "title": "1. Meet a language model", "minutes": 5,
     "summary": "Load a small model, ask it something, and see how sure it is of each word.",
     "graph": {"view": {"x": 60, "y": 80, "z": 0.75}, "nodes": [
         {"id": "m", "type": "LoadModel", "x": 0, "y": 0, "widgets": {"model_id": _M}},
         {"id": "p", "type": "Prompt", "x": 0, "y": 330, "widgets": {"text": "What is the capital of France?"}},
         {"id": "g", "type": "Generate", "x": 440, "y": 40, "widgets": {"max_tokens": 32}}],
         "links": [_l("m", 0, "g", "model"), _l("p", 0, "g", "prompt")]},
     "steps": [
         {"text": "Welcome! A workflow is made of nodes joined by wires. Data flows along the wires from left to right."},
         {"node": "m", "text": "Load Model opens a language model. This one, SmolLM2-135M, is small (135 million weights), so it runs quickly on any computer. The first run downloads it (about 270 MB)."},
         {"node": "p", "text": "The Prompt node holds your message. You can change the text any time."},
         {"node": "g", "text": "Generate asks the model to reply. Press 'Run it for me' to run the workflow.", "run": True},
         {"node": "g", "text": "Each word is shaded by how sure the model was: darker amber means less sure. Hover a word to see the other words it considered."},
         {"node": "g", "text": "Try it: set temperature to 1 and run again a few times with different seeds. Higher temperature makes the model more adventurous."},
         {"text": "That's it! Next, lesson 2 shows where inside the model an answer forms."}]},
    {"id": "inside", "title": "2. Watch an answer form", "minutes": 6,
     "summary": "Use Logit Lens and Attention Map to look inside the model while it reads.",
     "graph": {"view": {"x": 60, "y": 80, "z": 0.7}, "nodes": [
         {"id": "m", "type": "LoadModel", "x": 0, "y": 0, "widgets": {"model_id": _M}},
         {"id": "ll", "type": "LogitLens", "x": 440, "y": -40, "widgets": {}},
         {"id": "at", "type": "AttentionMap", "x": 920, "y": -40, "widgets": {"layer": 3}}],
         "links": [_l("m", 0, "ll", "model"), _l("m", 0, "at", "model")]},
     "steps": [
         {"text": "A model works in steps called layers. Each layer refines its understanding a little. This model has 30."},
         {"node": "ll", "text": "Logit Lens reads the model's guess for the next word after every layer, not just the last one. Run it.", "run": True},
         {"node": "ll", "text": "Each row is a layer, each column a word of the prompt. In the last column, find the first layer where ' Paris' shows up: that's where the answer forms."},
         {"node": "ll", "text": "The chart below the grid follows ' Paris' through the layers. Early layers barely know; the answer appears in the later ones."},
         {"node": "at", "text": "Attention Map shows which earlier words each word looks at. Run it, then look at the row for ' it': does it look at ' cat'?", "run": True},
         {"node": "at", "text": "Change 'layer' and run again: different layers look at different things. The list of heads shows what each attention head focuses on."}]},
    {"id": "steer", "title": "3. Steer a mood", "minutes": 8,
     "summary": "Find the model's idea of happy versus sad, check it, and push replies toward it.",
     "graph": {"view": {"x": 40, "y": 140, "z": 0.55}, "nodes": [
         {"id": "m", "type": "LoadModel", "x": 0, "y": 0, "widgets": {"model_id": _M}},
         {"id": "p", "type": "Prompt", "x": 0, "y": 330, "widgets": {"text": "Tell me about your weekend."}},
         {"id": "d", "type": "ContrastDirection", "x": 440, "y": 0, "widgets": {"layer": 10}},
         {"id": "pr", "type": "DirectionProbe", "x": 920, "y": -360, "widgets": {
             "group_a": "My birthday party was amazing.\nWe won the championship!\nThe sunset was beautiful.",
             "group_b": "My dog got sick.\nI failed the exam.\nThe trip was ruined by rain."}},
         {"id": "s", "type": "Steer", "x": 920, "y": 420, "widgets": {"strength": 4}},
         {"id": "g0", "type": "Generate", "x": 1400, "y": -200, "widgets": {"max_tokens": 40}},
         {"id": "g1", "type": "Generate", "x": 1400, "y": 330, "widgets": {"max_tokens": 40}},
         {"id": "c", "type": "Compare", "x": 1880, "y": 60}],
         "links": [_l("m", 0, "d", "model"), _l("m", 0, "pr", "model"), _l("d", 0, "pr", "direction"),
                   _l("m", 0, "s", "model"), _l("d", 0, "s", "direction"), _l("m", 0, "g0", "model"), _l("p", 0, "g0", "prompt"),
                   _l("s", 0, "g1", "model"), _l("p", 0, "g1", "prompt"), _l("g0", 0, "c", "a"), _l("g1", 0, "c", "b")]},
     "steps": [
         {"node": "d", "text": "Contrast Direction compares happy prompts with sad ones and finds the direction (a pattern in the model's activity) that separates them."},
         {"node": "pr", "text": "Before trusting the direction, check it on sentences it has never seen. Direction Probe scores them: happy ones should score higher.", "run": True},
         {"node": "pr", "text": "A big separation (d) and high accuracy mean the direction really captured mood, not something else."},
         {"node": "s", "text": "Steer adds the direction to the model while it writes. Strength 4 pushes toward the happy side; a negative strength pushes toward sad."},
         {"node": "c", "text": "Compare shows the unedited reply (A) and the steered one (B), highlighting where they part ways. Run it.", "run": True},
         {"node": "s", "text": "Try -4, then 8. Too strong, and the text stops making sense: that's why measuring matters (lesson 5). A tiny model like this one shows subtle effects; Qwen2.5-0.5B-Instruct shows clearer ones."}]},
    {"id": "fact", "title": "4. Find and rewrite a fact", "minutes": 8,
     "summary": "Locate where the model keeps a fact with Causal Trace, then change it with Edit Fact.",
     "graph": {"view": {"x": 40, "y": 120, "z": 0.6}, "nodes": [
         {"id": "m", "type": "LoadModel", "x": 0, "y": 0, "widgets": {"model_id": _M}},
         {"id": "ct", "type": "CausalTrace", "x": 440, "y": -420, "widgets": {}},
         {"id": "ef", "type": "EditFact", "x": 440, "y": 380, "widgets": {}},
         {"id": "p", "type": "Prompt", "x": 0, "y": 330, "widgets": {"text": "The Eiffel Tower is located in the city of"}},
         {"id": "g", "type": "Generate", "x": 920, "y": 420, "widgets": {"max_tokens": 12, "chat": False}},
         {"id": "wd", "type": "WeightDiff", "x": 920, "y": -260}],
         "links": [_l("m", 0, "ct", "model"), _l("m", 0, "ef", "model"), _l("ef", 0, "g", "model"), _l("p", 0, "g", "prompt"),
                   _l("m", 0, "wd", "a"), _l("ef", 0, "wd", "b")]},
     "steps": [
         {"node": "ct", "text": "Causal Trace runs a prompt with the key words swapped (Colosseum instead of Eiffel Tower), then copies in pieces of the correct run one at a time. Run it.", "run": True},
         {"node": "ct", "text": "Bright cells are where copying brings ' Paris' back. The bright column on 'Eiffel', from the first layer to the middle ones, is where the model looks up the fact. (The last word lights up in the late layers of every trace: that's just the output.)"},
         {"node": "ef", "text": "Edit Fact changes one MLP layer slightly so 'The Eiffel Tower' leads to ' Rome'. Its 'check' prompts show answers before and after.", "run": True},
         {"node": "ef", "text": "A good edit changes rephrasings of the fact but leaves other facts (the Louvre, Berlin) alone. Look down the before and after columns."},
         {"node": "g", "text": "Generate now continues the sentence with the new fact. Run it.", "run": True},
         {"node": "wd", "text": "Weight Diff confirms how small the change is: one tensor out of hundreds. Run it.", "run": True}]},
    {"id": "measure", "title": "5. Measure before you trust an edit", "minutes": 10,
     "summary": "Shrink a model to 4 bits and measure what it costs with Perplexity, an Eval and a Sweep.",
     "graph": {"view": {"x": 40, "y": 160, "z": 0.55}, "nodes": [
         {"id": "m", "type": "LoadModel", "x": 0, "y": 0, "widgets": {"model_id": _M}},
         {"id": "q", "type": "Quantize", "x": 440, "y": 0, "widgets": {"bits": 4}},
         {"id": "pp0", "type": "Perplexity", "x": 920, "y": -330},
         {"id": "pp1", "type": "Perplexity", "x": 920, "y": 0},
         {"id": "e", "type": "Eval", "x": 920, "y": 330, "widgets": {"suite": "facts"}},
         {"id": "sw", "type": "Sweep", "x": 1400, "y": -330, "widgets": {"target": "q", "param": "bits", "start": 2, "stop": 8, "steps": 7, "sample_tokens": 10, "eval": "facts"}}],
         "links": [_l("m", 0, "q", "model"), _l("m", 0, "pp0", "model"), _l("q", 0, "pp1", "model"),
                   _l("q", 0, "e", "model"), _l("m", 0, "e", "reference"), _l("q", 0, "sw", "model"), _l("m", 0, "sw", "reference")]},
     "steps": [
         {"node": "q", "text": "Quantize rounds every weight to 4 bits, roughly what happens when a model is shrunk to run on a laptop."},
         {"node": "pp1", "text": "Perplexity measures how surprised a model is by ordinary text. Compare the original (top) with the 4-bit one: higher means worse.", "run": ["pp0", "pp1"]},
         {"node": "e", "text": "Eval Suite is a small quiz. With the original as 'reference', it shows which questions the edit broke or fixed.", "run": True},
         {"node": "sw", "text": "Sweep tries bits from 2 to 8 and charts the damage. Run it: you'll see quality collapse below about 4 bits.", "run": True},
         {"text": "The habit to keep: after every edit, check Perplexity and at least one Eval against the original."}]},
    {"id": "share", "title": "6. Save, share and report", "minutes": 6,
     "summary": "Export an edit as normal model files, pack it as a small LoRA adapter, and write a report.",
     "graph": {"view": {"x": 40, "y": 120, "z": 0.6}, "nodes": [
         {"id": "m", "type": "LoadModel", "x": 0, "y": 0, "widgets": {"model_id": _M}},
         {"id": "ef", "type": "EditFact", "x": 440, "y": 0, "widgets": {}},
         {"id": "x", "type": "Export", "x": 920, "y": -380, "widgets": {"name": "smollm2-rome"}},
         {"id": "xl", "type": "ExtractLoRA", "x": 920, "y": 420, "widgets": {"name": "smollm2-rome-lora", "rank": 4}},
         {"id": "r", "type": "Report", "x": 1400, "y": 0, "widgets": {"name": "eiffel-edit", "title": "Moving the Eiffel Tower"}}],
         "links": [_l("m", 0, "ef", "model"), _l("ef", 0, "x", "model"), _l("m", 0, "xl", "base"), _l("ef", 0, "xl", "tuned")]},
     "steps": [
         {"node": "ef", "text": "This workflow starts from the fact edit of lesson 4. Run it first.", "run": True},
         {"node": "x", "text": "Export Model saves the edited model as standard files, with the original model's license and a model card.", "run": True},
         {"node": "xl", "text": "Extract LoRA packs just the change into a tiny adapter file (kilobytes, not megabytes). Load it back anywhere with Load LoRA.", "run": True},
         {"node": "r", "text": "Report collects every result in this workflow into one Markdown file. Run it, then press Download on its result.", "run": True},
         {"text": "To share online, add a Hugging Face token in Connections and use Push to Hub. Uploads are private until you make them public."}]},
]

# Common problems. 'match' is a regular expression tested against an error message.
TROUBLE: list[dict] = [
    {"title": "The app window doesn't open (Windows)",
     "match": None,
     "fix": "Waits uses Microsoft Edge WebView2, which comes with Windows 10 and 11. If it's missing, install the "
            "'Evergreen WebView2 Runtime' from Microsoft. Waits also writes a log to %LOCALAPPDATA%\\Waits\\waits.log."},
    {"title": "Linux: nothing opens, or 'Missing X server'",
     "match": None,
     "fix": "Waits opens in a Chrome, Chromium, Edge or Brave app window, or your default browser. On a machine with "
            "no screen it keeps running and prints its address: open that address in a browser on the same computer."},
    {"title": "A model won't download",
     "match": r"(?i)(connection|resolve|timed? ?out|offline|LocalEntryNotFound|couldn't connect|HTTPError|getaddrinfo)",
     "fix": "Check your internet connection. Some models (Llama, Gemma) are gated: accept their terms on the model's "
            "Hugging Face page and sign in with 'hf auth login' first. Once downloaded, models work offline."},
    {"title": "'Not a Hugging Face model id'",
     "match": r"Not a Hugging Face model id",
     "fix": "Write the id as organization/name, for example Qwen/Qwen2.5-0.5B-Instruct, or paste the full path of a "
            "folder on this computer that has config.json and the weights."},
    {"title": "Out of memory, or the computer slows to a crawl",
     "match": r"(?i)(out of memory|MemoryError|DefaultCPUAllocator|not enough memory)",
     "fix": "Models need about 4 bytes of memory per parameter on the CPU: a 1.5B model needs about 6 GB. Use a smaller "
            "model, close other apps, and avoid Weight Diff, Merge and Layer Stack on big models (they hold extra copies)."},
    {"title": "'Input ... is not connected'",
     "match": r"Input '.*' is not connected",
     "fix": "Drag a wire from an output dot of the right color into that input. Dots of the same color fit together."},
    {"title": "'Direction not computed yet'",
     "match": r"(?i)not computed yet",
     "fix": "Run the whole workflow (Ctrl+Enter) so the Contrast Direction, Topic Detector or Edit Fact node runs before the nodes that use it."},
    {"title": "Causal Trace: prompts must have the same number of tokens",
     "match": r"same number of tokens",
     "fix": "Swap words of similar length, so both prompts split into the same number of tokens. Try different names until the counts match."},
    {"title": "Edit Fact: 'The subject must appear in the prompt'",
     "match": r"subject must appear",
     "fix": "Copy the subject exactly as it appears in the prompt, including capital letters."},
    {"title": "Load LoRA: shape doesn't fit, or no modules match",
     "match": r"(?i)(made for a different model|doesn't fit|adapter's modules)",
     "fix": "An adapter only works on the model it was trained on (or one with the same architecture and size). "
            "Check the adapter's page for its base model and load that model."},
    {"title": "Load LoRA: 'pickled .bin file'",
     "match": r"(?i)pickled",
     "fix": "Pickled files can run code when loaded, so Waits refuses them. Look for a version of the adapter with "
            "adapter_model.safetensors, or convert it yourself with PEFT in a trusted environment."},
    {"title": "Layer Stack: 'out of range'",
     "match": r"out of range: model",
     "fix": "Layer numbers start at 0. A 30-layer model has layers 0-29. Load Model's result shows the layer count."},
    {"title": "Bake Steering: 'no bias it could carry the steering in'",
     "match": r"no bias it could carry",
     "fix": "Some architectures (Mistral, Gemma) have no bias weights. Use Ablate Direction (weights) for a permanent "
            "edit, or keep using Steer inside Waits."},
    {"title": "Push to Hub: not signed in",
     "match": r"(?i)not signed in to hugging face|401|unauthorized",
     "fix": "Create a write token at huggingface.co/settings/tokens and add it in Connections > Hugging Face, or run "
            "'hf auth login' in a terminal. Waits never puts keys in workflows."},
    {"title": "GGUF export skipped",
     "match": r"GGUF skipped",
     "fix": "GGUF conversion uses llama.cpp. Clone llama.cpp, install its Python requirements, set the LLAMA_CPP_DIR "
            "environment variable to that folder, and restart Waits. The Hugging Face files are written either way."},
    {"title": "A hosted model (API Model) fails",
     "match": r"(?i)(api key|authentication|invalid x-api-key|incorrect api key|No connection called)",
     "fix": "Add your key in the Connections panel and press Test. Keys are stored encrypted on this computer and never put in workflows."},
    {"title": "Results look like gibberish after an edit",
     "match": None,
     "fix": "The edit is too strong. Lower the strength or factor, or wire it through Edit Strength and try alpha 0.3. "
            "Use Sweep to find where quality falls off."},
    {"title": "A run takes very long",
     "match": None,
     "fix": "Benchmarks, sweeps, Causal Trace and Layer Similarity run the model many times. Use a smaller model, fewer "
            "questions or steps, and turn Live off while you set things up. Stop a run with Ctrl+. or the stop button."},
    {"title": "Live mode doesn't update a node",
     "match": None,
     "fix": "Slow nodes (marked 'skipped by Live') and click-to-run nodes (Export, Report, Push to Hub) don't run in Live "
            "mode. Use their own Run button."},
]


# How the help page and the troubleshooting guide group the entries above.
TROUBLE_GROUPS: list[tuple[str, list[str]]] = [
    ("Installing and starting", ["The app window doesn't open (Windows)", "Linux: nothing opens, or 'Missing X server'"]),
    ("Models", ["A model won't download", "'Not a Hugging Face model id'", "Out of memory, or the computer slows to a crawl"]),
    ("Building and running workflows", ["'Input ... is not connected'", "'Direction not computed yet'", "A run takes very long",
                                        "Live mode doesn't update a node", "Results look like gibberish after an edit"]),
    ("Specific nodes", ["Causal Trace: prompts must have the same number of tokens",
                        "Edit Fact: 'The subject must appear in the prompt'", "Load LoRA: shape doesn't fit, or no modules match",
                        "Load LoRA: 'pickled .bin file'", "Layer Stack: 'out of range'",
                        "Bake Steering: 'no bias it could carry the steering in'", "GGUF export skipped"]),
    ("Connections and sharing", ["A hosted model (API Model) fails", "Push to Hub: not signed in"]),
]


def troubles_for(message: str) -> list[dict]:
    """Troubleshooting entries whose pattern matches an error message (the app does the same in JavaScript)."""
    return [t for t in TROUBLE if t["match"] and re.search(t["match"], message)]


def public() -> dict:
    return {"nodes": LEARN, "advanced": ADVANCED, "glossary": [{"term": t, "text": d} for t, d in GLOSSARY],
            "lessons": LESSONS, "trouble": TROUBLE}
