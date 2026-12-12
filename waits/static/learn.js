/* Waits — learning features: the Learn panel (lessons, glossary, help), the lesson coach, the welcome
   screen, and plain-language explanations of results for Beginner mode. Loaded after app.js and uses its helpers. */
'use strict';

const HELP_URL = 'https://waits.build/help';
const GUIDE_URL = 'https://github.com/dyber-pqc/waits/blob/main/docs/TROUBLESHOOTING.md';
const ISSUES_URL = 'https://github.com/dyber-pqc/waits/issues';
const ext = (href, text) => h('a', { href, target: '_blank', rel: 'noopener noreferrer' }, text);

// ---------------------------------------------------------------- "What this means" under results
const pctS = (x) => `${Math.round(x * 1000) / 10}%`;
function explainResult(ui, n) {
  const k = ui.kind;
  if (k === 'model') {
    const s = ui.summary;
    return `This model has about ${Math.round(s.n_params / 1e6)} million weights arranged in ${s.n_layers} layers. Every other node works from it; the original weights on disk are never changed.`;
  }
  if (k === 'generation') {
    if (!ui.tokens.length) return 'The model stopped right away without writing anything.';
    const avg = ui.tokens.reduce((a, t) => a + t.p, 0) / ui.tokens.length;
    const unsure = ui.tokens.filter((t) => t.p < 0.3).length;
    return `On average the model was ${pctS(avg)} sure of each word it wrote. ${unsure ? `${unsure} word${unsure > 1 ? 's were' : ' was'} a close call (shaded amber); hover to see what else it considered.` : 'It never hesitated much.'}`;
  }
  if (k === 'compare') {
    return `The two models pick the same next word ${pctS(ui.agree)} of the time. ${ui.first_divergence == null ? 'Their replies are identical.' : `Their replies part ways at word ${ui.first_divergence + 1}.`} Red shading marks where B disagrees with A the most.`;
  }
  if (k === 'perplexity') {
    const prev = n && n._prevShown;
    if (n) n._prevShown = ui.ppl;
    return `Lower is better. ${fmt(ui.ppl, 3)} means the model is, on average, about as unsure as if it were choosing between ${Math.round(ui.ppl)} equally likely words.` +
      (prev != null && prev !== ui.ppl ? ` That's ${ui.ppl > prev ? 'worse' : 'better'} than the last run (${fmt(prev, 3)}).` : ' Compare it with the same node on the original model.');
  }
  if (k === 'eval') {
    let t = `The model answered ${Math.round(ui.acc * ui.n)} of ${ui.n} questions correctly (${pctS(ui.acc)}).`;
    if (ui.chance != null) t += ` Random guessing would score about ${pctS(ui.chance)}.`;
    if (ui.ref_acc != null) t += ` The original scored ${pctS(ui.ref_acc)}: the edit broke ${ui.broke} and fixed ${ui.fixed}.`;
    return t;
  }
  if (k === 'refusal') return `It said no to ${Math.round(ui.rate * ui.n)} of ${ui.n} prompts.` + (ui.ref_rate != null ? ` The original said no to ${Math.round(ui.ref_rate * ui.n)}.` : '');
  if (k === 'direction') return `A direction is a list of hidden numbers at layer ${ui.layer} that stands for the difference between your two groups. Connect it to Steer, Bake Steering, Ablate Direction or Direction Probe.`;
  if (k === 'logitlens') {
    return ui.forms_at != null
      ? `The model's guess settles on ${JSON.stringify(ui.answer)} at layer ${ui.forms_at} of ${ui.n_layers}. Before that layer it's still working the answer out; after it, the layers only make it more sure.`
      : `The model's guess keeps changing until the very last layer.`;
  }
  if (k === 'attention') {
    const sinky = ui.heads.filter((x) => x.sink > 0.5).length;
    return `Each row shows where one word looks. ${sinky ? `${sinky} of ${ui.n_heads} heads mostly look at the first word: that's normal, a resting place called an "attention sink".` : ''} Change the layer to see different patterns.`;
  }
  if (k === 'trace') {
    const b = ui.best;
    return `Copying layer ${b.layer} at ${JSON.stringify(b.token)} from the correct run brings back ${Math.round(b.recovered * 100)}% of ${JSON.stringify(ui.answer)}. That's where the model carries this fact; Edit Fact works best on a layer near there.`;
  }
  if (k === 'layersim') {
    if (!ui.tested) return `Layers whose output is most like their input (${ui.safest.join(', ')}) change the least.`;
    const r = ui.rows.find((x) => x.layer === ui.safest[0]);
    return `Skipping layer ${r.layer} costs the least: perplexity goes up ${fmt(r.skip_cost * 100, 2)}%. The first layer is usually essential; skipping it breaks the model.`;
  }
  if (k === 'probe') {
    if (ui.d == null) return 'Add prompts to group_b to see how well the direction tells the two groups apart.';
    const q = Math.abs(ui.d) > 2 ? 'very well' : Math.abs(ui.d) > 1 ? 'fairly well' : 'poorly';
    return `The direction tells the groups apart ${q} (separation ${fmt(ui.d, 2)}; above 2 is strong), and a single cutoff sorts ${pctS(ui.acc)} of the prompts correctly.`;
  }
  if (k === 'wdiff') return ui.changed ? `${ui.changed} of ${ui.n_tensors} weight tensors differ. Overall the weights moved ${fmt(ui.rel_total * 100, 2)}%; the bars show which layers changed most.` : 'The two models have identical weights.';
  if (k === 'fact') {
    const ch = ui.rows.filter((r) => r.before[0][0] !== r.after[0][0]).length;
    return `${ch} of ${ui.rows.length} prompts changed their answer. A clean edit changes the ones about ${ui.subject} and leaves the others alone.`;
  }
  if (k === 'lora') return `The adapter adds a small change to ${ui.n_modules} weight matri${ui.n_modules === 1 ? 'x' : 'ces'}. Set scale to 0 to switch it off, or above 1 to exaggerate it.`;
  if (k === 'lora_out') return `The adapter keeps ${pctS(ui.kept)} of the difference in ${ui.size_mb} MB. If that's under about 95%, raise the rank.`;
  if (k === 'stack') return `The new model has ${ui.layers} layers instead of ${ui.orig}. Check its Perplexity: repeated layers often still work, but cost some quality.`;
  if (k === 'bake') return ui.exact ? 'The steering is now part of the weights, so it survives export and works in other apps exactly like Steer.' : `This model has no exact place for the steering, so it's written into the attention instead and reaches ${pctS(ui.reach)} of the original push.`;
  if (k === 'promptset') return `${ui.n} prompts, ready to wire into another node's set input (prompt_set, a_set, positive_set...).`;
  if (k === 'chat') return `This is what the model really reads. The highlighted pieces are special tokens that mark who is speaking; you never see them in a chat app.`;
  if (k === 'export') return `Your model is saved as standard files${ui.check?.ok ? ', and reloading them gives the same predictions' : ''}. The original model's license is included: read it before sharing.`;
  if (k === 'sweep') return 'Each point is one value of the setting. Look for where the curves bend: past that, the edit costs more than it gives.';
  if (k === 'efficiency') return 'Fewer tokens per answer and fewer joules per answer mean a cheaper, greener model.';
  if (k === 'merge') return 'The merged model mixes the weights of A and B. Check it with Generate and an Eval.';
  if (k === 'topic') return `The detector sorts ${pctS(ui.train_acc)} of your examples correctly. Check it on the 'check' prompts it hasn't seen.`;
  if (k === 'report') return 'Download the report and share it: it lists every result, and never includes paths on your computer.';
  return null;
}

// ---------------------------------------------------------------- lessons coach
const Coach = {
  lesson: null, i: 0, hi: null,
  start(lesson) {
    const open = WF.tabs.find((t) => t.name === lesson.title); // pick up where you left off
    if (open) WF.switchTo(open.id); else WF.newTab(JSON.parse(JSON.stringify(lesson.graph)), lesson.title);
    this.lesson = lesson; this.i = 0; this.show();
  },
  stop() {
    this.clear(); this.lesson = null; $('#coach').hidden = true;
  },
  clear() { if (this.hi) this.hi.classList.remove('coach-hi'); this.hi = null; },
  focus(id) {
    const n = S.nodes.get(id);
    if (!n) return;
    select(n.id);
    n.el.classList.add('coach-hi'); this.hi = n.el;
    const r = canvas.getBoundingClientRect(), z = S.view.z;
    S.view.x = r.width / 2 - (n.x + n.el.offsetWidth / 2) * z;
    S.view.y = Math.max(20, r.height / 3 - n.y * z);
    applyView(); requestAnimationFrame(drawWires);
  },
  show() {
    const L = this.lesson, st = L.steps[this.i], last = this.i === L.steps.length - 1;
    this.clear();
    if (st.node) this.focus(st.node);
    const runIds = st.run === true ? [st.node] : Array.isArray(st.run) ? st.run : null;
    const box = $('#coach');
    box.replaceChildren(
      h('div', { class: 'ch' }, h('b', {}, L.title), h('span', { class: 'muted' }, `step ${this.i + 1} of ${L.steps.length}`),
        h('button', { class: 'ibtn', title: 'End the lesson', 'aria-label': 'End the lesson', onclick: () => this.stop() }, icon('x'))),
      h('p', {}, st.text),
      h('div', { class: 'row' },
        this.i ? h('button', { onclick: () => { this.i--; this.show(); } }, 'Back') : null,
        runIds ? h('button', { onclick: () => run({ only: runIds.filter((id) => S.nodes.has(id)) }) }, '▶ Run it for me') : null,
        h('span', { class: 'spacer' }),
        h('button', { class: 'primary', onclick: () => { if (last) { Learn.markDone(L.id); this.stop(); Learn.render(); setStatus(`Finished "${L.title}"`); } else { this.i++; this.show(); } } }, last ? 'Finish' : 'Next')));
    box.hidden = false;
  },
};

// ---------------------------------------------------------------- Learn panel
const Learn = {
  q: '',
  done() { try { return new Set(JSON.parse(localStorage.getItem('waits.lessons') || '[]')); } catch { return new Set(); } },
  markDone(id) { const d = this.done(); d.add(id); localStorage.setItem('waits.lessons', JSON.stringify([...d])); },
  boot() {
    if (!localStorage.getItem('waits.welcomed')) this.welcome();
  },
  welcome() {
    const w = $('#welcome');
    const close = () => { w.hidden = true; localStorage.setItem('waits.welcomed', '1'); };
    w.replaceChildren(h('div', { class: 'card' },
      h('img', { src: '/static/logo.svg', alt: '' }),
      h('h1', {}, 'Welcome to Waits'),
      h('p', {}, 'Waits lets you look inside open AI language models and change how they behave, right on your computer. You build a workflow by connecting boxes (nodes) with wires.'),
      h('p', { class: 'muted' }, 'New to this? Beginner mode explains every node and result in plain words, and six short lessons walk you through the main ideas, about 40 minutes in all.'),
      h('div', { class: 'row' },
        h('button', { class: 'primary', onclick: () => { close(); setPref('beginner', true); Side.show('learn'); Coach.start(LEARN.lessons[0]); } }, 'I\'m new: show me around'),
        h('button', { onclick: () => { close(); } }, 'I know my way around')),
      h('p', { class: 'muted small' }, 'You can change this any time: Learn panel, or Settings > Beginner mode.')));
    w.hidden = false;
  },
  render() {
    const box = $('#learn');
    if (!box) return;
    const done = this.done();
    const beg = h('input', { type: 'checkbox', checked: !!PREFS.beginner });
    beg.addEventListener('change', () => { setPref('beginner', beg.checked); this.render(); });
    const gq = h('input', { class: 'search', placeholder: 'Search the glossary…', value: this.q, spellcheck: 'false' });
    const glist = h('div', { class: 'gloss' });
    const fill = () => {
      const q = gq.value.trim().toLowerCase(); this.q = gq.value;
      const items = LEARN.glossary.filter((g) => !q || (g.term + ' ' + g.text).toLowerCase().includes(q));
      glist.replaceChildren(...(items.length ? items.map((g) => h('div', { class: 'gi' }, h('b', {}, g.term), h('div', {}, g.text))) : [h('div', { class: 'empty' }, 'No term matches.')]));
    };
    gq.addEventListener('input', fill); fill();
    box.replaceChildren(
      h('div', { class: 'pad' }, h('label', { class: 'toggle' }, beg, ' Beginner mode'),
        h('div', { class: 'muted small' }, 'Plain-language descriptions, an explanation under every result, and fewer settings on each node.')),
      h('h3', { class: 'sub' }, 'Lessons'),
      h('div', { class: 'lessons' }, LEARN.lessons.map((L) => h('div', { class: 'lesson' + (done.has(L.id) ? ' done' : ''), onclick: () => Coach.start(L) },
        h('div', { class: 't' }, L.title, done.has(L.id) ? h('span', { class: 'ok' }, ' ✓') : null),
        h('div', { class: 'd' }, L.summary), h('div', { class: 'm' }, h('span', { class: 'chip' }, `${L.minutes} min`), h('span', { class: 'chip' }, 'SmolLM2-135M'))))),
      h('h3', { class: 'sub' }, 'Glossary'), h('div', { class: 'pad' }, gq), glist,
      h('h3', { class: 'sub' }, 'Help and troubleshooting'),
      h('div', { class: 'trouble' }, LEARN.trouble.map((t) => h('details', {}, h('summary', {}, t.title), h('div', {}, t.fix)))),
      h('div', { class: 'pad small' }, ext(HELP_URL, 'Full help on waits.build'), ' · ', ext(GUIDE_URL, 'Troubleshooting guide'), ' · ', ext(ISSUES_URL, 'Report a problem')));
  },
};
