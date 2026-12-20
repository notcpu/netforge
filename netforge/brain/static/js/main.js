// Page logic: file picker, input/output panels, playback clock, tooltips.
// The server simulates a whole presentation at once (milliseconds). This page
// replays it tick by tick at the speed the slider sets, so you can slow the
// network down to watch it, or scrub back and forth.

import { BrainView } from './brain3d.js';

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const fmt = (v, d = 2) => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : (+v).toFixed(d));

async function api(path, body) {
  const r = await fetch(path, {
    method: body ? 'POST' : 'GET',
    headers: { 'X-Brain-Token': window.BRAIN_TOKEN, 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

let toastTimer;
function toast(msg) {
  $('toast').textContent = msg;
  $('toast').classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.add('hidden'), 6000);
}
const loading = (msg) => {
  $('loading').classList.toggle('hidden', !msg);
  if (msg) $('loading-text').textContent = msg;
};

const view = new BrainView($('view'));
const S = {
  data: null, path: null,
  run: null,            // last presentation from the server
  clock: 0,             // network ticks (drives the shaders)
  applied: 0,           // next frame index to apply
  playing: true,
  speed: 13,            // ticks per second
  regionSpikes: [], totalSpikes: 0,
  estimates: [], pollTimer: null, waitTimer: null,
};

// ---------------------------------------------------------------------------
// opening files
// ---------------------------------------------------------------------------

async function open(path, keepLayout = false) {
  clearTimeout(S.waitTimer);
  loading('building the brain…');
  try {
    const d = await api('/api/open', { path, keep_layout: keepLayout });
    if (d.waiting) {
      loading(`waiting for training to write ${d.path.split(/[\\/]/).pop()}…`);
      S.waitTimer = setTimeout(() => open(path), 1000);
      return;
    }
    S.path = path;
    loadData(d);
    history.replaceState(null, '', '?open=' + encodeURIComponent(path));
    loading(null);
  } catch (e) {
    loading(null);
    toast(e.message);
  }
}

function loadData(d) {
  S.data = d;
  S.run = null;
  S.applied = 0;
  view.load(d);
  view.resetActivity();
  resetCounts();
  renderHeader();
  renderRegions();
  renderInputs();
  renderOutput(null);
  $('scrub').max = 0;
  $('tick-label').textContent = d.meta.interactive ? 'send an input to watch it flow through' : 'view only';
  if (d.spikes?.length) view.spikes(d.spikes, S.clock);
  clearInterval(S.pollTimer);
  S.pollTimer = setInterval(poll, d.meta.mode === 'snapshot' ? 700 : 2500);
}

async function poll() {
  if (!S.data || S.polling) return;
  S.polling = true;
  try {
    const d = await api('/api/poll');
    if (d.stale) { toast('checkpoint changed on disk: reloading'); await open(S.path, true); }
    if (d.changed) {
      S.data.meta = d.meta;
      S.data.regions = d.regions;
      S.data.rate = d.rate;
      view.regions = d.regions;
      view.setRates(d.rate);
      view.updateEdges(d.edges);
      view.spikes(d.spikes, S.clock, 400);
      renderHeader();
      renderRegions();
    }
  } catch (e) { /* server busy or gone; try again */ }
  S.polling = false;
}

function renderHeader() {
  const m = S.data.meta;
  $('file-name').textContent = m.name;
  $('file-name').title = m.path;
  const chips = $('chips');
  chips.replaceChildren();
  const add = (t, cls = '') => chips.append(el('span', 'chip ' + cls, t));
  add(m.mode === 'checkpoint' ? 'trained checkpoint' : 'snapshot');
  if (m.mode === 'snapshot' && m.name.endsWith('_live.npz')) add(m.done ? 'training done' : 'live', m.done ? '' : 'live');
  if (m.step) add(`step ${m.step.toLocaleString()}`);
  add(`${m.n.toLocaleString()} neurons`);
  const e = S.data.edges;
  add(`${m.n_synapses.toLocaleString()} synapses` + (e.shown < m.n_synapses ? ` (${e.shown.toLocaleString()} drawn)` : ''));
  if (m.encoder) add(`${m.encoder} encoder`);
  if (m.kind) add(m.kind);
  $('warning').classList.toggle('hidden', !m.warning);
  $('warning').textContent = m.warning ? '⚠ ' + m.warning : '';
}

// ---------------------------------------------------------------------------
// regions panel + tooltip
// ---------------------------------------------------------------------------

function resetCounts() {
  S.regionSpikes = new Array(S.data.regions.length).fill(0);
  S.totalSpikes = 0;
  S.neuronSpikes = new Uint16Array(S.data.meta.n);
}

function renderRegions() {
  const box = $('regions');
  box.replaceChildren();
  S.data.regions.forEach((r, i) => {
    const row = el('div', 'region' + (view.focus === i ? ' active' : ''));
    row.style.color = r.colour;
    const meta = el('div', 'meta');
    meta.append(el('div', 'name', r.name));
    const bar = el('div', 'bar');
    bar.id = 'rbar-' + i;
    meta.append(bar);
    row.append(el('span', 'dot'), meta, el('span', 'count', r.size.toLocaleString()));
    row.querySelector('.name').style.color = 'var(--text)';
    row.addEventListener('mouseenter', (ev) => { view.setHover(i); showTip(ev, i, -1); });
    row.addEventListener('mousemove', (ev) => showTip(ev, i, -1));
    row.addEventListener('mouseleave', () => { view.setHover(-1); hideTip(); });
    row.addEventListener('click', () => toggleFocus(i));
    box.append(row);
  });
  const g = S.data.regions.find((r) => r.grouping)?.grouping;
  $('region-note').textContent = 'Regions are measured from this network: input = neurons the encoder drives, '
    + 'output = neurons the readout weighs most' + (g ? `, clusters = grouped by ${g}.` : '.');
  updateRegionBars();
}

function updateRegionBars() {
  const tot = Math.max(1, S.totalSpikes);
  S.regionSpikes.forEach((c, i) => {
    const b = $('rbar-' + i);
    if (b) b.style.width = `${(100 * c) / tot}%`;
  });
}

function toggleFocus(i) {
  const next = view.focus === i ? -1 : i;
  view.setFocus(next);
  if (next >= 0) view.flyTo(next); else view.frameAll();
  renderRegions();
}

function showTip(ev, r, neuron) {
  const reg = S.data.regions[r];
  if (!reg) return hideTip();
  const tip = $('tip');
  tip.replaceChildren();
  const name = el('div', 't-name');
  const dot = el('span', 'dot');
  Object.assign(dot.style, { width: '10px', height: '10px', borderRadius: '50%', background: reg.colour, boxShadow: `0 0 8px ${reg.colour}` });
  name.append(dot, document.createTextNode(neuron >= 0 ? `Neuron #${neuron}` : reg.name));
  tip.append(name);
  if (neuron >= 0) {
    const inh = S.data.inh[neuron];
    tip.append(el('div', 't-role', `${inh ? 'Inhibitory' : 'Excitatory'} neuron in ${reg.name}. `
      + `${inh ? 'Its spikes push the neurons it connects to away from firing.' : 'Its spikes push the neurons it connects to toward firing.'}`));
    const ul = el('ul');
    ul.append(el('li', '', `${(S.data.edges.pre.filter((p) => p === neuron).length)} drawn outgoing synapses`));
    ul.append(el('li', '', `relative firing rate ${fmt(S.data.rate[neuron] * 100, 0)}% of the network's busiest`));
    tip.append(ul);
    if (S.run) tip.append(el('div', 't-live', `spiked ${S.neuronSpikes[neuron]}× in this run so far`));
  } else {
    tip.append(el('div', 't-role', reg.role));
    const ul = el('ul');
    reg.lines.forEach((l) => ul.append(el('li', '', l)));
    tip.append(ul);
    if (S.run) {
      const share = S.totalSpikes ? (100 * S.regionSpikes[r]) / S.totalSpikes : 0;
      tip.append(el('div', 't-live', `this run: ${S.regionSpikes[r].toLocaleString()} spikes (${fmt(share, 0)}% of all)`));
    }
  }
  tip.classList.remove('hidden');
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 10, ev.clientX + 16) + 'px';
  tip.style.top = Math.min(window.innerHeight - h - 10, ev.clientY + 16) + 'px';
}
const hideTip = () => $('tip').classList.add('hidden');

let pendingMove = null;
$('view').addEventListener('pointermove', (ev) => { pendingMove = ev; });
$('view').addEventListener('pointerleave', () => { pendingMove = null; view.setHover(-1); hideTip(); });
let downAt = null;
$('view').addEventListener('pointerdown', (ev) => { downAt = [ev.clientX, ev.clientY]; });
$('view').addEventListener('pointerup', (ev) => {
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 4) return;
  const hit = view.pick(ev.clientX, ev.clientY);
  if (hit) toggleFocus(hit.region);
  else if (view.focus >= 0) toggleFocus(view.focus);
});
function handleHover() {
  if (!pendingMove || !S.data) return;
  const ev = pendingMove;
  pendingMove = null;
  if (ev.buttons) { hideTip(); return; }
  const hit = view.pick(ev.clientX, ev.clientY);
  view.setHover(hit ? hit.region : -1);
  $('view').style.cursor = hit ? 'pointer' : '';
  if (hit) showTip(ev, hit.region, hit.neuron); else hideTip();
}

// ---------------------------------------------------------------------------
// input
// ---------------------------------------------------------------------------

function renderInputs() {
  const m = S.data.meta, box = $('input-fields');
  box.replaceChildren();
  $('drive').replaceChildren();
  $('drive-cap').classList.add('hidden');
  const vo = $('view-only');
  const interactive = m.interactive;
  $('btn-send').disabled = $('btn-random').disabled = !interactive;
  vo.classList.toggle('hidden', interactive);
  if (!interactive) {
    vo.replaceChildren(el('div', '', 'View only: a snapshot is a picture of the network, without the '
      + 'encoder and readout needed to answer inputs.'));
    if (m.paired_checkpoint) {
      const b = el('button', 'btn small', `Open its checkpoint (${m.paired_checkpoint.split(/[\\/]/).pop()})`);
      b.style.marginTop = '8px';
      b.onclick = () => open(m.paired_checkpoint);
      vo.append(b);
    }
    return;
  }
  m.features.forEach((f, i) => {
    const wrap = el('div', 'field');
    const lab = el('label');
    lab.append(el('span', '', f.name), el('span', '', `avg ${fmt(f.mean, 1)} · sd ${fmt(f.std, 1)}`));
    const pair = el('div', 'pair');
    const num = el('input');
    num.type = 'number';
    const integer = f.std >= 3;
    num.step = integer ? 1 : 0.01;
    num.value = integer ? Math.round(f.mean) : fmt(f.mean);
    num.id = 'in-' + i;
    const rng = el('input');
    rng.type = 'range';
    rng.min = f.mean - 2.5 * f.std; rng.max = f.mean + 2.5 * f.std;
    rng.step = integer ? 1 : f.std / 100;
    rng.value = num.value;
    rng.oninput = () => { num.value = rng.value; };
    num.oninput = () => { rng.value = num.value; };
    num.onkeydown = (e) => { if (e.key === 'Enter') send(); };
    pair.append(num, rng);
    wrap.append(lab, pair);
    box.append(wrap);
  });
}

async function send(values) {
  const m = S.data?.meta;
  if (!m?.interactive) return;
  const x = values || m.features.map((_, i) => parseFloat($('in-' + i).value));
  if (x.some((v) => !Number.isFinite(v))) { toast('enter a number'); return; }
  try {
    const run = await api('/api/present', { x });
    S.run = run;
    S.applied = 0;
    S.clock = -0.5;
    S.playing = true;
    S.estimates = [];
    resetCounts();
    view.resetActivity();
    $('scrub').max = run.frames.length + 2;
    renderDrive(run.drive);
    renderOutput(null);
    $('btn-play').textContent = '❚❚';
  } catch (e) { toast(e.message); }
}

function randomInput() {
  const vals = S.data.meta.features.map((f, i) => {
    let v = f.mean + (Math.random() * 2 - 1) * 1.7 * f.std;
    v = f.std >= 3 ? Math.round(v) : +v.toFixed(2);
    $('in-' + i).value = v;
    $('in-' + i).nextSibling.value = v;
    return v;
  });
  send(vals);
}

function renderDrive(drive) {
  const box = $('drive');
  box.replaceChildren();
  $('drive-cap').classList.toggle('hidden', drive.length > 64);
  if (drive.length > 64) return;
  drive.forEach((d, c) => {
    const b = el('div', 'ch');
    b.id = 'ch-' + c;
    b.style.height = `${Math.max(2, 26 * d)}px`;
    b.title = `input channel ${c}: drive ${fmt(d * 100, 0)}%`;
    box.append(b);
  });
}

// ---------------------------------------------------------------------------
// playback
// ---------------------------------------------------------------------------

function applyFrame(k) {
  const f = S.run.frames[k];
  view.inputs(f.c, k);                // input pulse arrives at k + 1
  view.spikes(f.s, k + 1);            // when its effect shows
  for (const i of f.s) {
    S.regionSpikes[S.data.region[i]]++;
    S.neuronSpikes[i]++;
  }
  S.totalSpikes += f.s.length;
  for (const c of f.c) {
    const b = $('ch-' + c);
    if (b) { b.classList.add('fire'); setTimeout(() => b.classList.remove('fire'), 120); }
  }
  S.estimates[k] = f.e;
  if (k === S.run.present_ticks - 1) view.outputFlash(k + 1.5);
}

function seek(t) {
  if (!S.run) return;
  const F = S.run.frames.length;
  t = Math.max(-0.5, Math.min(F + 2, t));
  view.resetActivity();
  resetCounts();
  S.estimates = [];
  const upto = Math.min(F - 1, Math.floor(t));
  for (let k = 0; k <= upto; k++) {
    const f = S.run.frames[k];
    for (const i of f.s) { S.regionSpikes[S.data.region[i]]++; S.neuronSpikes[i]++; }
    S.totalSpikes += f.s.length;
    S.estimates[k] = f.e;
  }
  for (let k = Math.max(0, upto - 12); k <= upto; k++) {
    view.inputs(S.run.frames[k].c, k);
    view.spikes(S.run.frames[k].s, k + 1);
  }
  if (upto >= S.run.present_ticks - 1) view.outputFlash(S.run.present_ticks + 0.5);
  S.applied = upto + 1;
  S.clock = t;
  renderOutput(upto);
  updateRegionBars();
}

function speedFromSlider(v) { return 0.5 * Math.pow(2000, v / 1000); }
function setSpeed() {
  S.speed = speedFromSlider(+$('speed').value);
  $('speed-label').textContent = `${S.speed < 10 ? S.speed.toFixed(1) : Math.round(S.speed)} ticks/s`;
  // flashes last ~0.25 s of screen time, but at least about one tick
  view.decay = Math.min(40, Math.max(0.8, S.speed * 0.25));
}

view.onFrame = (dt) => {
  handleHover();
  const run = S.run;
  if (S.playing) S.clock += dt * S.speed;
  if (run) {
    const F = run.frames.length;
    let changed = false;
    while (S.applied < F && S.applied <= S.clock) { applyFrame(S.applied++); changed = true; }
    if (changed) { renderOutput(S.applied - 1); updateRegionBars(); }
    $('scrub').value = Math.max(0, Math.min(F + 2, S.clock));
    $('tick-label').textContent = labelFor(Math.min(F - 1, Math.floor(S.clock)), S.clock > F + 2);
  }
  view.time = S.clock;
};

function labelFor(k, finished = false) {
  const run = S.run, P = run.present_ticks, F = run.frames.length;
  if (k < 0) return `tick 0 / ${F}`;
  const phase = finished ? 'done' : k < P ? 'input on' : 'resting (input off)';
  return `tick ${k + 1} / ${F} · ${phase}`;
}

// ---------------------------------------------------------------------------
// output
// ---------------------------------------------------------------------------

function renderOutput(k) {
  const run = S.run, val = $('out-value'), sub = $('out-sub'), st = $('out-state'), bars = $('out-bars');
  const spark = $('spark');
  const ctx = spark.getContext('2d');
  ctx.clearRect(0, 0, spark.width, spark.height);
  bars.replaceChildren();
  if (!run || k === null || k < 0) {
    val.textContent = '–';
    val.classList.add('prelim');
    sub.textContent = S.data?.meta.interactive ? 'send an input to see the answer' : '';
    st.textContent = '';
    return;
  }
  const P = run.present_ticks, done = k >= P - 1;
  const e = done ? run.final : run.frames[k].e;
  val.classList.toggle('prelim', !done);
  st.textContent = done ? 'answer' : 'running estimate';
  if (run.kind === 'classification') {
    val.textContent = `class ${e.class}`;
    sub.textContent = done ? `${fmt(e.probs[e.class] * 100, 0)}% confident` : `after ${k + 1} of ${P} ticks`;
    e.probs.forEach((p, c) => {
      const r = el('div', 'obar');
      const b = el('div', 'b');
      b.style.width = `${Math.max(1, p * 200)}px`;
      r.append(el('span', '', String(c).padStart(2)), b, el('span', '', `${fmt(p * 100, 0)}%`));
      bars.append(r);
    });
  } else {
    val.textContent = fmt(e.value, 2);
    sub.textContent = done ? `≈ ${Math.round(e.value)} · input ${run.input.map((v) => fmt(v, 2).replace(/\.00$/, '')).join(', ')}`
      : `after ${k + 1} of ${P} ticks: a preview from the spikes so far`;
    // sparkline of the running estimate
    const vals = S.estimates.slice(0, Math.min(k + 1, P)).map((x) => x?.value).filter((x) => x !== undefined);
    if (vals.length > 1) {
      const lo = Math.min(...vals, run.final.value), hi = Math.max(...vals, run.final.value);
      const W = spark.width, H = spark.height, pad = 6;
      const y = (v) => H - pad - ((v - lo) / Math.max(hi - lo, 1e-9)) * (H - 2 * pad);
      ctx.strokeStyle = 'rgba(255,255,255,.12)';
      ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(0, y(run.final.value)); ctx.lineTo(W, y(run.final.value)); ctx.stroke();
      ctx.setLineDash([]);
      const g = ctx.createLinearGradient(0, 0, W, 0);
      g.addColorStop(0, '#6ea8ff'); g.addColorStop(1, '#ffb547');
      ctx.strokeStyle = g; ctx.lineWidth = 2;
      ctx.beginPath();
      vals.forEach((v, i) => { const x = (i / (P - 1)) * W; i ? ctx.lineTo(x, y(v)) : ctx.moveTo(x, y(v)); });
      ctx.stroke();
    }
  }
}

// ---------------------------------------------------------------------------
// file picker
// ---------------------------------------------------------------------------

async function showPicker() {
  $('picker').classList.remove('hidden');
  const list = $('picker-list');
  list.replaceChildren(el('div', 'note', 'searching…'));
  try {
    const { files } = await api('/api/files');
    list.replaceChildren();
    if (!files.length) {
      list.append(el('div', 'note', 'No DSNA checkpoints or snapshots found near netforge. Train a DSNA model, or paste a path above.'));
      return;
    }
    const groups = new Map();
    for (const f of files) { if (!groups.has(f.dir)) groups.set(f.dir, []); groups.get(f.dir).push(f); }
    for (const [dir, fs] of groups) {
      const g = el('div', 'fgroup');
      g.append(el('div', 'dir', dir));
      fs.sort((a, b) => (a.kind === 'checkpoint' ? -1 : 0) - (b.kind === 'checkpoint' ? -1 : 0) || a.name.localeCompare(b.name));
      for (const f of fs.slice(0, 40)) {
        const row = el('div', 'file');
        const label = { checkpoint: 'checkpoint · interactive', live: 'live run', snapshot: 'snapshot' }[f.kind];
        row.append(el('span', 'k ' + f.kind, label), el('span', 'n', f.name),
          el('span', 'd', new Date(f.mtime * 1000).toLocaleString()));
        row.onclick = () => { $('picker').classList.add('hidden'); open(f.path); };
        g.append(row);
      }
      if (fs.length > 40) g.append(el('div', 'note', `…and ${fs.length - 40} more in this folder`));
      list.append(g);
    }
  } catch (e) { list.replaceChildren(el('div', 'note warn', e.message)); }
}

// ---------------------------------------------------------------------------
// wiring
// ---------------------------------------------------------------------------

$('btn-open').onclick = showPicker;
$('picker-close').onclick = () => $('picker').classList.add('hidden');
$('picker').onclick = (e) => { if (e.target.id === 'picker') $('picker').classList.add('hidden'); };
$('picker-go').onclick = () => {
  const p = $('picker-path').value.trim();
  if (p) { $('picker').classList.add('hidden'); open(p); }
};
$('picker-path').onkeydown = (e) => { if (e.key === 'Enter') $('picker-go').click(); };
$('btn-send').onclick = () => send();
$('btn-random').onclick = randomInput;
$('btn-regroup').onclick = async () => {
  loading('re-grouping…');
  try { loadData(await api('/api/regroup', {})); } catch (e) { toast(e.message); }
  loading(null);
};
$('btn-play').onclick = () => {
  if (S.run && !S.playing && S.clock >= S.run.frames.length + 2) seek(-0.5);
  S.playing = !S.playing;
  $('btn-play').textContent = S.playing ? '❚❚' : '▶';
};
$('btn-replay').onclick = () => { seek(-0.5); S.playing = true; $('btn-play').textContent = '❚❚'; };
$('scrub').oninput = () => {
  S.playing = false;
  $('btn-play').textContent = '▶';
  seek(+$('scrub').value);
};
$('speed').oninput = setSpeed;
for (const [id, opt] of [['t-edges', 'edges'], ['t-signals', 'signals'], ['t-shell', 'shell'],
  ['t-glow', 'glow'], ['t-rotate', 'rotate']]) {
  $(id).onchange = () => view.set(opt, $(id).checked);
}
document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (e.code === 'Space') { e.preventDefault(); $('btn-play').click(); }
  if (e.key === 'Escape') { $('picker').classList.add('hidden'); if (view.focus >= 0) toggleFocus(view.focus); }
});

setSpeed();
const initial = new URLSearchParams(location.search).get('open');
if (initial) open(initial); else showPicker();
