import Plotly from 'plotly.js-cartesian-dist-min';
import './style.css';
import { $, el, card, esc, pct } from './ui.js';
import { modelsTab } from './models.js';

const DATA = `${import.meta.env.BASE_URL}data/`;
const PALETTE = ['#7aa7ff', '#5ee0a0', '#ffb86b', '#ff7a90', '#c39bff', '#ffe066', '#6fd8e8', '#b3bcc9'];
const cache = new Map();
const PAGE = 12;
const state = {
  cancer: '', dataset: '', tab: 'samples', colorBy: 'class', probe: '',
  q: '0.05', minEffect: 0, dir: 'all', search: '', sortKey: 'q', sortAsc: true, page: 0, view: 'heat',
};
let index = {};
let ds = null;

// ---------- helpers ----------
const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const types = () => [...new Set(ds.types)];
const colorOf = (t) => PALETTE[types().indexOf(t) % PALETTE.length];
const idx = (t) => ds.types.map((v, i) => (v === t ? i : -1)).filter((i) => i >= 0);
const pick = (arr, ii) => ii.map((i) => arr[i]);
const exprOf = (probe) => { const i = ds.exprGenes.indexOf(probe); return i < 0 ? null : ds.expr[i]; };
const fmtQ = (q) => (q < 0.001 ? q.toExponential(1) : q.toFixed(3));

function robustOutliers(v) {
  const m = median(v), mad = median(v.map((x) => Math.abs(x - m))) * 1.4826 || 1e-9;
  return v.map((x) => Math.abs(x - m) / mad > 3.5);
}

const AX = { gridcolor: 'rgba(255,255,255,.07)', zerolinecolor: 'rgba(255,255,255,.14)', linecolor: 'rgba(255,255,255,.14)' };
const baseLayout = (extra = {}) => ({
  margin: { t: 20, r: 20, b: 50, l: 60 },
  font: { family: 'ui-sans-serif, -apple-system, Inter, system-ui, sans-serif', size: 12, color: '#c8ced7' },
  paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
  legend: { bgcolor: 'rgba(0,0,0,0)' },
  ...extra,
  xaxis: { ...AX, ...(extra.xaxis || {}) },
  yaxis: { ...AX, ...(extra.yaxis || {}) },
});
const cfg = { responsive: true, displaylogo: false };

function plotIn(c, h, label) { const p = el('div', 'plot'); if (label) { p.setAttribute('role', 'img'); p.setAttribute('aria-label', label); } if (h) p.style.height = `${h}px`; c.appendChild(p); return p; }
function segmented(options, current, onPick) {
  const d = el('div', 'seg small');
  options.forEach(([v, label]) => {
    const b = el('button'); b.textContent = label; b.setAttribute('aria-selected', v === current); b.onclick = () => onPick(v); d.appendChild(b);
  });
  return d;
}
function download(name, text, mime = 'text/csv') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: mime }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------- contrast / DE ----------
function deRows() {
  const d = ds.de, c = ds.contrast;
  return d.probes.map((probe, i) => {
    const effect = d.effect[i];
    const high = c.mode === 'pair' ? (effect >= 0 ? c.b : c.a) : c.classes[d.hi[i]];
    return { probe, effect, q: d.q[i], high, hasExpr: !!d.hasExpr[i], rank: i + 1 };
  });
}
const effectLabel = () => (ds.contrast.mode === 'pair'
  ? `Mean(${ds.contrast.b}) minus mean(${ds.contrast.a}), same units as the data (log2 scale, so a log2 fold change)`
  : 'Mean of the highest class minus mean of all other samples, same units as the data');
const testLabel = () => (ds.contrast.mode === 'pair' ? "Welch's t-test" : 'one-way ANOVA');

function filteredRows() {
  const qmax = state.q === 'any' ? Infinity : +state.q;
  const s = state.search.trim().toLowerCase();
  let rows = deRows().filter((r) => r.q < qmax && Math.abs(r.effect) >= state.minEffect);
  if (state.dir !== 'all') rows = rows.filter((r) => r.high === state.dir);
  if (s) rows = rows.filter((r) => r.probe.toLowerCase().includes(s));
  const k = state.sortKey, sign = state.sortAsc ? 1 : -1;
  rows.sort((x, y) => (typeof x[k] === 'string' ? x[k].localeCompare(y[k]) : (x[k] - y[k]) || (x.rank - y.rank)) * sign);
  return rows;
}

// ---------- Samples tab ----------
function samplesTab() {
  const ts = types(), n = ds.samples.length;
  const counts = ts.map((t) => idx(t).length);
  const ratio = Math.max(...counts) / Math.min(...counts);
  const head = card('Dataset at a glance', state.dataset);
  const cdesc = ds.contrast.mode === 'pair'
    ? `Contrast: <b>${esc(ds.contrast.b)}</b> (n = ${counts[ts.indexOf(ds.contrast.b)]}) versus <b>${esc(ds.contrast.a)}</b> (n = ${counts[ts.indexOf(ds.contrast.a)]}), Welch's t-test.`
    : `Contrast: one-way ANOVA across ${ts.length} classes (${ts.map((t, i) => `${esc(t)} n = ${counts[i]}`).join(', ')}).`;
  head.insertAdjacentHTML('beforeend', `<p>${cdesc}</p><div class="facts">
      <div class="fact"><b>${n}</b><span>Samples</span></div>
      <div class="fact"><b>${ds.nGenes.toLocaleString()}</b><span>Probes</span></div>
      <div class="fact"><b>${ts.length}</b><span>Classes</span></div>
      <div class="fact"><b>${ratio.toFixed(1)}:1</b><span>Largest / smallest class</span></div>
      <div class="fact"><b>${ds.nSignificant.toLocaleString()}</b><span>Probes with q &lt; 0.05</span></div></div>
    <div class="badges">${ts.map((t, i) => `<div class="badge"><i style="background:${colorOf(t)}"></i>${esc(t)}<b>${counts[i]}</b></div>`).join('')}</div>`);

  // Embedding
  const emb = card('Sample embedding (UMAP)', 'Each point is a sample. Use the lasso or box tool to select samples and list their IDs. Embeddings show neighbourhoods, not distances between clusters.');
  const tl = el('div', 'tools');
  const lab = el('label', '', 'Color by');
  const sel = el('select');
  const hasProbe = !!exprOf(state.probe);
  sel.innerHTML = `<option value="class">Class</option><option value="qc">QC outliers</option>${hasProbe ? `<option value="probe">Probe ${state.probe}</option>` : ''}`;
  sel.value = state.colorBy === 'probe' && !hasProbe ? 'class' : state.colorBy;
  sel.onchange = () => { state.colorBy = sel.value; render(); };
  lab.appendChild(sel); tl.appendChild(lab);
  emb.appendChild(tl);
  const plot = plotIn(emb, 480, `UMAP scatter plot of the ${ds.samples.length} samples of ${state.dataset}. Classes: ${types().join(', ')}. Samples of the same class tend to sit close together.`);
  const c = ds.umap;
  const axes = ['UMAP 1', 'UMAP 2'];
  const out = robustOutliers(ds.qc.median);
  const outIdx = out.map((o, i) => (o ? i : -1)).filter((i) => i >= 0);
  let traces;
  if (sel.value === 'class' || sel.value === 'qc') {
    traces = ts.map((t) => {
      const ii = idx(t);
      return { type: 'scatter', mode: 'markers', name: t, customdata: ii, x: ii.map((i) => c[i][0]), y: ii.map((i) => c[i][1]),
        text: pick(ds.samples, ii), hovertemplate: '%{text}<extra>' + t + '</extra>',
        marker: { color: colorOf(t), size: 9, line: sel.value === 'qc' ? { color: ii.map((i) => (out[i] ? '#fff' : 'rgba(0,0,0,0)')), width: 2 } : undefined } };
    });
  } else {
    traces = [{ type: 'scatter', mode: 'markers', customdata: ds.samples.map((_, i) => i), x: c.map((p) => p[0]), y: c.map((p) => p[1]),
      text: ds.samples.map((s, i) => `${s}<br>${ds.types[i]}`), hovertemplate: '%{text}<extra></extra>',
      marker: { color: exprOf(state.probe), colorscale: 'Viridis', size: 9, showscale: true, colorbar: { title: state.probe, tickfont: { color: '#c8ced7' } } } }];
  }
  Plotly.newPlot(plot, traces, baseLayout({ xaxis: { title: axes[0] }, yaxis: { title: axes[1] }, dragmode: 'lasso' }), cfg);
  const selBox = el('div', 'sel');
  emb.appendChild(selBox);
  const showSel = (pts) => {
    if (!pts || !pts.length) { selBox.innerHTML = ''; return; }
    const ids = pts.map((p) => ds.samples[p.customdata]);
    selBox.innerHTML = `<b>${ids.length}</b> samples selected <button class="btn" id="copySel">Copy IDs</button><code>${esc(ids.join(', '))}</code>`;
    $('copySel').onclick = () => navigator.clipboard.writeText(ids.join('\n'));
  };
  plot.on('plotly_selected', (e) => showSel(e && e.points));
  plot.on('plotly_deselect', () => showSel(null));

  // QC
  const qc = card('Sample quality control', `Median and interquartile range of expression across all ${ds.nGenes.toLocaleString()} probes, per sample. Samples whose median is more than 3.5 robust standard deviations (MAD) from the dataset median are flagged as candidates for inspection, not as proven failures.`);
  if (outIdx.length) qc.insertAdjacentHTML('beforeend', `<p class="flag">${outIdx.length} flagged: ${esc(outIdx.map((i) => ds.samples[i]).join(', '))}</p>`);
  else qc.insertAdjacentHTML('beforeend', '<p>No sample flagged.</p>');
  const qp = plotIn(qc, 380, 'Scatter plot of median expression against interquartile range for each sample. Outliers are marked in the sample table below the chart.');
  const miss = ds.qc.missing.some((v) => v > 0);
  const qtraces = ts.map((t) => {
    const ii = idx(t);
    return { type: 'scatter', mode: 'markers', name: t, x: pick(ds.qc.median, ii), y: pick(ds.qc.iqr, ii), text: pick(ds.samples, ii),
      hovertemplate: '%{text}<br>median %{x}<br>IQR %{y}<extra>' + t + '</extra>',
      marker: { color: colorOf(t), size: 9, line: { color: ii.map((i) => (out[i] ? '#fff' : 'rgba(0,0,0,0)')), width: 2 } } };
  });
  Plotly.newPlot(qp, qtraces, baseLayout({ xaxis: { title: 'Median expression' }, yaxis: { title: 'Interquartile range' } }), cfg);
  if (miss) qc.insertAdjacentHTML('beforeend', '<p class="flag">Some samples have missing values; they were imputed with the dataset median for the analyses.</p>');
}

// ---------- Genes tab ----------
function genesTab() {
  const root = $('charts');
  const rows0 = deRows();
  if (!rows0.some((r) => r.probe === state.probe)) state.probe = (rows0.find((r) => r.hasExpr) || rows0[0]).probe;

  const ctl = card('Differential expression', `${testLabel()} on all ${ds.nGenes.toLocaleString()} probes, Benjamini-Hochberg adjusted. The ${ds.de.probes.length.toLocaleString()} most significant probes are listed. Effect: ${effectLabel()}.`);
  const tools = el('div', 'tools');
  const dirClasses = ds.contrast.mode === 'pair' ? [ds.contrast.b, ds.contrast.a] : ds.contrast.classes;
  const dirOpts = `<option value="all">Any class</option>${dirClasses.map((c) => `<option value="${esc(c)}">Higher in ${esc(c)}</option>`).join('')}`;
  tools.innerHTML = `
    <label class="grow">Search probe<input id="fSearch" placeholder="e.g. 1007_s_at" autocomplete="off" spellcheck="false" value="${state.search}"></label>
    <label>Max q<select id="fQ"><option value="any">Any</option><option value="0.05">0.05</option><option value="0.01">0.01</option><option value="0.001">0.001</option></select></label>
    <label>Min |effect|<input id="fEff" type="number" min="0" step="0.1" value="${state.minEffect}"></label>
    <label>Direction<select id="fDir">${dirOpts}</select></label>
    <button class="btn push" id="csv">↓ Download CSV</button>`;
  ctl.appendChild(tools);
  tools.querySelector('#fQ').value = state.q;
  tools.querySelector('#fDir').value = state.dir;
  const info = el('p', '', '');
  ctl.appendChild(info);
  if (!ds.nSignificant) {
    const minq = Math.min(...ds.de.q);
    ctl.insertAdjacentHTML('beforeend', `<p class="flag">No probe reaches q &lt; 0.05 in this dataset after correcting for ${ds.nGenes.toLocaleString()} tests (smallest q = ${fmtQ(minq)}). This is a result, not an error: differences between classes are too small for this sample size. The list below is ranked by q, then by raw p, and is exploratory only.</p>`);
  } else if (ds.nSignificant > ds.de.probes.length) {
    ctl.insertAdjacentHTML('beforeend', `<p class="flag">${ds.nSignificant.toLocaleString()} probes reach q &lt; 0.05, but only the ${ds.de.probes.length.toLocaleString()} most significant are listed and downloadable.</p>`);
  }

  const grid = el('div', 'cols2');
  root.appendChild(grid);
  const tcard = card('Probes', 'Click a row to inspect that probe. Click a column header to sort.', grid);
  const tableHost = el('div'); tcard.appendChild(tableHost);
  const vcard = card('Top probes', '', grid);
  const vdesc = el('p', '', '');
  const vseg = el('div');
  vcard.appendChild(vdesc);
  vcard.appendChild(vseg);
  const vplot = plotIn(vcard, 460, `Chart of the most significant probes of ${state.dataset}, shown as a heatmap or a volcano plot (effect size against significance). The probes table lists the same probes as text.`);
  const pcard = card('', '');
  const pplot = el('div');
  pcard.appendChild(pplot);

  const refresh = () => {
    const rows = filteredRows();
    const pages = Math.max(1, Math.ceil(rows.length / PAGE));
    state.page = Math.min(state.page, pages - 1);
    info.textContent = `${rows.length.toLocaleString()} of ${ds.de.probes.length.toLocaleString()} listed probes match the filters. The CSV contains exactly these rows.`;
    const view = rows.slice(state.page * PAGE, state.page * PAGE + PAGE);
    const arrow = (k) => (state.sortKey === k ? (state.sortAsc ? ' ↑' : ' ↓') : '');
    tableHost.innerHTML = `<div class="t-wrap"><table class="t"><thead><tr>
      <th data-k="rank">#${arrow('rank')}</th><th data-k="probe">Probe${arrow('probe')}</th><th data-k="effect">Effect${arrow('effect')}</th>
      <th data-k="q">q${arrow('q')}</th><th data-k="high">Higher in${arrow('high')}</th><th title="Per-sample expression is stored for the most significant probes only">Profile</th></tr></thead><tbody>
      ${view.map((r) => `<tr class="row${r.probe === state.probe ? ' on' : ''}" data-p="${esc(r.probe)}"><td class="dim">${r.rank}</td><td>${esc(r.probe)}</td>
        <td class="${r.effect > 0 ? 'up' : 'down'}">${r.effect > 0 ? '+' : ''}${r.effect.toFixed(2)}</td><td>${fmtQ(r.q)}</td><td>${esc(r.high)}</td>
        <td>${r.hasExpr ? 'yes' : '<span class="dim">n/a</span>'}</td></tr>`).join('') || '<tr><td colspan="6" class="dim">No probe matches.</td></tr>'}
      </tbody></table></div>
      <div class="pager"><button id="prev" ${state.page === 0 ? 'disabled' : ''}>← prev</button><span>page ${state.page + 1} / ${pages}</span><button id="next" ${state.page >= pages - 1 ? 'disabled' : ''}>next →</button></div>`;
    tableHost.querySelectorAll('th[data-k]').forEach((th) => (th.onclick = () => {
      const k = th.dataset.k; state.sortAsc = state.sortKey === k ? !state.sortAsc : true; state.sortKey = k; state.page = 0; refresh();
    }));
    tableHost.querySelectorAll('tr.row').forEach((tr) => (tr.onclick = () => selectProbe(tr.dataset.p)));
    tableHost.querySelector('#prev').onclick = () => { state.page--; refresh(); };
    tableHost.querySelector('#next').onclick = () => { state.page++; refresh(); };
    csvRows = rows;
  };
  let csvRows = [];

  const heat = () => {
    const rows = filteredRows().filter((r) => r.hasExpr).slice(0, 30);
    if (!rows.length) { vplot.innerHTML = '<p class="dim" style="padding:40px 0;text-align:center">No filtered probe has stored per-sample expression.</p>'; return; }
    const order = types().flatMap(idx), ts = types();
    const z = rows.map((r) => { const v = exprOf(r.probe), m = v.reduce((a, b) => a + b, 0) / v.length, sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) || 1; return order.map((i) => (v[i] - m) / sd); });
    const xs = order.map((i) => ds.samples[i]);
    Plotly.react(vplot, [
      { type: 'heatmap', z, x: xs, y: rows.map((r) => r.probe), colorscale: 'RdBu', reversescale: true, zmid: 0, zmin: -3, zmax: 3, hovertemplate: '%{y}<br>%{x}<br>z=%{z:.2f}<extra></extra>', colorbar: { tickfont: { color: '#c8ced7' }, thickness: 10 } },
      { type: 'heatmap', z: [order.map((i) => ts.indexOf(ds.types[i]))], x: xs, yaxis: 'y2', showscale: false, hoverinfo: 'skip',
        colorscale: ts.map((t, i) => [ts.length > 1 ? i / (ts.length - 1) : 0, colorOf(t)]), zmin: 0, zmax: Math.max(ts.length - 1, 1) },
    ], baseLayout({ margin: { t: 10, r: 10, b: 20, l: 90 }, xaxis: { showticklabels: false, ticks: '' },
      yaxis: { domain: [0, 0.94], autorange: 'reversed', type: 'category', tickfont: { size: 10 } },
      yaxis2: { domain: [0.96, 1], showticklabels: false, ticks: '', anchor: 'x' } }), cfg);
  };

  const volcano = () => {
    const d = deRows(), sel = d.find((r) => r.probe === state.probe);
    const nl = (q) => -Math.log10(Math.max(q, 1e-300));
    const pr = Plotly.react(vplot, [
      { type: 'scattergl', mode: 'markers', x: d.map((r) => r.effect), y: d.map((r) => nl(r.q)), text: d.map((r) => r.probe), customdata: d.map((r) => r.probe),
        hovertemplate: '%{text}<br>effect %{x:.2f}<br>-log10 q %{y:.2f}<extra></extra>',
        marker: { size: 5, color: d.map((r) => (r.q < 0.05 ? (r.effect > 0 ? '#ff7a90' : '#7aa7ff') : '#6d7785')), opacity: 0.75 } },
      sel ? { type: 'scatter', mode: 'markers', x: [sel.effect], y: [nl(sel.q)], hoverinfo: 'skip', marker: { size: 13, color: 'rgba(0,0,0,0)', line: { color: '#ffb86b', width: 2 } } } : {},
    ], baseLayout({ showlegend: false, xaxis: { title: ds.contrast.mode === 'pair' ? `Effect: ${ds.contrast.b} minus ${ds.contrast.a} (log2 FC)` : 'Effect: highest class mean minus rest' }, yaxis: { title: ds.contrast.mode === 'pair' ? '-log10 q' : '-log10 q (global ANOVA)' },
      shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1.301, y1: 1.301, line: { color: '#ffb86b', dash: 'dash', width: 1 } }] }), cfg);
    if (!bound) pr.then(() => { bound = true; vplot.on('plotly_click', (e) => { const p = e.points[0].customdata; if (p) selectProbe(p); }); });
  };
  let bound = false;

  const probeCard = () => {
    const r = deRows().find((x) => x.probe === state.probe);
    pcard.innerHTML = `<h3>Probe ${state.probe}</h3><p>Effect ${r ? (r.effect > 0 ? '+' : '') + r.effect.toFixed(2) : ''}, q = ${r ? fmtQ(r.q) : ''}. Expression by class, all samples shown.</p>`;
    const v = exprOf(state.probe);
    if (!v) { pcard.insertAdjacentHTML('beforeend', `<p class="flag">Per-sample expression is stored only for the ${ds.exprGenes.length} most significant probes, and this one is ranked lower.</p>`); return; }
    const p = plotIn(pcard, 400, `Expression of probe ${state.probe} by class, one violin per class with all samples shown.`);
    Plotly.newPlot(p, types().map((t) => ({ type: 'violin', name: t, y: pick(v, idx(t)), box: { visible: true }, points: 'all', jitter: 0.4, meanline: { visible: false },
      text: pick(ds.samples, idx(t)), line: { color: colorOf(t) }, fillcolor: colorOf(t), opacity: 0.7 })),
      baseLayout({ yaxis: { title: 'Expression (log2)' }, showlegend: false }), cfg);
  };

  const right = () => {
    vseg.innerHTML = '';
    vseg.appendChild(segmented([['heat', 'Heatmap'], ['volcano', 'Volcano']], state.view, (v) => { state.view = v; right(); }));
    vdesc.textContent = state.view === 'heat'
      ? 'Standardised expression of the first 30 filtered probes that have stored profiles, samples grouped by class (strip on top). Probes were chosen using the class labels, so separation here is expected by construction.'
      : 'Effect against significance for all listed probes. Dashed line: q = 0.05. Only probes below the line are significant.';
    Plotly.purge(vplot); vplot.innerHTML = ''; bound = false;
    if (state.view === 'heat') heat(); else volcano();
  };

  function selectProbe(p) { state.probe = p; refresh(); if (state.view === 'volcano') volcano(); probeCard(); writeHash(); }

  tools.querySelector('#fSearch').oninput = (e) => { state.search = e.target.value; state.page = 0; refresh(); right(); };
  tools.querySelector('#fQ').onchange = (e) => { state.q = e.target.value; state.page = 0; refresh(); right(); };
  tools.querySelector('#fEff').oninput = (e) => { state.minEffect = +e.target.value || 0; state.page = 0; refresh(); right(); };
  tools.querySelector('#fDir').onchange = (e) => { state.dir = e.target.value; state.page = 0; refresh(); right(); };
  tools.querySelector('#csv').onclick = () => {
    const head = `probe,effect,q,higher_in,rank\n`;
    download(`${state.dataset}_differential_expression.csv`, head + csvRows.map((r) => `${r.probe},${r.effect},${r.q},${r.high},${r.rank}`).join('\n'));
  };
  refresh(); right(); probeCard();
}

// ---------- state / UI ----------
function render() {
  if (!ds) return;
  $('charts').innerHTML = '';
  document.querySelectorAll('#tabs button').forEach((b) => b.setAttribute('aria-selected', b.dataset.tab === state.tab));
  $('title').textContent = state.dataset;
  if (!state.probe) state.probe = ds.de.probes[0];
  if (state.tab === 'models') {
    const token = loadToken;
    modelsTab({ base: DATA, dataset: state.dataset, isCurrent: () => token === loadToken && state.tab === 'models',
      goTo: (c, d) => { $('cancer').value = c; onCancer(d); } });
  } else (state.tab === 'genes' ? genesTab : samplesTab)();
  writeHash();
}

function writeHash() {
  const p = new URLSearchParams({ ct: state.cancer, ds: state.dataset, tab: state.tab, probe: state.probe });
  history.replaceState(null, '', '#' + p.toString());
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { ct: p.get('ct'), ds: p.get('ds'), tab: p.get('tab'), probe: p.get('probe') };
}
function fillSelect(e, options) { e.innerHTML = options.map((o) => `<option>${o}</option>`).join(''); }

let loadToken = 0;
async function loadDataset() {
  const token = ++loadToken;
  const cancer = $('cancer').value, dataset = $('dataset').value;
  ds = null;
  $('charts').innerHTML = '<div class="loading">Loading dataset...</div>';
  $('error').hidden = true;
  $('title').textContent = dataset;
  try {
    const url = `${DATA}${encodeURIComponent(cancer)}/${encodeURIComponent(dataset)}.json`;
    if (!cache.has(url)) {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
      const json = await r.json();
      cache.set(url, json);
    }
    if (token !== loadToken) return; // a newer selection superseded this response
    ds = cache.get(url);
    state.cancer = cancer; state.dataset = dataset;
    state.page = 0; state.search = ''; state.minEffect = 0; state.dir = 'all'; state.colorBy = 'class';
    state.q = ds.nSignificant ? '0.05' : 'any';
    state.view = ds.nSignificant ? 'volcano' : 'heat';
    if (!ds.de.probes.includes(state.probe)) state.probe = '';
    $('summary').innerHTML = `<li><b>Type</b>${esc(cancer)}</li><li><b>Samples</b>${ds.samples.length}</li><li><b>Probes</b>${ds.nGenes.toLocaleString()}</li>`;
    const p = ds.params;
    $('methodsBody').innerHTML = `
      <p>The UMAP embedding is precomputed on all ${ds.nGenes.toLocaleString()} probes (standardised, first ${p.prePca} principal components): UMAP with ${p.nNeighbors} neighbors and min_dist ${p.minDist}. They preserve local neighbourhoods, not distances between clusters.</p>
      <p>Differential expression: ${testLabel()} over all probes, Benjamini-Hochberg adjusted over all ${ds.nGenes.toLocaleString()} probes. ${ds.contrast.mode === 'pair' ? `Contrast: ${esc(ds.contrast.b)} versus ${esc(ds.contrast.a)}.` : 'With more than two classes the q-value is the global ANOVA q (any class differs). The effect is the highest class mean against all other samples, so it does not identify which pair of classes differs.'} Batch and pairing are not modelled.</p>
      <p>Expression values are assumed to be on a log2 scale (observed range about 2 to 15), so the effect is a log2 fold change. Per-sample profiles are stored for the ${ds.exprGenes.length} most significant probes only; probe IDs are platform identifiers, not gene symbols.</p>`;
    render();
  } catch (e) {
    if (token !== loadToken) return;
    $('charts').innerHTML = '';
    const box = el('div', 'card', `<h3>Could not load this dataset</h3><p>${esc(e.message)}</p>`);
    const b = el('button', 'btn'); b.textContent = 'Try again'; b.onclick = loadDataset; box.appendChild(b);
    $('charts').appendChild(box);
  }
}

function onCancer(keepDataset) {
  const list = index[$('cancer').value] || [];
  fillSelect($('dataset'), list);
  if (keepDataset && list.includes(keepDataset)) $('dataset').value = keepDataset;
  loadDataset();
}

async function init() {
  try {
    index = await (await fetch(`${DATA}index.json`)).json();
  } catch (e) {
    $('error').hidden = false;
    $('error').textContent = `Could not load dataset index: ${e.message}`;
    return;
  }
  fillSelect($('cancer'), Object.keys(index).filter((k) => index[k].length));
  const h = readHash();
  if (h.ct && index[h.ct]) $('cancer').value = h.ct;
  if (['samples', 'genes', 'models'].includes(h.tab)) state.tab = h.tab;
  if (h.probe) state.probe = h.probe;
  $('cancer').addEventListener('change', () => onCancer());
  $('dataset').addEventListener('change', loadDataset);
  $('tabs').addEventListener('click', (e) => { const t = e.target.dataset.tab; if (t) { state.tab = t; render(); } });
  onCancer(h.ds);
}
init();
