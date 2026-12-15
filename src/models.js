import { $, el, card, esc, pct } from './ui.js';

const METRICS = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'MCC'];
const PROTO = {
  cv10: '10-fold CV',
  'full-cohort': 'Whole cohort (includes training rows)',
  unsupervised: '10-fold CV, unsupervised',
};
const cache = new Map();
let model = '';

async function load(base, dataset) {
  if (!cache.has(dataset)) {
    const r = await fetch(`${base}models/${encodeURIComponent(dataset)}.json`);
    cache.set(dataset, r.ok ? await r.json() : null);
  }
  return cache.get(dataset);
}

export async function modelsTab({ base, dataset, goTo, isCurrent }) {
  const metrics = await load(base, dataset);
  if (!isCurrent()) return;
  if (!metrics) {
    const c = card('No classifiers for this dataset', 'Classifiers were trained only on Liver GSE14520_U133A (hepatocellular carcinoma versus normal tissue).');
    const b = el('button', 'btn'); b.textContent = 'Open Liver GSE14520_U133A'; b.onclick = () => goTo('Liver', 'Liver_GSE14520_U133A');
    c.appendChild(b);
    return;
  }
  const names = Object.keys(metrics);
  const sup = names.filter((n) => metrics[n].protocol === 'cv10').sort((a, b) => metrics[b].Recall - metrics[a].Recall);
  const rest = names.filter((n) => !sup.includes(n));
  const row = (n) => `<tr><th scope="row">${esc(n)}</th>${METRICS.map((m) => `<td>${metrics[n][m].toFixed(4)}</td>`).join('')}<td>${PROTO[metrics[n].protocol] || ''}</td></tr>`;
  const head = `<thead><tr><th scope="col">Model</th>${METRICS.map((m) => `<th scope="col">${m}</th>`).join('')}<th scope="col">Protocol</th></tr></thead>`;
  let c = card('Exploratory results on one CuMiDa cohort',
    'Single cohort (GSE14520_U133A), no independent validation, not for clinical use. Hyperparameters were chosen by maximum recall on the same cross-validation folds that are reported (no nested CV), so the scores are optimistic and the differences between models are small relative to that bias.');
  c.appendChild(el('div', 't-wrap', `<table><caption>Supervised classifiers, sorted by recall</caption>${head}<tbody>${sup.map(row).join('')}</tbody></table>`));
  if (rest.length) {
    c.appendChild(el('div', 't-wrap', `<table><caption>Not comparable with the table above</caption>${head}<tbody>${rest.map(row).join('')}</tbody></table>`));
    c.appendChild(el('p', 'note warn', 'SVM is scored on all 357 samples, including the rows used to fit it, so its numbers are not out-of-sample. KMeans is unsupervised: clusters are named after the majority class and it serves as a baseline.'));
  }

  c = card('Detailed analysis', 'Selected hyperparameters and confusion matrix.');
  const sel = el('select');
  names.forEach((n) => sel.appendChild(new Option(n, n)));
  if (!metrics[model]) model = sup[0] || names[0];
  sel.value = model;
  const body = el('div', 'grid2');
  const draw = () => {
    model = sel.value;
    const d = metrics[model];
    const [[tn, fp], [fn, tp]] = d['Confusion Matrix'];
    body.innerHTML = `<pre class="params">${esc(JSON.stringify(d.params, null, 2))}</pre>
      <div class="t-wrap"><table class="cm"><caption>Confusion matrix (rows: actual, columns: predicted)</caption>
      <thead><tr><td></td><th scope="col">Normal</th><th scope="col">HCC</th></tr></thead>
      <tbody><tr><th scope="row">Normal</th><td class="ok"><b>${tn}</b><small>true negative</small></td><td class="err"><b>${fp}</b><small>false positive</small></td></tr>
      <tr><th scope="row">HCC</th><td class="err"><b>${fn}</b><small>false negative</small></td><td class="ok"><b>${tp}</b><small>true positive</small></td></tr></tbody></table>
      <p class="note">HCC sensitivity: ${tp} of ${tp + fn} (${pct(tp / (tp + fn))}). Specificity: ${tn} of ${tn + fp} (${pct(tn / (tn + fp))}). MCC ranges from -1 to 1.</p></div>`;
  };
  sel.onchange = draw;
  const lab = el('label', '', 'Model'); lab.appendChild(sel);
  c.appendChild(lab); c.appendChild(body); draw();
}
