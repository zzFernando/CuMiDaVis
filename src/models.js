import { $, el, card, esc, pct } from './ui.js';

const METRICS = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'MCC', 'ROC AUC'];
const cache = new Map();
let model = '';

async function load(base, dataset) {
  if (!cache.has(dataset)) {
    const r = await fetch(`${base}models/${encodeURIComponent(dataset)}.json`);
    cache.set(dataset, r.ok ? await r.json() : null);
  }
  return cache.get(dataset);
}

async function loadExternal(base, dataset) {
  const key = `${dataset}.external`;
  if (!cache.has(key)) {
    const r = await fetch(`${base}models/${encodeURIComponent(key)}.json`);
    cache.set(key, r.ok ? await r.json() : null);
  }
  return cache.get(key);
}

export async function modelsTab({ base, dataset, goTo, isCurrent }) {
  const [metrics, ext] = await Promise.all([load(base, dataset), loadExternal(base, dataset)]);
  if (!isCurrent()) return;
  if (!metrics) {
    const c = card('No classifiers for this dataset', 'Classifiers were trained only on Liver GSE14520_U133A (hepatocellular carcinoma versus normal tissue).');
    const b = el('button', 'btn'); b.textContent = 'Open Liver GSE14520_U133A'; b.onclick = () => goTo('Liver', 'Liver_GSE14520_U133A');
    c.appendChild(b);
    return;
  }
  const names = Object.keys(metrics);
  const unsup = names.filter((n) => metrics[n].protocol.includes('unsupervised'));
  const sup = names.filter((n) => !unsup.includes(n)).sort((a, b) => metrics[b]['MCC'] - metrics[a]['MCC']);
  const cell = (n, m) => `<td>${metrics[n][m].toFixed(3)} <small>± ${metrics[n].std[m].toFixed(3)}</small></td>`;
  const row = (n) => `<tr><th scope="row">${esc(n)}</th>${METRICS.map((m) => cell(n, m)).join('')}</tr>`;
  const head = `<thead><tr><th scope="col">Model</th>${METRICS.map((m) => `<th scope="col">${m}</th>`).join('')}</tr></thead>`;
  let c = card('Exploratory results on one CuMiDa cohort',
    'Single cohort (GSE14520_U133A), not for clinical use. All models share one protocol: nested cross-validation, with a stratified 10-fold outer loop for reporting and a 5-fold inner loop for hyperparameters (selected by F1 on the outer training part only). Scaling and PCA are fitted inside each training fold. Values are the mean ± standard deviation over the 10 outer folds. ROC AUC uses continuous scores.');
  c.appendChild(el('div', 't-wrap', `<table><caption>Supervised classifiers, sorted by MCC</caption>${head}<tbody>${sup.map(row).join('')}</tbody></table>`));
  if (unsup.length) {
    c.appendChild(el('div', 't-wrap', `<table><caption>Unsupervised baseline</caption>${head}<tbody>${unsup.map(row).join('')}</tbody></table>`));
    c.appendChild(el('p', 'note', 'K-Means never sees labels when clustering; each cluster is named after its majority class in the training fold.'));
  }
  c.appendChild(el('p', 'note', 'With 357 samples, differences of about one standard deviation between models should not be read as a ranking.'));

  if (ext) externalCard(ext, sup.concat(unsup));

  c = card('Detailed analysis', 'Most frequently selected hyperparameters and the confusion matrix pooled over the outer test folds.');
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

function externalCard(ext, names) {
  const cohorts = Object.keys(ext[names[0]]).filter((k) => k !== 'params');
  const c = card('External validation on independent cohorts',
    'Each model is refitted on the whole GSE14520_U133A cohort (hyperparameters from 5-fold CV) and scored on other studies measured on the same probes. "As is" uses the training scaler; "per-cohort" standardises each test cohort by its own mean and standard deviation, which removes a global shift between studies. Class balance and size differ between cohorts, so read specificity next to recall.');
  const sel = el('select');
  cohorts.forEach((k) => sel.appendChild(new Option(k, k)));
  const body = el('div');
  const draw = () => {
    const k = sel.value;
    const rows = names.map((n) => ['as_is', 'cohort_standardised'].map((v) => {
      const m = ext[n][k][v];
      const [[tn, fp], [fn, tp]] = m['Confusion Matrix'];
      return `<tr><th scope="row">${esc(n)}</th><td>${v === 'as_is' ? 'as is' : 'per-cohort'}</td><td>${m.Accuracy.toFixed(3)}</td><td>${m.Recall.toFixed(3)}</td><td>${m.Specificity.toFixed(3)}</td><td>${m.MCC.toFixed(3)}</td><td>${Number.isNaN(m['ROC AUC']) ? '' : m['ROC AUC'].toFixed(3)}</td><td>${tp} / ${tp + fn}; ${tn} / ${tn + fp}</td></tr>`;
    }).join('')).join('');
    body.innerHTML = `<div class="t-wrap"><table><caption>Cohort ${esc(k)}</caption><thead><tr><th scope="col">Model</th><th scope="col">Scaling</th><th scope="col">Accuracy</th><th scope="col">Recall</th><th scope="col">Specificity</th><th scope="col">MCC</th><th scope="col">ROC AUC</th><th scope="col">HCC correct; normal correct</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  };
  sel.onchange = draw;
  const lab = el('label', '', 'Test cohort'); lab.appendChild(sel);
  c.appendChild(lab); c.appendChild(body); draw();
  c.appendChild(el('p', 'note warn', 'Most models do not transfer: trained on one study, they assign nearly every sample of another study to a single class (recall 1.0 with specificity 0.0, or the reverse), even when ROC AUC stays high, which means the ranking carries signal but the decision threshold is tied to the training study. Per-cohort standardisation is not a fix: it can remove class signal when a cohort is imbalanced. Any use beyond exploration would need cross-study normalisation and threshold recalibration.'));
}
