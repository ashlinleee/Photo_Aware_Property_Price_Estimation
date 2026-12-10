const $ = s => document.querySelector(s);
const usd = v => '$' + Math.round(v).toLocaleString('en-US');
const pct = v => (v * 100).toFixed(1) + '%';
const COLORS = ['#c4532d', '#2f5d62', '#d9a441', '#7a8b6f', '#8a5a83'];
let R = null; const charts = {};
Chart.defaults.font.family = 'Inter'; Chart.defaults.color = '#6f6a62';

function toast(msg) { const t = $('#toast'); t.textContent = msg; t.style.display = 'block'; setTimeout(() => t.style.display = 'none', 4000); }
function chart(id, cfg) { charts[id]?.destroy(); charts[id] = new Chart($('#' + id), cfg); }
function table(cols, rows, bestIdx = -1) {
  return `<table><thead><tr>${cols.map(c => `<th class="${c.num ? 'num' : ''}">${c.h}</th>`).join('')}</tr></thead><tbody>${rows.map((r, i) =>
    `<tr class="${i === bestIdx ? 'best' : ''}">${cols.map(c => `<td class="${c.num ? 'num' : ''}">${c.f(r)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
const signed = (v, f) => `<span class="${v > 0 ? 'pos' : v < 0 ? 'neg' : ''}">${v > 0 ? '+' : ''}${f(v)}</span>`;

document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button, .tab').forEach(e => e.classList.remove('active'));
  b.classList.add('active'); $('#' + b.dataset.tab).classList.add('active');
});

async function init() {
  try {
    const h = await (await fetch('/api/health')).json();
    $('#health').textContent = h.artifacts ? '● API online · models loaded' : '● API online · run training';
    R = await (await fetch('/api/results')).json();
  } catch (e) { $('#health').textContent = '● API offline'; toast('Could not load results: ' + e.message); return; }
  overview(); fe(); lasso('random'); cvTab(); buildForm();
}

function overview() {
  const t = R.tabular, ph = t.photo;
  const best = [...t.interactions].sort((a, b) => a.rmse - b.rmse)[0];
  const rnd = ph.find(p => p.linkage === 'random' && p.model === 'GradientBoosting');
  $('#kpis').innerHTML = [
    [usd(best.rmse), `Best holdout RMSE · ${best.model}`], [best.r2.toFixed(3), 'Best holdout R²'],
    [signed(rnd.gain_rmse, usd), 'Photo gain (random link, GBR)'], [pct(R.cv.classifier.test_acc), 'CV test accuracy (int/ext)']
  ].map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('');
  const labels = ph.map(p => `${p.model} · ${p.linkage}`);
  chart('gainChart', { type: 'bar', data: { labels, datasets: [
    { label: 'Without photo', data: ph.map(p => p.without.rmse), backgroundColor: '#2f5d62' },
    { label: 'With photo', data: ph.map(p => p.with_photo.rmse), backgroundColor: '#c4532d' }] },
    options: { scales: { y: { beginAtZero: false } } } });
  $('#gainNote').textContent = 'Random linkage = photos assigned independently of the house (honest null). Aligned = simulated portal where better homes get better-looking photos.';
  const sel = R.tabular.selection.random, zeroed = sel.photo.filter(p => p.zeroed).map(p => p.feature);
  const inter = t.interactions.filter(r => r.model === 'Lasso');
  const al = ph.find(p => p.linkage === 'aligned' && p.model === 'Lasso');
  const rl = ph.find(p => p.linkage === 'random' && p.model === 'Lasso');
  $('#findings').innerHTML = [
    `Interaction terms change Lasso RMSE from ${usd(inter[0].rmse)} to ${usd(inter[1].rmse)} (hand-crafted) and ${usd(inter[2].rmse)} (full degree-2).`,
    `Lasso zeroes ${zeroed.length}/${sel.photo.length} photo features under random linkage${zeroed.length ? ': ' + zeroed.join(', ') : ''}.`,
    `Photo gain (Lasso RMSE): ${signed(rl.gain_rmse, usd)} random, ${signed(al.gain_rmse, usd)} aligned — photos only help when they carry information beyond Overall Qual.`,
    `Best CV pipeline: ${R.cv.best.space.toUpperCase()} histogram${R.cv.best.texture ? ' + gradient/LBP texture' : ''}, ${R.cv.best.metric} similarity, k-NN for similarity search; Extra Trees classifier → ${pct(R.cv.classifier.test_acc)} on the test split, ${pct(R.cv.classifier.web_cv_acc)} on held-out web photos.`,
  ].map(s => `<li>${s}</li>`).join('');
}

function fe() {
  const s = R.tabular.scaling, models = [...new Set(s.map(r => r.model))], scalers = [...new Set(s.map(r => r.scaler))];
  chart('scaleChart', { type: 'bar', data: { labels: models, datasets: scalers.map((sc, i) => ({ label: sc, backgroundColor: COLORS[i],
    data: models.map(m => s.find(r => r.model === m && r.scaler === sc).rmse) })) }, options: { scales: { y: { beginAtZero: false } } } });
  const it = R.tabular.interactions, bi = it.indexOf([...it].sort((a, b) => a.rmse - b.rmse)[0]);
  $('#interTable').innerHTML = table([{ h: 'Feature set', f: r => r.feature_set }, { h: 'Model', f: r => r.model }, { h: '# feats', num: 1, f: r => r.n_features },
    { h: 'RMSE', num: 1, f: r => usd(r.rmse) }, { h: 'MAE', num: 1, f: r => usd(r.mae) }, { h: 'R²', num: 1, f: r => r.r2.toFixed(4) },
    { h: 'CV RMSE (log)', num: 1, f: r => r.cv_rmse_log.toFixed(4) }], it, bi);
  $('#photoTable').innerHTML = table([{ h: 'Linkage', f: r => r.linkage }, { h: 'Model', f: r => r.model },
    { h: 'RMSE w/o', num: 1, f: r => usd(r.without.rmse) }, { h: 'RMSE with', num: 1, f: r => usd(r.with_photo.rmse) },
    { h: 'Δ RMSE', num: 1, f: r => signed(r.gain_rmse, usd) }, { h: 'Δ MAE', num: 1, f: r => signed(r.gain_mae, usd) },
    { h: 'Δ R²', num: 1, f: r => signed(r.gain_r2, v => v.toFixed(4)) },
    { h: 'CV log w/o → with', num: 1, f: r => `${r.without.cv_rmse_log.toFixed(4)} → ${r.with_photo.cv_rmse_log.toFixed(4)}` }], R.tabular.photo);
}

function lasso(mode) {
  document.querySelectorAll('#modeSeg button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  const s = R.tabular.selection[mode];
  $('#selTable').innerHTML = `<p class="note">α = ${s.lasso_alpha.toExponential(2)} · Lasso keeps ${s.lasso_nonzero}/${s.n_features} · ElasticNet (l1=${s.enet_l1_ratio}) keeps ${s.enet_nonzero}</p>` +
    table([{ h: 'Feature', f: r => r.feature }, { h: 'Lasso', f: r => `<span class="pill ${r.zeroed ? 'zero' : 'kept'}">${r.zeroed ? 'zeroed' : 'kept'}</span>` },
      { h: 'Lasso coef', num: 1, f: r => r.lasso.toFixed(4) }, { h: 'ENet coef', num: 1, f: r => r.enet.toFixed(4) },
      { h: 'RF imp.', num: 1, f: r => r.rf_importance.toFixed(4) }], s.photo);
  const top = s.top_lasso;
  chart('lassoChart', { type: 'bar', data: { labels: top.map(t => t[0]), datasets: [{ data: top.map(t => t[1]),
    backgroundColor: top.map(t => /^(ext|int)_|extbright|intclutter/.test(t[0]) ? '#c4532d' : '#2f5d62') }] },
    options: { indexAxis: 'y', plugins: { legend: { display: false } } } });
}
document.querySelectorAll('#modeSeg button').forEach(b => b.onclick = () => lasso(b.dataset.mode));

function cvTab() {
  const c = R.cv, b = c.best;
  const k = c.classifier;
  $('#cvKpis').innerHTML = [[pct(k.test_acc), `Classifier test acc · CV ${pct(k.cv_acc)} · web photos ${pct(k.web_cv_acc)}`], [pct(b.test_acc), 'k-NN test accuracy'], [`${b.space.toUpperCase()} · ${b.metric}`, 'Similarity search'],
    [`${c.counts.exterior ?? 0} / ${c.counts.interior ?? 0}`, 'Exterior / interior images']].map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('');
  const g = c.grid.filter(r => r.texture === b.texture), metrics = [...new Set(g.map(r => r.metric))];
  chart('cvChart', { type: 'bar', data: { labels: ['RGB', 'HSV', 'GRAY'], datasets: metrics.map((m, i) => ({ label: m, backgroundColor: COLORS[i],
    data: ['rgb', 'hsv', 'gray'].map(sp => g.find(r => r.space === sp && r.metric === m).loo_acc) })) },
    options: { scales: { y: { min: 0.5, max: 1 } } } });
  const cm = k.confusion;
  $('#confusion').innerHTML = `<div class="cm"><div></div><div class="h">pred ext</div><div class="h">pred int</div>` +
    b.labels.map((l, i) => `<div class="h">true ${l.slice(0, 3)}</div>` + cm[i].map((v, j) => `<div style="background:${i === j ? '#dcefe3' : v ? '#f6dcdc' : '#f3efe9'}">${v}</div>`).join('')).join('') + '</div>';
  const ss = c.score_stats, keys = Object.keys(ss.interior);
  $('#scoreStats').innerHTML = table([{ h: 'Score', f: k => k }, { h: 'Exterior', num: 1, f: k => ss.exterior[k].toFixed(3) }, { h: 'Interior', num: 1, f: k => ss.interior[k].toFixed(3) }], keys);
}

const FIELDS = [['Gr Liv Area', 'Living area (sq ft)'], ['Overall Qual', 'Overall quality (1–10)'], ['Overall Cond', 'Overall condition (1–10)'],
  ['Year Built', 'Year built'], ['Year Remod/Add', 'Year remodelled'], ['Total Bsmt SF', 'Basement (sq ft)'], ['1st Flr SF', '1st floor (sq ft)'],
  ['Garage Cars', 'Garage cars'], ['Garage Area', 'Garage area (sq ft)'], ['Full Bath', 'Full baths'], ['TotRms AbvGrd', 'Rooms above grade'],
  ['Fireplaces', 'Fireplaces'], ['Lot Area', 'Lot area (sq ft)'], ['Kitchen Qual', 'Kitchen quality (1–5)'], ['Exter Qual', 'Exterior quality (1–5)']];
function buildForm() {
  const m = R.meta;
  $('#estForm').innerHTML = FIELDS.map(([k, l]) => `<label>${l}<input type="number" step="any" name="${k}" value="${Math.round(m.defaults[k])}" required></label>`).join('') +
    `<label class="full">Neighbourhood<select name="Neighborhood">${m.neighborhoods.map(n => `<option>${n}</option>`).join('')}</select></label>
     <label>Exterior photo (optional)<input type="file" name="exterior" accept="image/*"></label>
     <label>Interior photo (optional)<input type="file" name="interior" accept="image/*"></label>
     <button class="btn full" type="submit">Estimate</button>`;
  $('#estForm').onsubmit = async e => {
    e.preventDefault(); const f = e.target, btn = f.querySelector('button'); btn.disabled = true; btn.textContent = 'Estimating…';
    const feats = {}; FIELDS.forEach(([k]) => feats[k] = +f[k].value); feats.Neighborhood = f.Neighborhood.value;
    const fd = new FormData(); fd.append('features', JSON.stringify(feats));
    if (f.exterior.files[0]) fd.append('exterior', f.exterior.files[0]);
    if (f.interior.files[0]) fd.append('interior', f.interior.files[0]);
    try {
      const r = await fetch('/api/predict', { method: 'POST', body: fd }); const d = await r.json();
      if (!r.ok) throw new Error(d.detail);
      $('#estResult').innerHTML = `<h3>Estimated sale price</h3><div class="price">${usd(d.price_tabular)} <small>tabular model</small></div>
        <p>Photo-aware model: <b>${usd(d.price_with_photo)}</b> (${signed(d.photo_effect, usd)} from your photos vs typical photos; simulated aligned linkage)</p>
        ${d.photos.length ? d.photos.map(p => `<p class="note">${p.view === 'ext' ? 'Exterior' : 'Interior'} photo → classified <span class="tag">${p.label}</span> (${pct(p.confidence)}) · brightness ${p.scores.brightness.toFixed(2)}, clutter ${p.scores.clutter.toFixed(2)}</p>${(p.warnings || []).map(w => `<p class="note">⚠ ${w}</p>`).join('')}`).join('')
          : '<p class="note">No photos uploaded — dataset-median photo scores used.</p>'}
        <p class="note">Holdout RMSE of this model family ≈ ${usd(R.tabular.photo.find(p => p.linkage === 'random' && p.model === 'GradientBoosting').without.rmse)}; treat the estimate as a range, not a point.</p>`;
    } catch (err) { toast(err.message); } finally { btn.disabled = false; btn.textContent = 'Estimate'; }
  };
}

const drop = $('#drop'), inp = $('#photoInput');
['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => e.dataTransfer.files[0] && analysePhoto(e.dataTransfer.files[0]));
inp.onchange = () => inp.files[0] && analysePhoto(inp.files[0]);
async function analysePhoto(file) {
  $('#preview').src = URL.createObjectURL(file); drop.classList.add('has');
  $('#photoResult').innerHTML = '<p class="muted">Analysing…</p>';
  const fd = new FormData(); fd.append('file', file);
  try {
    const r = await fetch('/api/analyze-photo', { method: 'POST', body: fd }); const d = await r.json();
    if (!r.ok) throw new Error(d.detail);
    const sc = d.scores, max = { brightness: 1, edge_density: .3, clutter: 1, colorfulness: 1, sharpness: 10, contrast: .5, lbp_entropy: 1 };
    if (!d.accepted) {
      $('#photoResult').innerHTML = `<h3>Photo rejected</h3><p>This does not look like a photograph, so no label or scores are reported.</p><ul class="findings">${d.reasons.map(r => `<li>${r}</li>`).join('')}</ul>`;
      $('#neighbours').innerHTML = '<p class="muted">No reliable match.</p>'; return;
    }
    $('#photoResult').innerHTML = `<h3>Predicted view: <span class="tag">${d.label}</span> <span class="note">${pct(d.confidence)} confidence</span></h3>
      <div class="bars">${Object.entries(sc).map(([k, v]) => `<div class="row"><span>${k.replace('_', ' ')}</span><div class="bar"><i style="width:${Math.min(100, v / max[k] * 100)}%"></i></div><span>${v.toFixed(3)}</span></div>`).join('')}</div>
      ${(d.warnings || []).map(w => `<p class="note">⚠ ${w}</p>`).join('')}
      <p class="note">Descriptor: ${d.config.space.toUpperCase()} histogram${d.config.texture ? ' + gradient/LBP texture' : ''} · ${d.config.metric} similarity</p>`;
    $('#neighbours').innerHTML = d.neighbours.map(n => `<figure><img src="/images/${encodeURI(n.path)}" loading="lazy"><figcaption>${n.label} · ${n.similarity.toFixed(3)}</figcaption></figure>`).join('');
  } catch (err) { toast(err.message); $('#photoResult').innerHTML = '<p class="muted">Analysis failed.</p>'; }
}
init();
