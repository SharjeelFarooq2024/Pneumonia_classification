'use strict';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const percent = value => `${(Number(value) * 100).toFixed(1)}%`;
const labels = {NORMAL: 'Normal', BACTERIA: 'Bacterial pneumonia', VIRUS: 'Viral pneumonia'};
const shortLabels = {NORMAL: 'Normal', BACTERIA: 'Bacterial', VIRUS: 'Viral'};
const paths = {
  dashboard:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  images:'<rect x="5" y="3" width="16" height="16" rx="2"/><path d="M3 7v13a1 1 0 0 0 1 1h13M5 15l5-5 4 4 3-3 4 4"/><circle cx="16" cy="7" r="1"/>',
  chart:'<path d="M4 3v17h17M8 15l4-5 4 2 5-7"/>',
  history:'<path d="M3 11a9 9 0 1 1 2 7M3 4v7h7m2-4v5l3 2"/>',
  upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.1"/>',
  scan:'<path d="M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M3 12h18M9 8v8m6-8v8"/>',
  reset:'<path d="M3 10a9 9 0 1 1 1 7M3 4v6h6"/>',
  expand:'<path d="M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6"/>',
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  plus:'<path d="M12 4v16M4 12h16"/>',
  shield:'<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6l8-3Z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
  sparkles:'<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3Zm7-1v4m-2-2h4"/>',
  search:'<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5 5"/>',
  download:'<path d="M12 3v13m-5-5 5 5 5-5M4 17v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
  close:'<path d="m6 6 12 12M6 18 18 6"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  checkcircle:'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  target:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  layers:'<path d="m12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  lungs:'<path d="M12 3v9m0-4-4 4m4-4 4 4M8 7c-3-2-6 7-5 12 1 3 6 1 6-2V9m7-2c3-2 6 7 5 12-1 3-6 1-6-2V9"/>',
};
const icon = name => `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.info}</svg>`;
function renderIcons(root = document) { $$('[data-icon]', root).forEach(el => { el.innerHTML = icon(el.dataset.icon); }); }
renderIcons();

const state = {data:null, model:'proposed', sample:null, upload:null, history:[], page:1, view:'overview', busy:false};
let toastTimer;
function toast(message) { $('#toast').textContent = message; $('#toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { $('#toast').hidden = true; }, 3500); }
function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = name; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csv(rows) {
  const cell = value => { let text = String(value ?? ''); if (/^[=+@\-\t\r]/.test(text)) text = `'${text}`; return `"${text.replace(/"/g, '""')}"`; };
  return '\uFEFF' + rows.map(row => row.map(cell).join(',')).join('\r\n');
}
const titles = {
  overview: ['Pneumonia, in perspective.', 'Explore chest X-rays. Understand predictions. See the bigger picture.', 'Overview'],
  library: ['Every image tells a story.', 'Browse the held-out test set and review what each model sees.', 'X-ray library'],
  performance: ['Evidence behind the predictions.', 'A closer look at accuracy, class performance, and the errors that matter.', 'Model performance'],
  history: ['Your research, in review.', 'Revisit the samples and uploads explored during this session.', 'Analysis history'],
};
function navigate() {
  const route = location.hash.slice(1);
  state.view = Object.hasOwn(titles, route) ? route : 'overview';
  const [title, description, breadcrumb] = titles[state.view];
  $('#page-title').textContent = title; $('#page-description').textContent = description; $('#breadcrumb-title').textContent = breadcrumb;
  $$('[data-nav]').forEach(a => { a.classList.toggle('active', a.dataset.nav === state.view); if (a.dataset.nav === state.view) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  $$('.view').forEach(view => { view.hidden = view.id !== `${state.view}-view`; });
  if (!state.data) return;
  if (state.view === 'library') renderLibrary();
  if (state.view === 'performance') renderPerformance();
  if (state.view === 'history') renderHistory();
}
window.addEventListener('hashchange', navigate);
navigate();

function renderStats() {
  const metrics = state.data.models[state.model].metrics;
  const other = state.data.models[state.model === 'proposed' ? 'baseline' : 'proposed'].metrics;
  const difference = (metrics.accuracy - other.accuracy) * 100;
  const cards = [
    {title:'Test set accuracy', value:(metrics.accuracy * 100).toFixed(1), unit:'%', icon:'target', note:`<strong>${difference > 0 ? '+' : ''}${difference.toFixed(1)} pp</strong> vs. ${state.model === 'proposed' ? 'baseline' : 'proposed'}`},
    {title:'X-rays evaluated', value:metrics.n_samples.toLocaleString(), unit:'', icon:'images', note:'Held-out test set · seed 42'},
    {title:'Macro F1 score', value:metrics.macro_f1.toFixed(3), unit:'', icon:'chart', note:'Equal weight for every class'},
    {title:'Classification classes', value:'3', unit:'', icon:'layers', note:'Normal · Bacterial · Viral'},
  ];
  $('#stats').innerHTML = cards.map(card => `<article class="stat-card"><div class="stat-top">${card.title}<span class="stat-icon">${icon(card.icon)}</span></div><div class="stat-value">${card.value}<small>${card.unit}</small></div><div class="stat-note">${card.note}</div></article>`).join('');
}
function sampleCard(sample, library = false) {
  const result = sample.predictions[state.model];
  const selected = !state.upload && state.sample?.id === sample.id;
  const thumbnail = sample.image_url ? `<img src="${sample.image_url}" alt="${escapeHTML(labels[sample.ground_truth])} chest X-ray ${sample.id}" loading="lazy">` : '<span class="no-thumbnail">Image unavailable</span>';
  return `<button class="sample-card ${selected ? 'selected' : ''}" data-sample="${sample.id}" aria-label="View ${sample.name}, reference: ${escapeHTML(labels[sample.ground_truth])}" aria-pressed="${selected}"><div class="sample-image">${thumbnail}${selected ? `<span class="sample-check">${icon('check')}</span>` : ''}</div><div class="sample-info"><strong>${sample.name}</strong><span>${percent(result.confidence)}</span></div><div class="sample-caption"><i class="class-dot ${sample.ground_truth.toLowerCase()}"></i>${shortLabels[sample.ground_truth]}</div>${library ? `<span class="sample-outcome ${result.is_correct ? '' : 'wrong'}">${result.is_correct ? 'Correct prediction' : `Predicted: ${shortLabels[result.predicted_class]}`}</span>` : ''}</button>`;
}
function renderSamples() {
  const chosen = [];
  for (const c of state.data.classes) {
    const samples = state.data.samples.filter(s => s.ground_truth === c);
    const correct = samples.find(s => s.predictions[state.model].is_correct && s.predictions[state.model].confidence > .8) || samples[0];
    const incorrect = samples.find(s => !s.predictions[state.model].is_correct) || samples.find(s => s !== correct);
    if (correct) chosen.push(correct);
    if (incorrect) chosen.push(incorrect);
  }
  $('#sample-strip').innerHTML = chosen.map(s => sampleCard(s)).join('');
}
function currentResult() { return state.upload ? state.upload.result : state.sample?.predictions[state.model]; }
function currentName() { return state.upload ? state.upload.name : state.sample?.name; }
function currentImage() { return state.upload ? state.upload.result.preview : state.sample?.image_url; }
function outcomeMarkup(result) {
  const correct = result.is_correct;
  return `<div class="correctness ${correct === false ? 'incorrect' : correct === null ? 'unknown' : ''}">${icon(correct === true ? 'checkcircle' : correct === false ? 'info' : 'shield')}<strong>${correct === true ? 'Correct prediction' : correct === false ? 'Incorrect prediction' : 'Correctness unknown'}</strong><small>${result.ground_truth ? `Reference: ${shortLabels[result.ground_truth]}` : 'No reference label'}</small></div>`;
}
function renderSelection() {
  const result = currentResult(); if (!result) return;
  $('#image-name').textContent = currentName();
  $('#image-state').textContent = state.upload ? 'Uploaded image' : 'Original image';
  $('.xray-label span').textContent = state.upload ? 'LOCAL UPLOAD' : 'DATASET SAMPLE';
  const image = $('#main-image'); const imageURL = currentImage();
  $('#no-image').hidden = !!imageURL;
  image.hidden = !imageURL;
  image.onload = () => { $('#image-size').textContent = `${image.naturalWidth} × ${image.naturalHeight} px`; };
  image.onerror = () => { image.hidden = true; $('#no-image').hidden = false; $('#image-size').textContent = 'Preview unavailable'; };
  if (imageURL) image.src = imageURL; else { image.removeAttribute('src'); $('#image-size').textContent = 'Preview unavailable'; }
  image.alt = `Chest radiograph: ${currentName()}`;
  resetImage();
  $('#source-badge').textContent = state.upload ? 'Live model prediction' : 'Saved evaluation · seed 42';
  const other = state.upload ? null : state.sample.predictions[state.model === 'proposed' ? 'baseline' : 'proposed'];
  const probabilities = Object.values(result.probabilities).sort((a,b) => b-a);
  const ambiguous = probabilities[0] - probabilities[1] < .15;
  $('#result-content').innerHTML = `<div class="prediction-hero"><span class="prediction-symbol">${icon('lungs')}</span><div><div class="eyebrow">PREDICTED CLASS</div><h2>${labels[result.predicted_class]}</h2><p>${state.data.models[state.model].name} · ${ambiguous ? 'Close class scores' : 'Three-class model'}</p></div><div class="confidence-number">${(result.confidence*100).toFixed(1)}<span>%</span><small>model confidence</small></div></div><div class="prob-title">Class probabilities<span>Model confidence distribution</span></div>${state.data.classes.map(c => `<div class="prob-row"><div class="prob-label"><i class="class-dot ${c.toLowerCase()}"></i>${labels[c]}<span>${percent(result.probabilities[c])}</span></div><div class="prob-track"><div class="prob-fill ${c.toLowerCase()}" style="width:${Math.max(0,Math.min(100,result.probabilities[c]*100))}%"></div></div></div>`).join('')}${outcomeMarkup(result)}${other ? `<div class="comparison-line">${icon('layers')}<span>${state.model === 'proposed' ? 'Baseline CNN' : 'ResNet-18'} predicted <strong>${shortLabels[other.predicted_class]}</strong></span><span class="mini-result">${other.is_correct ? 'Correct' : 'Incorrect'} · ${percent(other.confidence)}</span></div>` : `<div class="comparison-line">${icon('history')}<span>Inference: ${result.inference_latency_ms} ms · processed locally</span></div>`}<div class="result-buttons"><button class="button primary" id="next-sample">${icon('sparkles')}Try another sample</button><button class="button secondary-button" id="export-result">${icon('download')}Export result</button></div>`;
  $('#next-sample').onclick = () => {
    const candidates = state.data.samples.filter(s => s.id !== state.sample?.id);
    selectSample(candidates[Math.floor(Math.random() * candidates.length)].id);
  };
  $('#export-result').onclick = exportResult;
  renderSamples();
}
function recordHistory(result, name, sampleId = null) {
  state.history.unshift({name, sampleId, model:state.model, result:{...result, preview:undefined}, time:new Date().toISOString()});
  $('#history-count').textContent = state.history.length;
}
function selectSample(id, record = true) {
  const sample = state.data.samples.find(s => s.id === id); if (!sample) return;
  state.sample = sample; state.upload = null;
  renderSelection();
  if (record) recordHistory(currentResult(), sample.name, sample.id);
}
function resetImage() { $('#brightness').value = '100'; $('#main-image').style.filter = 'brightness(1)'; }
function exportResult() {
  const result = currentResult(); if (!result) return;
  const {preview, ...exported} = result;
  download(`pneumonia-classifier-${String(currentName()).replace(/[^a-z0-9_-]/gi, '_')}-result.json`, JSON.stringify({image:currentName(), model:state.data.models[state.model].name, seed:42, ...exported, exported_at:new Date().toISOString()}, null, 2), 'application/json');
  toast('Prediction report downloaded');
}
function renderChart() {
  const width=600, height=160, left=35, right=15, top=8, bottom=28;
  const maxEpoch = Math.max(...Object.values(state.data.models).map(m => m.history.length));
  const x = epoch => left + ((epoch-1)/(maxEpoch-1))*(width-left-right);
  const y = value => top+(1-value)*(height-top-bottom);
  const lines = [.2,.4,.6,.8,1].map(v => `<line x1="${left}" x2="${width-right}" y1="${y(v)}" y2="${y(v)}" stroke="#edf1ee" stroke-dasharray="3 4"/><text x="${left-9}" y="${y(v)+3}" text-anchor="end">${v.toFixed(1)}</text>`).join('');
  const ticks = [1,5,10,15,20].filter(n => n<=maxEpoch).map(n => `<text x="${x(n)}" y="${height-9}" text-anchor="middle">${n}</text>`).join('');
  const series = Object.entries(state.data.models).map(([key, model]) => `<polyline points="${model.history.map(row => `${x(row.epoch)},${y(row.val_macro_f1)}`).join(' ')}" fill="none" stroke="${key==='proposed' ? '#278b70' : '#b1a4ce'}" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"><title>${model.name}: ${model.history.map(row => `epoch ${row.epoch}, F1 ${row.val_macro_f1.toFixed(3)}`).join('; ')}</title></polyline>`).join('');
  $('#training-chart').innerHTML = `<svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Validation macro F1 by epoch for ResNet-18 and baseline CNN. ResNet-18 finishes above the baseline.">${lines}${ticks}${series}</svg>`;
}
function filteredSamples() {
  const query = $('#sample-search').value.toLowerCase().trim();
  const cls = $('#class-filter').value; const outcome = $('#correct-filter').value;
  return state.data.samples.filter(s => (s.name.toLowerCase().includes(query) || String(s.id) === query) && (cls === 'all' || s.ground_truth === cls) && (outcome === 'all' || s.predictions[state.model].is_correct === (outcome === 'correct')));
}
function renderLibrary() {
  const samples = filteredSamples(); const pageSize = 12;
  const pages = Math.max(1, Math.ceil(samples.length/pageSize)); state.page = Math.min(state.page, pages);
  $('#library-summary').textContent = `${samples.length} X-rays · ${state.data.models[state.model].name}`;
  $('#library-grid').innerHTML = samples.length ? samples.slice((state.page-1)*pageSize, state.page*pageSize).map(s => sampleCard(s,true)).join('') : '<div class="empty-state">No X-rays match these filters.<p>Try another reference class, result, or X-ray ID.</p></div>';
  $('#pagination').innerHTML = `<button class="button secondary-button" id="previous-page" ${state.page===1?'disabled':''}>Previous</button><span>Page ${state.page} of ${pages}</span><button class="button secondary-button" id="next-page" ${state.page===pages?'disabled':''}>Next</button>`;
  $('#previous-page').onclick = () => { state.page--; renderLibrary(); };
  $('#next-page').onclick = () => { state.page++; renderLibrary(); };
}
function renderPerformance() {
  $('#model-comparison').innerHTML = `<div class="comparison-cards">${Object.entries(state.data.models).map(([key,model]) => `<article class="panel model-card ${key===state.model?'active-model':''}"><div class="model-card-top"><h3>${model.name}</h3><span class="subtle-badge">${key===state.model?'Active model':key==='proposed'?'Proposed model':'Baseline model'}</span></div><p>${key==='proposed'?'ImageNet transfer learning with staged fine-tuning, class weighting, and label smoothing.':'A three-block CNN trained from scratch with unweighted cross-entropy.'}</p><div class="model-metrics"><div><strong>${percent(model.metrics.accuracy)}</strong><span>Accuracy</span></div><div><strong>${model.metrics.macro_f1.toFixed(3)}</strong><span>Macro F1</span></div><div><strong>${model.metrics.macro_auroc.toFixed(3)}</strong><span>Macro AUROC</span></div></div><button class="text-button" data-model="${key}" style="margin-top:20px">${key===state.model?'Currently selected':'Use this model'} ${icon('layers')}</button></article>`).join('')}</div>`;
  const metrics=state.data.models[state.model].metrics;
  $('#confusion-matrix').innerHTML = `<div class="matrix-wrap"><div class="matrix-axis">Predicted class</div><div class="matrix"><span></span>${state.data.classes.map(c=>`<span class="matrix-label">${shortLabels[c]}</span>`).join('')}${metrics.confusion_matrix.map((row,i)=>`<span class="matrix-label">${shortLabels[state.data.classes[i]]}</span>${row.map((n,j)=>{const fraction=n/row.reduce((a,b)=>a+b,0); return `<div class="matrix-cell" style="background:rgba(19,125,109,${.04+fraction*.75});color:${fraction>.5?'white':'#6b8374'}">${n}<small>${(fraction*100).toFixed(1)}%</small></div>`;}).join('')}`).join('')}</div></div>`;
  $('#class-metrics').innerHTML = `<div class="table-scroll"><table class="metric-table"><thead><tr><th>Reference class</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>${state.data.classes.map(c=>{const m=metrics.per_class[c];return `<tr><td><i class="class-dot ${c.toLowerCase()}"></i>${shortLabels[c]}</td><td>${percent(m.precision)}</td><td>${percent(m.recall)}</td><td>${m.f1.toFixed(3)}</td></tr>`;}).join('')}</tbody></table></div><p class="method-note" style="padding:0 20px 20px">${state.data.models[state.model].name} · ${metrics.n_samples} test images<br>Balanced accuracy: ${percent(metrics.balanced_accuracy)}<br>Expected calibration error: ${metrics.ece.toFixed(3)}</p>`;
}
function setModel(key) {
  if (state.model === key) return;
  state.model=key; $('#model-select').value=key;
  if (state.upload) { state.upload=null; toast('Model switched. Upload your image again to analyze it with this model.'); }
  renderStats();renderSelection();renderPerformance();if(state.view==='library')renderLibrary();
}
function renderHistory() {
  $('#history-table').innerHTML = state.history.length ? `<table class="metric-table"><thead><tr><th>Image</th><th>Model / source</th><th>Prediction</th><th>Confidence</th><th>Result</th><th>Time</th></tr></thead><tbody>${state.history.map((entry,index)=>`<tr><td>${entry.sampleId!==null?`<button class="text-button history-name" data-history-index="${index}">${escapeHTML(entry.name)}</button>`:`<span class="history-name">${escapeHTML(entry.name)}</span>`}</td><td>${state.data.models[entry.model].name}<br><span class="secondary">${entry.result.source==='live'?'Live upload':'Saved evaluation'}</span></td><td>${labels[entry.result.predicted_class]}</td><td>${percent(entry.result.confidence)}</td><td><span class="history-badge ${entry.result.is_correct===false?'wrong':entry.result.is_correct===null?'unknown':''}">${entry.result.is_correct===null?'Unlabelled':entry.result.is_correct?'Correct':'Incorrect'}</span></td><td>${new Date(entry.time).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}</td></tr>`).join('')}</tbody></table>` : `<div class="empty-state">${icon('history')}Your session starts here.<p>Open an X-ray or analyze an upload to add a result.</p></div>`;
}

document.addEventListener('click', event => {
  const historyButton=event.target.closest('[data-history-index]');
  if(historyButton){const entry=state.history[Number(historyButton.dataset.historyIndex)];setModel(entry.model);selectSample(entry.sampleId);location.hash='overview';$('#main').scrollIntoView({block:'start'});return;}
  const sampleButton=event.target.closest('[data-sample]');
  if(sampleButton){ selectSample(Number(sampleButton.dataset.sample)); location.hash='overview'; $('#main').scrollIntoView({block:'start'}); }
  const modelButton=event.target.closest('[data-model]'); if(modelButton)setModel(modelButton.dataset.model);
  if(event.target.closest('[data-upload]'))openUpload();
  const close=event.target.closest('[data-close]');if(close)close.closest('dialog').close();
});
$$('dialog').forEach(dialog=>dialog.addEventListener('click',event=>{if(event.target===dialog){const bounds=dialog.getBoundingClientRect();if(event.clientX<bounds.left||event.clientX>bounds.right||event.clientY<bounds.top||event.clientY>bounds.bottom)dialog.close();}}));
$('#browse-library').onclick=()=>{location.hash='library';};
$('#view-performance').onclick=()=>{location.hash='performance';};
$('#about-button').onclick=()=>$('#about-dialog').showModal();
$('#model-select').onchange=event=>setModel(event.target.value);
$('#reset-image').onclick=resetImage;
$('#brightness').oninput=event=>{$('#main-image').style.filter=`brightness(${event.target.value/100})`;};
$('#zoom-image').onclick=()=>{if(!currentImage()||$('#main-image').hidden){toast('This sample image is unavailable locally.');return;}$('#zoomed-image').src=currentImage();$('#zoomed-image').style.filter=$('#main-image').style.filter;$('#zoom-title').textContent=currentName();$('#image-dialog').showModal();};
['sample-search','class-filter','correct-filter'].forEach(id=>$('#'+id).addEventListener(id==='sample-search'?'input':'change',()=>{state.page=1;if(state.data)renderLibrary();}));
$('#export-library').onclick=()=>{const rows=[['image_id','reference','prediction','confidence','correct','model','source'],...filteredSamples().map(s=>{const r=s.predictions[state.model];return[s.name,s.ground_truth,r.predicted_class,r.confidence,r.is_correct,state.model,'saved seed42'];})];download('pneumonia-classifier-test-predictions.csv',csv(rows),'text/csv;charset=utf-8');toast('Filtered predictions exported');};
$('#export-history').onclick=()=>{if(!state.history.length){toast('Open a sample or analyze an image first.');return;}download('pneumonia-classifier-session.csv',csv([['image','model','prediction','reference','confidence','correct','source','time'],...state.history.map(e=>[e.name,e.model,e.result.predicted_class,e.result.ground_truth,e.result.confidence,e.result.is_correct,e.result.source,e.time])]),'text/csv;charset=utf-8');toast('Session history exported');};

function openUpload(){
  if(!state.data){toast('Wait for project data to load.');return;}
  $('#upload-model').innerHTML=`Active model: <strong>${state.data.models[state.model].name}</strong> · checkpoint seed 42`;
  $('#upload-error').hidden=true;$('#upload-dialog').showModal();
}
function fileLabel(){const file=$('#file-input').files[0];$('#file-label').textContent=file?file.name:'Drop your X-ray here, or browse';}
$('#file-input').onchange=fileLabel;
const dropzone=$('#dropzone');
['dragenter','dragover'].forEach(type=>dropzone.addEventListener(type,event=>{event.preventDefault();dropzone.classList.add('dragging');}));
['dragleave','drop'].forEach(type=>dropzone.addEventListener(type,event=>{event.preventDefault();dropzone.classList.remove('dragging');}));
dropzone.addEventListener('drop',event=>{if(state.busy)return;if(event.dataTransfer.files.length){$('#file-input').files=event.dataTransfer.files;fileLabel();}});
const readFile=file=>new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);reader.onerror=()=>reject(new Error('The selected file could not be read.'));reader.readAsDataURL(file);});
$('#upload-form').onsubmit=async event=>{
  event.preventDefault();if(state.busy)return;
  const file=$('#file-input').files[0];if(!file)return;
  const error=$('#upload-error');error.hidden=true;
  if(file.size>10*1024*1024){error.textContent='Choose an image smaller than 10 MB.';error.hidden=false;return;}
  if(!/\.(png|jpe?g|tiff?|webp)$/i.test(file.name)){error.textContent='Choose a PNG, JPEG, TIFF, or WebP file.';error.hidden=false;return;}
  const model=state.model;const truth=$('#upload-truth').value;
  state.busy=true;$('#analyze-upload').disabled=true;$('#file-input').disabled=true;$('#upload-truth').disabled=true;
  $('#analyze-upload').innerHTML='<span class="spinner"></span>Analyzing locally…';
  try{
    const image=await readFile(file);
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image,model,ground_truth:truth})});
    const result=await response.json();if(!response.ok)throw new Error(result.error||'Analysis failed.');
    state.model=model;$('#model-select').value=model;state.upload={name:file.name,result};
    recordHistory(result,file.name);renderStats();renderSelection();
    $('#upload-dialog').close();$('#upload-form').reset();fileLabel();location.hash='overview';
    toast('X-ray analyzed with your trained model');
  }catch(failure){error.textContent=failure.message||'Could not connect to the local server.';error.hidden=false;if(!$('#upload-dialog').open)$('#upload-dialog').showModal();}
  finally{state.busy=false;$('#analyze-upload').disabled=false;$('#file-input').disabled=false;$('#upload-truth').disabled=false;$('#analyze-upload').innerHTML=`${icon('sparkles')}Analyze X-ray`;}
};

async function init(){
  try{
    const response=await fetch('/api/dashboard');const data=await response.json();if(!response.ok)throw new Error(data.error||'Unable to load project data.');
    state.data=data;$('#library-count').textContent=data.samples.length;
    const first=data.samples.find(s=>s.ground_truth==='VIRUS'&&s.predictions.proposed.is_correct&&!s.predictions.baseline.is_correct&&s.predictions.proposed.confidence>.8)||data.samples[0];
    selectSample(first.id,false);renderStats();renderChart();navigate();$('#content').hidden=false;
  }catch(error){$('#error-banner').textContent=`${error.message} Start the dashboard with: python dashboard/server.py`;$('#error-banner').hidden=false;$('#connection').textContent='Connection unavailable';}
  finally{$('#loading').hidden=true;}
}
init();
