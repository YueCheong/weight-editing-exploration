'use strict';
const $ = id => document.getElementById(id);
let data;
function number(value, digits = 3) { return Number.isFinite(value) ? value.toFixed(digits) : '—'; }
function cell(row, value) { const td = document.createElement('td'); td.textContent = value; row.append(td); }
function selectScene(keep = false) {
  const prior = $('scene').value;
  const cases = data.cases.filter(c => c.setting === Number($('setting').value));
  $('scene').replaceChildren(...cases.map(c => new Option(c.mean ? c.scene : `${c.scene} · ${c.status}`, c.case_id)));
  $('scene').value = (cases.find(c => c.mean) || cases[0]).case_id;
  if (keep && cases.some(c => c.case_id === prior)) $('scene').value = prior;
  $('scene').disabled = false;
  const summary = data.settings[$('setting').value];
  $('summary-title').textContent = `设置 ${$('setting').value} · ${summary.completed}/${summary.planned} 个场景完成`;
  $('summary-rows').replaceChildren();
  const entries = [['Astra NeRF', summary.completed, summary.mean], ['拟合 NeRF', summary.completed, summary.reference_paired_mean]];
  for (const [name, count, mean] of entries) { const tr = document.createElement('tr'); cell(tr, name); cell(tr, count); cell(tr, number(mean?.psnr, 2)); cell(tr, number(mean?.ssim)); $('summary-rows').append(tr); }
  const progress = [];
  if (summary.pending) progress.push(`待完成 ${summary.pending} 例`);
  if (summary.failed) progress.push(`失败或输出截断 ${summary.failed} 例`);
  $('summary-note').textContent = `${progress.length ? progress.join('；') + '，单列保留。' : ''}两模型均值均基于已完成的 ${summary.completed} 个场景，每场景权重相同。`;
  $('all-metrics').replaceChildren();
  for (const c of cases) { const tr = document.createElement('tr'); cell(tr, c.scene); cell(tr, c.status); cell(tr, number(c.mean?.psnr, 2)); cell(tr, number(c.mean?.ssim)); cell(tr, c.mean ? c.mean.mse.toExponential(3) : '—'); $('all-metrics').append(tr); }
  const url = new URL(location); url.searchParams.set('setting', $('setting').value); history.replaceState(null, '', url);
  selectView();
}
function selectView() {
  const c = data.cases.find(c => c.case_id === $('scene').value);
  const prior = $('view').value;
  $('view').replaceChildren(...c.views.map(v => new Option(`视角 ${v.index}`, String(v.index))));
  if (c.views.some(v => String(v.index) === prior)) $('view').value = prior;
  $('view').disabled = false;
  show();
}
function show() {
  const c = data.cases.find(c => c.case_id === $('scene').value);
  const view = c.views.find(v => String(v.index) === $('view').value);
  $('case-title').textContent = c.scene;
  $('case-status').textContent = c.status;
  for (const label of ['truth', 'reference', 'astra']) { $(label).hidden = !view[label]; if (view[label]) $(label).src = view[label]; else $(label).removeAttribute('src'); }
  $('unavailable').hidden = Boolean(view.astra);
  $('unavailable').textContent = c.state === 'completed' ? '图像暂不可用。' : `${c.status}，暂无 Astra 渲染。`;
  $('reference-metric').textContent = `PSNR ${number(c.reference_mean.psnr, 2)} dB · SSIM ${number(c.reference_mean.ssim)}`;
  $('astra-metric').textContent = c.mean ? `PSNR ${number(c.mean.psnr, 2)} dB · SSIM ${number(c.mean.ssim)}` : '无有效指标';
  $('failure').hidden = !c.error;
  $('failure').textContent = c.error ? `${c.status}；此例暂不计入指标均值。` : '';

}
async function init() {
  try {
    const response = await fetch('data.json'); if (!response.ok) throw new Error('数据暂不可用');
    data = await response.json();
    const initial = new URL(location).searchParams.get('setting'); if (initial === '1' || initial === '2') $('setting').value = initial;
    $('setting').addEventListener('change', () => selectScene()); $('scene').addEventListener('change', selectView); $('view').addEventListener('change', show);
    selectScene(); $('loading').hidden = true;
  } catch (error) { $('loading').textContent = '结果暂未加载成功，请刷新重试。'; }
}
init();
