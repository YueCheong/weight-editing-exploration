'use strict';
const $ = id => document.getElementById(id);
let data;
function num(v, digits=3) { return Number.isFinite(v) ? v.toFixed(digits) : '—'; }
function metric(v) { return v ? `PSNR ${num(v.psnr,2)} dB · SSIM ${num(v.ssim)}` : '无完整评价指标'; }
function cell(row,value) { const el=document.createElement('td'); el.textContent=value; row.append(el); }
function setImage(id,path) { $(id).hidden=!path; if(path) $(id).src=path; else $(id).removeAttribute('src'); }
function current() { return data.scenes.find(s=>String(s.scene_index)===$('scene').value); }
function selectScene() {
  const s=current(); const prior=$('view').value;
  $('view').replaceChildren(...s.views.map(v=>new Option(`视角 ${v.index}`,String(v.index))));
  if(s.views.some(v=>String(v.index)===prior)) $('view').value=prior;
  $('view').disabled=false; show();
}
function show() {
  const s=current(),v=s.views.find(v=>String(v.index)===$('view').value);
  $('case-title').textContent=s.scene;
  setImage('truth',v.truth); setImage('baseline',v.baseline);
  $('baseline-unavailable').hidden=Boolean(v.baseline);
  $('baseline-metric').textContent=metric(s.baseline_mean);
  for(const b of ['262','528']) {
    const r=s.budgets[b]; setImage('budget-'+b,v[b]);
    $('status-'+b).textContent=r.status;
    $('unavailable-'+b).hidden=Boolean(v[b]);
    $('unavailable-'+b).textContent=r.failure_note||`${r.status}，暂无可展示的渲染。`;
    $('metric-'+b).textContent=metric(r.mean);
  }
  if(location.protocol!=='file:') {const url=new URL(location);url.searchParams.set('scene',s.scene_index);url.searchParams.set('view',v.index);history.replaceState(null,'',url);}
}
async function init() {
  try {
    if(window.E7_S4_DATA) data=window.E7_S4_DATA;
    else { const response=await fetch('data.json'); if(!response.ok) throw new Error('Unavailable'); data=await response.json(); }
    $('scene').replaceChildren(...data.scenes.map(s=>new Option(s.scene,String(s.scene_index))));
    const requested=new URL(location).searchParams.get('scene'),requestedView=new URL(location).searchParams.get('view');
    if(data.scenes.some(s=>String(s.scene_index)===requested)) $('scene').value=requested;
    else $('scene').value=String((data.scenes.find(s=>s.budgets['262'].mean||s.budgets['528'].mean)||data.scenes[0]).scene_index);
    $('scene').disabled=false;$('scene').addEventListener('change',selectScene);$('view').addEventListener('change',show);
    $('summary-rows').replaceChildren();
    const notes=[];
    for(const b of ['262','528']) {
      const s=data.budgets[b],tr=document.createElement('tr');
      for(const x of [b,s.completed,num(s.mean?.psnr,2),num(s.mean?.ssim),num(s.mean?.mse,5),s.paired_count,s.paired_delta?`${s.paired_delta.psnr>=0?'+':''}${num(s.paired_delta.psnr,2)} dB`:'—'])cell(tr,x);
      $('summary-rows').append(tr);
      if(s.failed||s.pending) notes.push(`${b}面片：${s.failed}例未达标或失败，${s.pending}例待完成`);
    }
    const pair=data.paired_budgets;
    const pairNote=pair.count?`两档预算共同完成${pair.count}个场景，528较262的平均PSNR变化为${num(pair.delta_528_minus_262.psnr,2)} dB。`:'';
    $('summary-note').textContent=(notes.length?notes.join('；')+'。':'')+'指标统计各组已完成场景；ΔPSNR仅比较与设置2共同完成的场景。'+pairNote;
    $('all-metrics').replaceChildren();
    for(const s of data.scenes) for(const b of ['262','528']) {
      const r=s.budgets[b],tr=document.createElement('tr');
      for(const x of [s.scene,b,r.status,r.actual_patches??'—',num(r.mean?.psnr,2),num(r.mean?.ssim),num(r.mean?.mse,5)])cell(tr,x);
      $('all-metrics').append(tr);
    }
    selectScene(); if(current().views.some(v=>String(v.index)===requestedView)) {$('view').value=requestedView;show();} $('loading').hidden=true;
  } catch(error) { $('loading').textContent='结果暂未加载成功，请刷新重试。'; }
}
init();
