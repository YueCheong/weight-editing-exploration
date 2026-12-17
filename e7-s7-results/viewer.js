'use strict';
const $ = id => document.getElementById(id);
let data;
const num = (v, digits=3) => Number.isFinite(v) ? v.toFixed(digits) : '—';
const metric = v => v ? `PSNR ${num(v.psnr,2)} dB · SSIM ${num(v.ssim)}` : '无完整评价指标';
function cell(row,value) { const el=document.createElement('td'); el.textContent=value; row.append(el); }
function setImage(id,path) { $(id).hidden=!path; if(path) $(id).src=path; else $(id).removeAttribute('src'); }
function current() { return data.scenes.find(s=>String(s.scene_index)===$('scene').value); }
function selectScene() {
  const s=current(), prior=$('view').value;
  $('view').replaceChildren(...s.views.map(v=>new Option(`视角 ${v.index}`,String(v.index))));
  if(s.views.some(v=>String(v.index)===prior)) $('view').value=prior;
  $('view').disabled=false; show();
}
function show() {
  const s=current(), v=s.views.find(v=>String(v.index)===$('view').value);
  $('case-title').textContent=s.scene;
  for(const key of ['truth','baseline','astra','reference']) setImage(key,v[key]);
  $('baseline-unavailable').hidden=Boolean(v.baseline);
  $('baseline-metric').textContent=metric(s.baseline_mean);
  $('reference-metric').textContent=metric(s.reference_mean);
  $('status-astra').textContent=s.status;
  $('unavailable-astra').hidden=Boolean(v.astra);
  $('unavailable-astra').textContent=s.failure_note||(s.state==='constructed'&&data.execution_notice?'网络已构造；GPU评测尚未运行，暂无渲染或画质指标。':`${s.status}，暂无可展示的渲染。`);
  $('astra-metric').textContent=metric(s.mean);
  const d=s.diagnostics||{};
  $('case-diagnostics').textContent='原始构造记录：'+(Object.entries(d).map(([k,v])=>`${k}=${v}`).join('；')||'未记录可选计数');
  $('reviewed-method-summary').textContent=s.reviewed_method_summary||'尚无源码审查摘要。';
  $('construction-description').textContent=s.construction_description||'未收到完整方法说明。';
  $('capacity-description').textContent=s.capacity_description||'未收到完整容量说明。';
  if(location.protocol!=='file:') {
    const url=new URL(location); url.searchParams.set('scene',s.scene_index);
    url.searchParams.set('view',v.index); history.replaceState(null,'',url);
  }
}
async function init() {
  try {
    if(window.E7_S7_DATA) data=window.E7_S7_DATA;
    else { const r=await fetch('data.json'); if(!r.ok) throw new Error('Unavailable'); data=await r.json(); }
    $('scene').replaceChildren(...data.scenes.map(s=>new Option(s.scene,String(s.scene_index))));
    const query=new URL(location).searchParams;
    $('scene').value=String((data.scenes.find(s=>String(s.scene_index)===query.get('scene'))||data.scenes.find(s=>s.mean)||data.scenes[0]).scene_index);
    $('scene').disabled=false; $('scene').addEventListener('change',selectScene); $('view').addEventListener('change',show);
    const s=data.summary;
    const runNotice=document.createElement('p');runNotice.className='notice';
    runNotice.textContent=`${data.is_final?'本轮已结束':data.execution_notice?'等待GPU评测授权':'运行中'}：10个场景中完成构造与评价${s.completed}个，失败${s.failed}个。`+
      (data.execution_notice||'')+
      (data.is_final&&!s.completed?'设置7未生成可评测网络，暂无画质指标；下方保留原设置2和拟合NeRF参考图。':'');
    $('comparison').prepend(runNotice);
    const rows=[['设置7完成场景','设置7',s.completed,s.mean],
                ['相同完成场景','拟合 NeRF',s.completed,s.reference_mean],
                ['与设置2配对','设置7',s.paired_count,s.paired_mean],
                ['与设置2配对','设置2',s.paired_count,s.paired_baseline_mean]];
    for(const [scope,label,n,m] of rows) {
      const tr=document.createElement('tr');
      for(const x of [scope,label,n,num(m?.psnr,2),num(m?.ssim),num(m?.mse,5)]) cell(tr,x);
      $('summary-rows').append(tr);
    }
    $('summary-note').textContent=`共10例：完成${s.completed}，失败${s.failed}，待完成${s.pending}。`+
      (s.paired_delta?`共同完成${s.paired_count}例，设置7较设置2的平均PSNR变化为${s.paired_delta.psnr>=0?'+':''}${num(s.paired_delta.psnr,2)} dB。`:'暂无可配对的完整结果。')+
      '失败单列，指标均值只统计完成全部四视角的场景。';
    $('assessment-note').textContent=data.assessment.status+'。配对完成 '+s.paired_count+'/'+data.assessment.baseline_completed_count+' 例；完整数值条件：'+(data.assessment.numerical_pass?'通过':'尚未通过')+'。'+(data.assessment.visual_review?.summary||'视觉检查尚未完成。');
    if(s.failure_stages) $('summary-note').textContent+='失败位置：'+Object.entries(s.failure_stages).map(([label,n])=>`${label}${n}例`).join('；')+'。';
    for(const r of data.scenes) {
      const tr=document.createElement('tr');
      for(const x of [r.scene,r.status,r.failure_stage||'—',num(r.mean?.psnr,2),num(r.mean?.ssim),num(r.mean?.mse,5),num(r.baseline_mean?.psnr,2)]) cell(tr,x);
      $('all-metrics').append(tr);
      const dr=document.createElement('tr'),d=r.diagnostics||{};
      for(const x of [r.scene,r.status,Object.entries(d).map(([k,v])=>`${k}=${v}`).join('；')||'—']) cell(dr,x);
      $('diagnostic-rows').append(dr);
    }
    selectScene();
    if(current().views.some(v=>String(v.index)===query.get('view'))) { $('view').value=query.get('view'); show(); }
    $('loading').hidden=true;
  } catch(error) { $('loading').textContent='结果暂未加载成功，请刷新重试。'; }
}
init();
