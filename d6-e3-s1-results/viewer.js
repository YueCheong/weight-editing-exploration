'use strict';
(() => {
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g,c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const states = {completed:'已完成生成',calling_semantic:'生成中',evaluating_semantic:'评价中',queued:'排队中',waiting_static_review:'待静态审查',input_rejected:'静态输入前置失败',input_unavailable:'静态输入待恢复',failed_complete_output:'完整响应未通过检查',failed_transport:'连接恢复中',blocked_unresolved_request:'请求待恢复',failed_supervisor:'运行错误',reserved_recovery_worker:'恢复中',retry_pending:'连接恢复中'};
  const verdicts = {pass:'符合主要动作',partial:'部分符合',fail:'不符合',unclear:'无法确认',pending:'待审查'};
  let data, revision = '', group = 'semantic';
  const cards = new Map();
  const num = (n,d=3) => Number.isFinite(n) ? n.toFixed(d) : '—';
  const state = c => states[c.state] || c.state || '待执行';
  function asset(value) {
    if (typeof value !== 'string' || value.startsWith('//')) return '';
    try { const u = new URL(value,document.baseURI); return u.origin === location.origin && /^https?:$/.test(u.protocol) ? u.href : ''; } catch { return ''; }
  }
  function link(c,key,label) { const href = asset(c.assets?.[key]); return href ? `<a href="${esc(href)}" target="_blank" rel="noreferrer">${esc(label)}</a>` : ''; }
  function paragraph(label,value) { return value ? `<p><strong>${esc(label)}</strong>${esc(value)}</p>` : ''; }
  function list(label,items) { if(!Array.isArray(items))return paragraph(label+'：',typeof items==='string'?items:''); return items.length ? `<p><strong>${esc(label)}</strong></p><ul>${items.map(s=>`<li>${esc(s)}</li>`).join('')}</ul>` : ''; }
  const observer = new IntersectionObserver(entries => entries.forEach(e => {
    const v=e.target;
    if(e.isIntersecting && !document.hidden) { if(v.dataset.src){v.src=v.dataset.src;delete v.dataset.src;} v.play().catch(()=>{}); }
    else v.pause();
  }),{rootMargin:'100px',threshold:.05});
  function cardMarkup(c) {
    const done = c.state === 'completed', semantic = c.group === 'semantic', m=c.metrics||{}, r=c.instruction_review||{}, obs=c.blind_review?.observation;
    const initial = semantic ? m.initial_vs_static_mlp : m.initial_vs_static;
    const video=asset(c.assets?.video), label=c.label||c.object_id||c.case_id;
    const frameCount=m.surface_frames??m.all_times?.surface_frames??31;
    return `<div class="cardhead"><span class="id">${esc(c.case_id)}</span><h2>${esc(label)}</h2><p class="instruction">${esc(c.motion_text)}</p><span class="badge ${done?'done':''}">${esc(state(c))}</span></div>
      ${done&&video?`<video class="preview" data-src="${esc(video)}" muted loop playsinline controls preload="none" aria-label="${esc(label)}：参考形状与生成动作"></video>`:`<div class="placeholder">${esc(state(c))}</div>`}
      <div class="cardbody">${done?`<div class="metrics">初始形状 F-score：${num(initial?.fscore)}<br>有表面：${frameCount} / 31 帧</div><p class="links">${link(c,'video','放大查看动画')}</p>
      ${semantic?`<details class="review"><summary>动作观察与指令对照</summary>${paragraph('观察：',r.core_action||obs?.action_description||'待完成。')}${paragraph('对照：',verdicts[r.instruction_match]||'待审查')}</details>`:''}`:'<p class="metrics">完成后将在下一发布批次加入。</p>'}</div>`;
  }
  function render() {
    if(!data)return;
    const kind=$('#filter').value,q=$('#search').value.trim().toLowerCase();
    const rows=(data[group]?.cases||[]).filter(c=>(kind==='all'||(kind==='available'?c.state==='completed':c.state!=='completed'))&&(!q||[c.case_id,c.label,c.object_id,c.subject_identity,c.motion_text].join(' ').toLowerCase().includes(q)));
    $('#shown').textContent=`显示 ${rows.length} 个案例`;$('#empty').hidden=rows.length>0;$('#empty').textContent='没有符合当前筛选条件的案例。';
    $('#preview-note').textContent=group==='semantic'?'每新增 10 个完成案例更新一次，结束时补齐尾批。动画左侧是初始静态 MLP，右侧是动态输出。':'动画左侧是文本规定的坐标运动参考，右侧是动态输出。';
    const visible=new Set(rows.map(c=>group+'/'+c.case_id));
    for(const [key,item] of cards)if(!visible.has(key)){item.node.querySelectorAll('video').forEach(v=>{observer.unobserve(v);v.pause();});item.node.remove();cards.delete(key);}
    const host=$('#cases');
    rows.forEach((c,index)=>{
      const key=group+'/'+c.case_id,signature=JSON.stringify(c);let item=cards.get(key);
      if(!item){item={node:document.createElement('article'),signature:''};item.node.className='card';item.node.id=c.case_id;cards.set(key,item);}
      if(item.signature!==signature){const opened=[...item.node.querySelectorAll('details')].map(d=>d.open);item.node.querySelectorAll('video').forEach(v=>{observer.unobserve(v);v.pause();});item.node.innerHTML=cardMarkup(c);item.node.querySelectorAll('details').forEach((d,i)=>d.open=opened[i]||false);item.node.querySelectorAll('video').forEach(v=>{v.muted=true;observer.observe(v);});item.signature=signature;}
      if(host.children[index]!==item.node)host.insertBefore(item.node,host.children[index]||null);
    });
    showStatus();
  }
  function showStatus(){if(!data)return;const stamp=new Date(data.snapshot_at_utc).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false});const total=group==='semantic'?40:10;$('#status').textContent=`已发布 ${data[group]?.completed||0}/${total} 个完成案例 · 更新：${stamp}（北京时间）`;}
  function changeGroup(next){group=next;render();}
  async function refresh(){const button=$('#refresh');button.disabled=true;try{const response=await fetch('api/status.json',{cache:'no-store'});if(!response.ok)throw new Error('暂时无法读取结果（'+response.status+'）');const next=await response.json();$('#status').classList.remove('error');const signature=JSON.stringify(next);if(signature!==revision){data=next;revision=signature;render();}else showStatus();}catch(e){$('#status').textContent=e.message;$('#status').classList.add('error');}finally{button.disabled=false;}}
  $('#refresh').addEventListener('click',refresh);$('#filter').addEventListener('change',render);$('#search').addEventListener('input',render);
  $('#group').addEventListener('change',e=>changeGroup(e.target.value));
  document.addEventListener('visibilitychange',()=>{if(document.hidden)document.querySelectorAll('video').forEach(v=>v.pause());else{refresh();document.querySelectorAll('video').forEach(v=>{observer.unobserve(v);observer.observe(v);});}});
  setInterval(()=>{if(!document.hidden)refresh();},30000);refresh();
})();
