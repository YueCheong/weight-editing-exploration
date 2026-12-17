/* Read-only views of saved experiment fields. No optimization or model editing. */
(() => {
  'use strict';
  const dimension = document.body.dataset.dimension;
  const methodKeys = ['full_one_step', 'full_iterative'];
  const labels = {original:'原始形状', target:'目标形状', full_one_step:'一次全参数求解', full_iterative:'全参数迭代拟合'};
  const subtitles = {original:'同一初始网络', target:'固定局部逆变形定义的目标', full_one_step:'更新 1 次后的真实输出', full_iterative:'更新 20 次后的真实输出'};
  const colors = {base:'#8796a7',target:'#e7b947',full_one_step:'#66b5e7',full_iterative:'#b99ae8',added:'#38b783',removed:'#ed7067'};
  const $ = id => document.getElementById(id);
  const state = {manifest:null, instance:0, task:0, method:'both', base:null, data:null, generation:0, mode:dimension==='2d'?'difference':'surface', yaw:-.72, pitch:.42, zoom:.95};
  const cache = new Map();
  const pointers = new Map();
  let frame = 0;

  async function readJSON(path) {
    if (cache.has(path)) return cache.get(path);
    const promise = (async () => {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 20000);
      try {
        const compressed = path.startsWith('assets/full-parameter-edit/instance-') && path.endsWith('.json');
        const response = await fetch(path + (compressed ? '.gz' : '') + '?v=20261208-lossless', {signal:controller.signal});
        if (!response.ok) throw new Error('HTTP ' + response.status);
        if (!compressed) return await response.json();
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
          const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
          return JSON.parse(await new Response(stream).text());
        }
        return JSON.parse(new TextDecoder().decode(bytes));
      } finally { clearTimeout(timeout); }
    })();
    cache.set(path, promise);
    if (cache.size > 24) cache.delete(cache.keys().next().value);
    try { return await promise; } catch (e) { cache.delete(path); throw e; }
  }
  function percent(v) { return (100*v).toFixed(2)+'%'; }
  function signed(v) { return (v>=0?'+':'')+(100*v).toFixed(2)+' 个百分点'; }
  function visibleMethods() { return state.method === 'both' ? methodKeys : [state.method]; }
  function visibleKeys() { return ['original','target',...visibleMethods()]; }
  function applyLocation() {
    const params = new URLSearchParams(location.search);
    const instance = Number(params.get('instance'));
    state.instance = Number.isInteger(instance) && instance>=1 && instance<=state.manifest.count ? instance-1 : 0;
    const task = state.manifest.taskMeta.findIndex(x => x.key===location.hash.slice(1));
    state.task = task >= 0 ? task : 0;
    const method = params.get('method');
    state.method = methodKeys.includes(method) ? method : 'both';
  }
  function updateLocation() {
    const url = new URL(location.href);
    url.searchParams.set('instance', state.instance+1);
    url.searchParams.set('method', state.method);
    url.hash = state.manifest.taskMeta[state.task].key;
    history.replaceState(null,'',url);
    const other = dimension==='2d'?'3d':'2d';
    $('other-view').href = 'full-parameter-edit-'+other+'.html'+url.search+url.hash;
  }
  function setStatus(message, error=false) {
    $('status').textContent = message;
    $('status').className = 'status'+(error?' error':'');
  }
  function failureReasons(m) {
    const reasons=[]; const threshold=state.data.operation==='delete'?.70:.40;
    if(m.target_voxels<4) reasons.push('目标变化体素不足 4 个');
    if(m.achievement<threshold) reasons.push('目标完成率低于 '+percent(threshold));
    if(m.precision<.70) reasons.push('修改精度低于 70%');
    if(m.protect>.10) reasons.push('保护区实体损伤超过 10%');
    if(m.leak>.05) reasons.push('目标外误新增超过原体积的 5%');
    if(Math.abs(m.component_delta)>2) reasons.push('连通体数量变化超过 2');
    if(m.target_iou_gain<=0) reasons.push('目标 IoU 没有改善');
    if(!m.valid) reasons.push('输出场不满足有效性条件');
    return reasons;
  }
  function renderMetrics() {
    $('metric-body').replaceChildren(); $('method-notes').replaceChildren();
    for (const method of visibleMethods()) {
      const m=state.data.methods[method].metrics;
      const values=[labels[method],percent(m.achievement),percent(m.precision),percent(m.protect),percent(m.leak),signed(m.target_iou_gain),(m.component_delta>=0?'+':'')+m.component_delta,m.success?'通过':'未通过'];
      const row=document.createElement('tr'); row.dataset.method=method;
      values.forEach((value,i)=>{const cell=document.createElement('td');cell.textContent=value;if(i===7)cell.className=m.success?'pass':'fail';row.appendChild(cell)});
      $('metric-body').appendChild(row);
      const note=document.createElement('div'); note.className='method-note';
      const title=document.createElement('b'); title.textContent=labels[method];
      const text=document.createElement('span'); const reasons=failureReasons(m);
      text.textContent=m.success?'满足该实验预先固定的全部成功条件。':'未通过条件：'+reasons.join('；')+'。';
      note.append(title,text); $('method-notes').appendChild(note);
    }
    const check=state.data.targetCheck, problems=[];
    if(check.changedVoxels<4)problems.push('目标变化体素不足 4 个');
    if(Math.abs(check.componentDelta)>2)problems.push('目标自身的连通体变化超过 2');
    $('target-warning').hidden=!problems.length;
    $('target-warning').textContent='目标判据自检：'+problems.join('；')+'。本例仍按原实验保留，不能把这类判据冲突都解释为编辑方法失败。';
  }
  function decode(encoded,size) {
    const out=new Uint8Array(size*size);let cursor=0;
    for(let i=0;i<encoded.length;i+=2){if(encoded[i+1]<0||cursor+encoded[i+1]>out.length)throw new Error('投影数据长度错误');out.fill(encoded[i],cursor,cursor+encoded[i+1]);cursor+=encoded[i+1]}
    if(cursor!==out.length)throw new Error('投影数据不完整');
    return out;
  }
  function renderPanels() {
    const panels=$('panels');panels.replaceChildren();panels.style.setProperty('--columns',visibleKeys().length);
    for(const key of visibleKeys()) {
      const panel=document.createElement('article');panel.className='panel '+key;panel.dataset.kind=key;
      const head=document.createElement('div');head.className='panel-head';
      const title=document.createElement('h2');title.textContent=labels[key];title.style.margin='0';title.style.fontSize='1rem';
      const sub=document.createElement('p');sub.textContent=subtitles[key];head.append(title,sub);panel.appendChild(head);
      if(dimension==='2d') {
        for(const [view,label] of [['top','俯视 · x–z'],['side','侧视 · y–z'],['front','正视 · x–y']]) {
          const plane=document.createElement('div');plane.className='plane';
          const heading=document.createElement('h3');heading.textContent=label;
          const box=document.createElement('div');box.className='plane-frame';
          const canvas=document.createElement('canvas');canvas.dataset.kind=key;canvas.dataset.view=view;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',labels[key]+'，'+label);
          box.appendChild(canvas);plane.append(heading,box);panel.appendChild(plane);
        }
      } else {
        const box=document.createElement('div');box.className='space';
        const canvas=document.createElement('canvas');canvas.dataset.kind=key;canvas.tabIndex=0;canvas.setAttribute('aria-label',labels[key]+'三维表面点云，可拖动旋转，滚轮缩放，方向键旋转');
        attach3D(canvas);box.appendChild(canvas);panel.appendChild(box);
        const note=document.createElement('div');note.className='space-note';note.textContent='与其他窗口同步视角 · 表面点云';panel.appendChild(note);
      }
      panels.appendChild(panel);
    }
    draw();
  }
  function draw2D() {
    const size=state.data.resolution;
    const bounds=state.base.bounds,extent=bounds[1].map((x,i)=>x-bounds[0][i]);
    for(const canvas of $('panels').querySelectorAll('canvas')) {
      const key=canvas.dataset.kind,view=canvas.dataset.view;
      const encoded=key==='original'?state.base.views[view]:key==='target'?state.data.target.views[view]:state.data.methods[key].views[view];
      const pixels=decode(encoded,size),ax=view==='side'?1:0,ay=view==='front'?1:2;
      const ratio=extent[ax]/extent[ay];canvas.width=Math.round(320*ratio);canvas.height=320;
      const ctx=canvas.getContext('2d');ctx.imageSmoothingEnabled=false;
      let palette;
      if(key==='original')palette=['#fff','#8796a7'];
      else if(state.mode==='silhouette')palette=['#fff','#526a80','#fff','#526a80'];
      else palette=['#fff','#8796a7','#e5665c',key==='target'?'#e5b52d':'#27a774'];
      for(let y=0;y<size;y++)for(let x=0;x<size;x++){ctx.fillStyle=palette[pixels[y*size+x]];ctx.fillRect(Math.floor(x*canvas.width/size),Math.floor(y*canvas.height/size),Math.ceil(canvas.width/size),Math.ceil(canvas.height/size))}
    }
    $('legend').textContent=state.mode==='silhouette'?'灰色表示占据；各列使用相同坐标范围与投影方向。':'灰：原始与当前轮廓重合　红：轮廓移除　黄：目标新增　绿：实际新增。投影可能遮挡内部差异，指标由完整 3D 体素计算。';
  }
  function queueDraw(){if(!frame)frame=requestAnimationFrame(()=>{frame=0;draw()})}
  function addPoints(output,flat,color,alpha,radius,width,height) {
    const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch),scale=Math.min(width,height)*.72*state.zoom;
    for(let i=0;i<flat.length;i+=3) {
      const x=flat[i]/10000,y=flat[i+1]/10000,z=flat[i+2]/10000;
      const rx=cy*x+sy*z,rz=-sy*x+cy*z,ry=cp*y-sp*rz,depth=sp*y+cp*rz,p=1/(1+.38*depth);
      output.push({x:width/2+rx*scale*p,y:height/2-ry*scale*p,z:depth,color,alpha,radius:radius*p});
    }
  }
  function draw3D() {
    for(const canvas of $('panels').querySelectorAll('canvas')) {
      const dpr=Math.min(window.devicePixelRatio||1,2),rect=canvas.getBoundingClientRect();
      const width=Math.max(1,Math.round(rect.width*dpr)),height=Math.max(1,Math.round(rect.height*dpr));
      if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height}
      const ctx=canvas.getContext('2d');ctx.fillStyle='#101d2b';ctx.fillRect(0,0,width,height);
      const key=canvas.dataset.kind,points=[];
      const add=(arr,c,a,r)=>addPoints(points,arr||[],c,a,r*dpr,width,height);
      if(key==='original')add(state.base.surface,colors.base,.94,1.35);
      else {
        const item=key==='target'?state.data.target:state.data.methods[key];
        if($('show-base').checked)add(state.base.surface,colors.base,.18,1.05);
        if(state.mode==='surface')add(item.surface,key==='target'?colors.target:colors[key],.96,1.4);
        else {add(item.removed,colors.removed,.95,1.8);add(item.added,key==='target'?colors.target:colors.added,.95,1.8)}
        if($('show-regions').checked&&key!=='target'){add(state.data.target.removed,colors.removed,.45,1.9);add(state.data.target.added,colors.target,.45,1.9)}
      }
      points.sort((a,b)=>b.z-a.z);
      for(const p of points){ctx.globalAlpha=p.alpha;ctx.fillStyle=p.color;ctx.beginPath();ctx.arc(p.x,p.y,Math.max(.8*dpr,p.radius),0,Math.PI*2);ctx.fill()}
      ctx.globalAlpha=1;
      if(!points.length){ctx.fillStyle='#b8c8d8';ctx.font=(14*dpr)+'px sans-serif';ctx.textAlign='center';ctx.fillText('没有可显示的点',width/2,height/2)}
    }
    $('legend').textContent=state.mode==='surface'?'灰：原始表面　黄：目标表面　蓝：一次求解　紫：20 次拟合。所有窗口共用相同坐标与视角。':'灰：原始表面　红：移除体素　黄：目标新增体素　绿：实际新增体素。';
  }
  function draw(){if(!state.base||!state.data)return;dimension==='2d'?draw2D():draw3D()}
  function resetCamera(){state.yaw=-.72;state.pitch=.42;state.zoom=.95;queueDraw()}
  function changeZoom(factor){state.zoom=Math.max(.35,Math.min(4,state.zoom*factor));queueDraw()}
  function attach3D(canvas) {
    canvas.addEventListener('pointerdown',e=>{pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});canvas.setPointerCapture(e.pointerId)});
    canvas.addEventListener('pointermove',e=>{
      if(!pointers.has(e.pointerId))return;
      const old=pointers.get(e.pointerId),before=[...pointers.values()];pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
      if(pointers.size===1){state.yaw+=(e.clientX-old.x)*.008;state.pitch=Math.max(-Math.PI/2,Math.min(Math.PI/2,state.pitch+(e.clientY-old.y)*.008));queueDraw()}
      else if(pointers.size===2){const after=[...pointers.values()];const dist=a=>Math.hypot(a[0].x-a[1].x,a[0].y-a[1].y);if(dist(before)>0)changeZoom(dist(after)/dist(before))}
    });
    for(const type of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(type,e=>pointers.delete(e.pointerId));
    canvas.addEventListener('wheel',e=>{e.preventDefault();changeZoom(Math.exp(-e.deltaY*.001))},{passive:false});
    canvas.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-'].includes(e.key)){e.preventDefault();if(e.key==='ArrowLeft')state.yaw-=.1;if(e.key==='ArrowRight')state.yaw+=.1;if(e.key==='ArrowUp')state.pitch=Math.max(-Math.PI/2,state.pitch-.1);if(e.key==='ArrowDown')state.pitch=Math.min(Math.PI/2,state.pitch+.1);if(e.key==='+')changeZoom(1.15);if(e.key==='-')changeZoom(1/1.15);queueDraw()}});
  }
  async function loadCase() {
    const generation=++state.generation,entry=state.manifest.instances[state.instance],task=state.manifest.taskMeta[state.task];
    state.base=null;state.data=null;$('panels').replaceChildren();$('metric-body').replaceChildren();$('method-notes').replaceChildren();$('target-warning').hidden=true;
    $('instances').value=state.instance;$('tasks').value=state.task;$('methods').value=state.method;
    $('task-title').textContent=task.title;$('task-prompt').textContent=task.prompt;
    $('error').hidden=true;$('loading').hidden=false;setStatus('正在加载模型 '+entry.index+' / '+state.manifest.count+' · '+task.title);updateLocation();
    try {
      const [base,data]=await Promise.all([readJSON(entry.base),readJSON(entry.tasks[task.key])]);
      if(generation!==state.generation)return;
      if(base.shapeId!==entry.shapeId||data.shapeId!==entry.shapeId||data.task!==task.key)throw new Error('案例数据不匹配');
      state.base=base;state.data=data;setStatus('模型 '+entry.index+' / '+state.manifest.count+' · '+entry.shapeId+' · 80³ 真实输出场');
      renderPanels();renderMetrics();$('loading').hidden=true;
    } catch(e) {
      if(generation!==state.generation)return;
      $('loading').hidden=true;$('error').hidden=false;setStatus('加载失败：'+e.message,true);
    }
  }
  function setupControls() {
    state.manifest.instances.forEach((item,i)=>{const o=document.createElement('option');o.value=i;o.textContent=String(item.index).padStart(2,'0')+' · '+item.shapeId.slice(0,14)+'…';$('instances').appendChild(o)});
    state.manifest.taskMeta.forEach((item,i)=>{const o=document.createElement('option');o.value=i;o.textContent=item.title;$('tasks').appendChild(o)});
    $('instances').onchange=()=>{state.instance=Number($('instances').value);loadCase()};
    $('tasks').onchange=()=>{state.task=Number($('tasks').value);loadCase()};
    $('methods').onchange=()=>{state.method=$('methods').value;updateLocation();if(state.data){renderPanels();renderMetrics()}};
    $('prev').onclick=()=>{state.instance=(state.instance+state.manifest.count-1)%state.manifest.count;loadCase()};
    $('next').onclick=()=>{state.instance=(state.instance+1)%state.manifest.count;loadCase()};
    $('retry').onclick=()=>state.manifest?loadCase():init();
    $('mode-buttons').onclick=e=>{const b=e.target.closest('button[data-mode]');if(!b)return;state.mode=b.dataset.mode;document.querySelectorAll('#mode-buttons button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));draw()};
    if(dimension==='3d'){
      $('views').onclick=e=>{const b=e.target.closest('button[data-view]');if(!b)return;const v=b.dataset.view;state.yaw=v==='side'?Math.PI/2:0;state.pitch=v==='top'?Math.PI/2:0;state.zoom=.95;queueDraw()};
      $('reset').onclick=resetCamera;$('zoom-in').onclick=()=>changeZoom(1.2);$('zoom-out').onclick=()=>changeZoom(1/1.2);
      $('show-base').onchange=draw;$('show-regions').onchange=draw;
      window.addEventListener('resize',queueDraw);
    }
    window.addEventListener('popstate',()=>{applyLocation();loadCase()});
    window.addEventListener('hashchange',()=>{applyLocation();loadCase()});
  }
  async function init(){
    try{state.manifest=await readJSON('assets/full-parameter-edit/manifest.json');applyLocation();setupControls();await loadCase()}
    catch(e){$('loading').hidden=true;$('error').hidden=false;setStatus('清单加载失败：'+e.message,true);$('retry').onclick=init}
  }
  init();
})();
