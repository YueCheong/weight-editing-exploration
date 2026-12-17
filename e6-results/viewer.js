/* Display saved E6 results; metrics come from the reviewed summary. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const preset=name=>({yaw:name==='side'?-Math.PI/2:name==='oblique'?-.65:0,pitch:name==='top'?Math.PI/2:name==='oblique'?.45:0,roll:name==='side'?-Math.PI/2:0,zoom:1.5});
  const state={entries:[],index:0,mode:new URLSearchParams(location.search).get('view')==='2d'?'2d':'3d',camera:preset('oblique'),points:null,clouds:null,loadId:0};
  let modulePromise,views=[],frameId=0,controller;
  const pointers=new Map(),cache=new Map();
  const current=()=>state.entries[state.index];
  const number=(value,places)=>Number.isFinite(value)?value.toFixed(places):'—';
  function recordLocation(){const url=new URL(location.href);url.searchParams.set('view',state.mode);url.hash=current().case_id;history.replaceState(null,'',url);}
  async function read(url,signal,json=false){
    const response=await fetch(url,{signal});if(!response.ok)throw new Error('HTTP '+response.status);
    let bytes=await response.arrayBuffer();const head=new Uint8Array(bytes);
    if(head[0]===31&&head[1]===139)bytes=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    return json?JSON.parse(new TextDecoder().decode(bytes)):bytes;
  }
  async function meshSupport(){
    if(!modulePromise)modulePromise=import('./mesh-viewer.js?v=compact-1').catch(error=>{modulePromise=null;throw error;});
    const module=await modulePromise;
    if(!views.length){const pending=[];try{for(const key of ['hull','astra'])pending.push(new module.MeshView(document.querySelector('[data-mesh="'+key+'"]'),$(key+'-notice')));views=pending;}catch(error){for(const view of pending)view.renderer.dispose();throw error;}}
    return module;
  }
  // Deterministic area-weighted samples for display only, not evaluation points.
  function surfacePoints(mesh,count=4096){
    const {positions:p,triangles:t}=mesh,areas=new Float64Array(t.length/3);
    let total=0,seed=20261209;
    const random=()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
    for(let face=0;face<areas.length;face++){
      const a=t[face*3]*3,b=t[face*3+1]*3,c=t[face*3+2]*3;
      const ux=p[b]-p[a],uy=p[b+1]-p[a+1],uz=p[b+2]-p[a+2],vx=p[c]-p[a],vy=p[c+1]-p[a+1],vz=p[c+2]-p[a+2];
      total+=Math.hypot(uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx)/2;areas[face]=total;
    }
    if(!(total>0))throw new Error('Empty surface');
    const points=new Float32Array(count*3);
    for(let i=0;i<count;i++){
      const target=random()*total;let lo=0,hi=areas.length-1;
      while(lo<hi){const mid=(lo+hi)>>>1;if(areas[mid]<=target)lo=mid+1;else hi=mid;}
      const a=t[lo*3]*3,b=t[lo*3+1]*3,c=t[lo*3+2]*3,r=Math.sqrt(random()),s=random();
      for(let axis=0;axis<3;axis++)points[i*3+axis]=(1-r)*p[a+axis]+r*(1-s)*p[b+axis]+r*s*p[c+axis];
    }
    return points;
  }
  function renderTable(manifest){
    const metricKeys=['fscore','convex_hull_fscore','chamfer_l1','convex_hull_chamfer_l1'];
    $('all-metrics').replaceChildren();
    for(const [index,entry] of state.entries.entries()){
      const row=document.createElement('tr');row.dataset.case=entry.case_id;
      const cell=document.createElement('td'),link=document.createElement('a');link.href='#'+entry.case_id;link.textContent=entry.case_id;
      link.addEventListener('click',e=>{e.preventDefault();selectCase(index);$('comparison').scrollIntoView({behavior:'smooth'});});cell.append(link);row.append(cell);
      metricKeys.forEach((key,i)=>{const td=document.createElement('td');td.textContent=number(entry[key],i<2?3:5);row.append(td);});$('all-metrics').append(row);
    }
    const row=document.createElement('tr'),label=document.createElement('th');label.scope='row';label.textContent='均值（'+manifest.count+' 个）';row.append(label);
    metricKeys.forEach((key,i)=>{const td=document.createElement('td');td.textContent=number(manifest.statistics[key].mean,i<2?3:5);row.append(td);});$('mean-metrics').replaceChildren(row);
  }
  function selectCase(index){
    if(!state.entries.length)return;
    state.index=clamp(index,0,state.entries.length-1);const entry=current(),id=entry.case_id;
    $('objects').value=id;$('previous').disabled=state.index===0;$('next').disabled=state.index===state.entries.length-1;
    $('position').textContent=(state.index+1)+' / '+state.entries.length;$('case-title').textContent=id;
    $('hull-metric').textContent='F-score '+number(entry.convex_hull_fscore,3)+' · 距离 '+number(entry.convex_hull_chamfer_l1,5);
    $('astra-metric').textContent='F-score '+number(entry.fscore,3)+' · 距离 '+number(entry.chamfer_l1,5);
    for(const [element,path] of [['original-link',id+'_3d.png'],['projection-link',id+'.png'],['source-link','source/'+id+'.py'],['weights-link','weights/'+id+'.npz'],['input-link','inputs/'+id+'.npy']])$(element).href=path;
    $('original-image').src=id+'_3d.png';$('original-image').alt=id+' 的输入、参考曲面、凸包与 Astra 原始对照';$('fallback-image').src=id+'_3d.png';
    document.querySelectorAll('[data-case]').forEach(row=>row.classList.toggle('selected',row.dataset.case===id));
    recordLocation();loadCase();
  }
  async function loadCase(){
    const entry=current();if(!entry)return;const token=++state.loadId;controller?.abort();controller=new AbortController();const signal=controller.signal;
    const requestController=controller,timer=setTimeout(()=>requestController.abort(),25000);
    state.points=null;state.clouds=null;pointers.clear();views.forEach(v=>v.clear());queueDraw();
    $('load-status').hidden=false;$('load-status').textContent='正在加载 '+entry.case_id+'…';$('retry').hidden=true;$('fallback').hidden=true;
    document.body.dataset.loadState='loading';
    try{
      let data=cache.get(entry.case_id);
      const module=await meshSupport();
      if(!data){
        const prefix='viewer-data/'+entry.case_id;
        const [points,hull,astra]=await Promise.all([read(prefix+'-input.json',signal,true),read(prefix+'-hull.mesh.gz',signal),read(prefix+'-astra.mesh.gz',signal)]);
        if(points.length!==entry.input_count*3||points.some(x=>!Number.isFinite(x)||Math.abs(x)>.60001))throw new Error('Invalid input coordinates');
        data={points:Float32Array.from(points),meshes:[module.decodeMesh(hull),module.decodeMesh(astra)]};
        data.clouds={input:data.points,hull:surfacePoints(data.meshes[0]),astra:surfacePoints(data.meshes[1])};cache.set(entry.case_id,data);
      }
      if(token!==state.loadId)return;
      state.points=data.points;state.clouds=data.clouds;views.forEach((view,i)=>view.setMesh(data.meshes[i],entry.ground_y,data.points));
      $('load-status').hidden=true;document.body.dataset.loadState='ready';queueDraw();
    }catch(error){
      if(token!==state.loadId)return;
      $('load-status').textContent='交互视图加载失败，请重试或查看下方原始对照图。';$('retry').hidden=false;$('fallback').hidden=false;
      for(const key of ['hull','astra']){$(key+'-notice').textContent='暂时无法显示';$(key+'-notice').hidden=false;}
      document.body.dataset.loadState='error';
    }finally{clearTimeout(timer);}
  }
  function setMode(mode){
    state.mode=mode;state.camera=preset(mode==='2d'?'top':'oblique');document.body.dataset.mode=mode;pointers.clear();
    document.querySelectorAll('[data-mode]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.mode===mode)));
    document.querySelector('[data-view="oblique"]').hidden=mode==='2d';
    $('view-help').textContent=mode==='2d'?'固定投影：可切换正视、俯视、侧视；两排窗口同步缩放。':'拖动旋转，滚轮或双指缩放；两排窗口同步。';
    if(current())recordLocation();queueDraw();
  }
  function project(x,y,z,width,height){
    const c=state.camera,cy=Math.cos(c.yaw),sy=Math.sin(c.yaw),cp=Math.cos(c.pitch),sp=Math.sin(c.pitch),cr=Math.cos(c.roll),sr=Math.sin(c.roll);
    const a=cy*x+sy*z,b=-sy*x+cy*z,v=cp*y-sp*b,depth=sp*y+cp*b,p=state.mode==='2d'?1:1/(1-.25*depth),scale=Math.min(width,height)*.58*c.zoom;
    return {x:width/2+(cr*a-sr*v)*scale*p,y:height/2-(sr*a+cr*v)*scale*p,z:depth,p};
  }
  function queueDraw(){if(!frameId)frameId=requestAnimationFrame(()=>{frameId=0;draw();});}
  function draw(){
    const colors={input:'#36566a',hull:'#bea98a',astra:'#168e8b'};
    for(const canvas of document.querySelectorAll('[data-cloud]')){
    const rect=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2),points=state.clouds?.[canvas.dataset.cloud];
    const w=Math.round(rect.width*dpr),h=Math.round(rect.height*dpr);if(!w||!h)continue;
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    const ctx=canvas.getContext('2d');ctx.fillStyle='#f6f8fb';ctx.fillRect(0,0,w,h);
    if(points){const dots=[];for(let i=0;i<points.length;i+=3)dots.push(project(points[i],points[i+1],points[i+2],w,h));dots.sort((a,b)=>a.z-b.z);
      ctx.fillStyle=colors[canvas.dataset.cloud];ctx.globalAlpha=.88;for(const point of dots){ctx.beginPath();ctx.arc(point.x,point.y,1.4*dpr*point.p,0,Math.PI*2);ctx.fill();}ctx.globalAlpha=1;
    }
    }
    for(const view of views)view.render(state.camera,state.mode==='2d',false);
  }
  function zoom(factor){state.camera.zoom=clamp(state.camera.zoom*factor,.5,3.5);queueDraw();}
  function bindCanvas(canvas){
    canvas.addEventListener('pointerdown',e=>{if(e.pointerType==='mouse'&&e.button!==0)return;if(state.mode==='2d'&&e.pointerType==='touch')return;pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove',e=>{if(!pointers.has(e.pointerId))return;const before=[...pointers.values()],old=pointers.get(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
      if(pointers.size===1&&state.mode==='3d'){state.camera.yaw+=(e.clientX-old.x)*.008;state.camera.pitch=clamp(state.camera.pitch+(e.clientY-old.y)*.008,-Math.PI/2,Math.PI/2);queueDraw();}
      else if(pointers.size===2){const distance=a=>Math.hypot(a[0].x-a[1].x,a[0].y-a[1].y);if(distance(before)>0)zoom(distance([...pointers.values()])/distance(before));}
    });
    for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,e=>pointers.delete(e.pointerId));
    canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.001));},{passive:false});
    canvas.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','r','R'].includes(e.key))return;e.preventDefault();
      if(state.mode==='3d'){if(e.key==='ArrowLeft')state.camera.yaw-=.1;if(e.key==='ArrowRight')state.camera.yaw+=.1;if(e.key==='ArrowUp')state.camera.pitch=clamp(state.camera.pitch-.1,-Math.PI/2,Math.PI/2);if(e.key==='ArrowDown')state.camera.pitch=clamp(state.camera.pitch+.1,-Math.PI/2,Math.PI/2);}
      if(e.key==='+')zoom(1.15);if(e.key==='-')zoom(1/1.15);if(e.key.toLowerCase()==='r')state.camera=preset(state.mode==='2d'?'top':'oblique');queueDraw();
    });
  }
  async function init(){
    try{
      const manifest=await read('viewer-data/manifest.json',AbortSignal.timeout(25000),true);
      if(manifest.count!==20||manifest.cases.length!==20)throw new Error('Invalid case count');
      state.entries=manifest.cases;renderTable(manifest);$('objects').replaceChildren();
      for(const entry of state.entries){const option=document.createElement('option');option.value=entry.case_id;option.textContent=entry.case_id;$('objects').append(option);}$('objects').disabled=false;
      const index=state.entries.findIndex(x=>x.case_id===location.hash.slice(1));setMode(state.mode);selectCase(index<0?0:index);
    }catch(error){$('case-title').textContent='案例数据加载失败';$('load-status').textContent='请重试，或使用下方原始结果下载。';$('retry').hidden=false;document.body.dataset.loadState='error';}
  }
  document.querySelectorAll('canvas').forEach(bindCanvas);
  document.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>{state.camera=preset(b.dataset.view);queueDraw();}));
  $('previous').addEventListener('click',()=>selectCase(state.index-1));$('next').addEventListener('click',()=>selectCase(state.index+1));
  $('objects').addEventListener('change',e=>selectCase(state.entries.findIndex(x=>x.case_id===e.target.value)));
  $('zoom-in').addEventListener('click',()=>zoom(1.18));$('zoom-out').addEventListener('click',()=>zoom(1/1.18));
  $('reset').addEventListener('click',()=>{state.camera=preset(state.mode==='2d'?'top':'oblique');queueDraw();});
  $('retry').addEventListener('click',()=>state.entries.length?loadCase():init());
  window.addEventListener('resize',queueDraw);window.addEventListener('blur',()=>pointers.clear());
  window.addEventListener('hashchange',()=>{const index=state.entries.findIndex(x=>x.case_id===location.hash.slice(1));if(index>=0)selectCase(index);});
  if(typeof ResizeObserver!=='undefined'){const observer=new ResizeObserver(queueDraw);document.querySelectorAll('.canvas-box').forEach(box=>observer.observe(box));}
  init();
})();
