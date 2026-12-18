'use strict';
const $=s=>document.querySelector(s),root=$('#cases'),zoom=$('#zoom');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let all=[],paused=matchMedia('(prefers-reduced-motion: reduce)').matches,large=null;
const visible=new Set(),players=new Map(),cache=new Map();
const observer=new IntersectionObserver(es=>{
 for(const e of es){
  const p=players.get(e.target);
  if(!p)continue;
  if(e.isIntersecting){visible.add(p);p.load()}else visible.delete(p);
 }
});
function getCloud(c){
 if(!cache.has(c.id))cache.set(c.id,fetch(c.assets.cloud).then(async r=>{
  if(!r.ok)throw Error(r.status);
  const buf=await r.arrayBuffer();
  if(buf.byteLength!==6*c.counts.reduce((a,b)=>a+b,0))throw Error('文件长度错误');
  return new Int16Array(buf);
 }).catch(e=>{cache.delete(c.id);throw e}));
 return cache.get(c.id);
}
function build(c,big=false,source=null){
 const el=document.createElement('article'),plane=c.id.startsWith('plane'),m=c.metrics;
 if(!big)el.id=c.id;
 el.innerHTML='<div class="top"><div class="ident"><a href="#'+c.id+'">'+c.id+'</a><span>'+(plane?'HyperDiffusion':'inr2vec · ModelNet40')+'</span></div><h2>'+esc(c.label)+'</h2><p>'+esc(c.text)+'</p></div>';
 const v=c.inheritance;
 const audit=v?'<p>已逐字节核对原网络的 '+v.identical_tensors+' 个张量，全部 '+v.original_params.toLocaleString()+' 个参数保持一致。新增的 '+v.added_params+' 个参数与模型提交的三个矩阵一致。</p><p>静态权重文件 SHA-256<br><code>'+esc(v.static_sha)+'</code></p><p>动态权重文件 SHA-256<br><code>'+esc(v.dynamic_sha)+'</code></p>':'';
 const provenance='<details><summary>网络来源与核验</summary><p>'+esc(c.source)+'<br><code>'+esc(c.member)+'</code></p><p>检查点 SHA-256<br><code>'+esc(c.hash)+'</code></p>'+audit+(m?'<p>动态网络共 '+c.params.toLocaleString()+' 个参数。首帧最大场值差 '+m.initial_field_max_abs+'，双向平均最近距离 '+m.initial_chamfer+'。全域静态表面'+(m.static_edge?'已触边':'未触边')+'，动态表面 '+m.edge_frames+' 帧触边。与首帧比较，'+m.changed_frames+' 帧有网格点场值变号。</p>':'')+'<a href="legacy.html#'+c.id+'" target="_blank" rel="noopener">查看旧版同一案例 ↗</a></details>';
 if(!c.available){
  el.innerHTML+='<div class="failure">'+(c.state==='failed_transport'?'上游未返回完整响应，暂无动态网络。':c.state==='failed_output'?'完整响应未通过权重校验。':'尚未完成评测。')+'</div><div class="bottom">'+provenance+'</div>';
  return {el};
 }
 el.innerHTML+='<div class="labels"><span>原静态 MLP</span><span>动态 MLP</span></div><canvas aria-label="'+esc(c.label)+'，拖动可同步旋转"></canvas><div class="bottom"><div class="controls"><button class="play"></button><button class="zero">首帧</button><input aria-label="时间帧" type="range" value="0" min="0" max="30"><output></output></div><div class="controls"><button class="mix">叠加</button><button class="reset">复位</button>'+(plane?'<button class="domain"></button>':'')+(big?'':'<button class="expand" style="margin-left:auto">放大</button>')+'</div><div class="facts"><span>首帧 F-score '+m.initial_fscore.toFixed(3)+'</span><span>有表面 '+m.surface_frames+'/31 帧</span>'+(m.edge_frames?'<span class="warn">触边 '+m.edge_frames+' 帧</span>':'')+'</div>'+(c.note?'<p class="note">'+esc(c.note)+'</p>':'')+provenance+'</div>';
 const q=s=>el.querySelector(s),cv=q('canvas'),ctx=cv.getContext('2d'),range=q('input');
 const offsets=[];let off=0;
 for(const count of c.counts){offsets.push(off);off+=count*3}
 const p={el,c,i:0,a:.68,b:plane?.49:.34,full:!plane,overlay:false,playing:!paused,hold:0,data:null,drag:null};
 if(source)for(const k of ['i','a','b','full','overlay','playing'])p[k]=source[k];
 function controls(){
  range.value=p.i;q('output').textContent='t = '+(p.i/30).toFixed(2);
  q('.play').textContent=p.playing?'暂停':'播放';
  q('.mix').setAttribute('aria-pressed',String(p.overlay));
  if(plane){q('.domain').textContent=p.full?'仅看 ±0.5':'完整范围';q('.domain').title=p.full?'当前显示全域':'当前仅显示映射到原坐标 ±0.5 内的点'}
 }
 let depth;
 function draw(){
  controls();
  if(!p.data)return;
  const rect=cv.getBoundingClientRect();if(!rect.width||!rect.height)return;
  const scale=Math.min(2,window.devicePixelRatio||1)*(big?1:1.5);
  const W=Math.round(rect.width*scale),H=Math.round(rect.height*scale);
  if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H}
  const w=W/2,s=Math.min(H,w),dpr=s/300;
  const ca=Math.cos(p.a),sa=Math.sin(p.a),cb=Math.cos(p.b),sb=Math.sin(p.b);
  const frames=[0,p.i+1];
  let radius=plane&&!p.full?.71:1.07;
  const dr=.46*s/(radius*30000);
  const img=ctx.createImageData(W,H),rgba=img.data;
  if(!depth||depth.length!==W*H)depth=new Float32Array(W*H);
  depth.fill(-Infinity);
  const r=Math.min(4,Math.max(1,Math.round(1.05*dpr)));
  function cloud(j,pane,staticColor,alpha){
   const len=(p.full?c.counts:c.subset)[j],end=offsets[j]+3*len;
   const color=staticColor?[86,110,141]:[0,134,135];
   for(let u=offsets[j];u<end;u+=3){
    const x=p.data[u],y=-p.data[u+2],z=p.data[u+1],v=sa*x+ca*y,dist=cb*v+sb*z;
    const X=Math.round((pane+.5)*w+(ca*x-sa*y)*dr),Y=Math.round(H/2+(sb*v-cb*z)*dr);
    if(X-r<pane*w||X+r>=(pane+1)*w||Y<r||Y+r>=H)continue;
    let light=Math.min(1.25,Math.max(.55,.91+dist/(radius*65000)));
    for(let dy=-r;dy<=r;dy++)for(let dx=-r;dx<=r;dx++){
     if(dx*dx+dy*dy>r*r)continue;
     const index=(Y+dy)*W+X+dx;
     if(depth[index]>=dist)continue;
     depth[index]=dist;
     const ix=index*4;
     rgba[ix]=color[0]*light;rgba[ix+1]=color[1]*light;rgba[ix+2]=color[2]*light;rgba[ix+3]=alpha;
    }
   }
  }
  cloud(0,0,true,240);
  if(p.overlay){cloud(0,1,true,125);depth.fill(-Infinity)}
  cloud(frames[1],1,false,248);ctx.putImageData(img,0,0);
  if(!(p.full?c.counts:c.subset)[frames[1]]){
   ctx.fillStyle='#924622';ctx.font=(14*scale)+'px system-ui';ctx.textAlign='center';ctx.fillText('当前范围无表面点',1.5*w,H/2)
  }
 }
 p.draw=draw;
 p.play=on=>{p.playing=on;controls()};
 p.seek=i=>{p.i=+i;p.playing=false;draw()};
 p.load=async()=>{
  if(p.data){draw();return}
  try{p.data=await getCloud(c);p.hold=performance.now()+900;draw()}
  catch(e){cv.outerHTML='<p class="failure">点云加载失败，请刷新重试。</p>';p.playing=false}
 };
 cv.onpointerdown=e=>{p.drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};
 cv.onpointermove=e=>{if(!p.drag)return;p.a+=(e.clientX-p.drag[0])*.009;p.b=Math.min(1.57,Math.max(-1.57,p.b+(e.clientY-p.drag[1])*.009));p.drag=[e.clientX,e.clientY];draw()};
 cv.onlostpointercapture=()=>{p.drag=null};
 q('.play').onclick=()=>{p.hold=0;p.play(!p.playing)};
 q('.zero').onclick=()=>p.seek(0);range.oninput=()=>p.seek(range.value);
 q('.mix').onclick=()=>{p.overlay=!p.overlay;draw()};
 q('.reset').onclick=()=>{p.a=.68;p.b=plane?.49:.34;draw()};
 if(plane)q('.domain').onclick=()=>{p.full=!p.full;draw()};
 if(!big)q('.expand').onclick=()=>{
  large=build(c,true,p);$('#large').replaceChildren(large.el);zoom.showModal();large.load();
 };
 controls();return p;
}
function render(){
 observer.disconnect();visible.clear();players.clear();root.replaceChildren();
 const kind=$('#filter').value,str=$('#search').value.trim().toLowerCase();
 for(const c of all){
  if(kind!=='all'&&!(kind==='edge'?c.metrics?.edge_frames:kind==='failed'?!c.available:c.id.startsWith(kind)))continue;
  if(![c.id,c.label,c.text,c.source,c.member,c.hash].join(' ').toLowerCase().includes(str))continue;
  const p=build(c);root.append(p.el);
  if(c.available){players.set(p.el,p);observer.observe(p.el)}
 }
 $('#shown').textContent=root.childElementCount+' 例';$('#empty').hidden=!!root.childElementCount;
}
function setPause(value,zero=false){
 paused=value;$('#pause').textContent=paused?'全部播放':'全部暂停';
 for(const p of players.values())zero?p.seek(0):p.play(!value);
}
$('#pause').onclick=()=>setPause(!paused);$('#first').onclick=()=>setPause(true,true);
$('#close').onclick=()=>zoom.close();zoom.onclose=()=>{large=null;$('#large').replaceChildren()};
$('#filter').onchange=render;$('#search').oninput=render;
window.onresize=()=>{for(const p of visible)p.draw();large?.draw()};
setInterval(()=>{
 if(document.hidden)return;
 for(const p of large?[large]:visible){
  if(!p.playing||!p.data||p.drag||p.hold>performance.now())continue;
  p.i=(p.i+1)%31;if(!p.i)p.hold=performance.now()+700;p.draw()
 }
},100);
fetch('api/inherited.json',{cache:'no-cache'}).then(r=>{if(!r.ok)throw Error(r.status);return r.json()}).then(data=>{
 all=data.cases;
 const ok=all.filter(c=>c.metrics?.initial_field_max_abs===0).length;
 $('#status').textContent='共 '+all.length+' 例，已完成 '+data.published_count+' 例，'+ok+' 例的首帧网格场值与原网络完全相同。'+(all.length===ok?'':'未完成案例保留在原位。');
 render();setPause(paused);
 document.getElementById(location.hash.slice(1))?.scrollIntoView();
}).catch(e=>{$('#status').textContent='暂时无法读取结果，请刷新重试。';console.error(e)});
