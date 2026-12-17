import * as THREE from '../e1-s2-results/vendor/three.module.js';
import {MeshView,decodeMesh,updateCamera} from './mesh-viewer.js';
const $=id=>document.getElementById(id),keys=['source','astra','hull'];
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),fmt=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'—';
const preset=name=>({yaw:name==='side'?-Math.PI/2:name==='oblique'?-.65:0,pitch:name==='top'?Math.PI/2:name==='oblique'?.45:0,roll:0,zoom:1.6});
let summary,entries=[],index=0,pose=preset('oblique'),views=[],pointViews=[],requestId=0,controller,frame=0;
const cache=new Map(),pointers=new Map();
const pointKeys=['input','hull','astra'];
function sampleSurface(mesh,identity,count=4096){
 if(!mesh)return null;
 const {positions:p,triangles:t}=mesh,cumulative=new Float64Array(t.length/3);let total=0;
 for(let f=0;f<cumulative.length;f++){
  const a=t[3*f]*3,b=t[3*f+1]*3,c=t[3*f+2]*3;
  const ux=p[b]-p[a],uy=p[b+1]-p[a+1],uz=p[b+2]-p[a+2],vx=p[c]-p[a],vy=p[c+1]-p[a+1],vz=p[c+2]-p[a+2];
  total+=Math.hypot(uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx)/2;cumulative[f]=total;
 }
 if(!(total>0))return null;
 let seed=20261210;for(const ch of identity)seed=(Math.imul(seed,31)+ch.charCodeAt(0))|0;
 const random=()=>{seed=(seed+0x6d2b79f5)|0;let x=Math.imul(seed^(seed>>>15),1|seed);x^=x+Math.imul(x^(x>>>7),61|x);return ((x^(x>>>14))>>>0)/4294967296;};
 const result=new Float32Array(count*3);
 for(let i=0;i<count;i++){
  const area=random()*total;let lo=0,hi=cumulative.length-1;
  while(lo<hi){const mid=(lo+hi)>>>1;if(cumulative[mid]<=area)lo=mid+1;else hi=mid;}
  const a=t[3*lo]*3,b=t[3*lo+1]*3,c=t[3*lo+2]*3,r=Math.sqrt(random()),v=random();
  for(let k=0;k<3;k++)result[3*i+k]=(1-r)*p[a+k]+r*(1-v)*p[b+k]+r*v*p[c+k];
 }
 return result;
}
class PointView{
 constructor(canvas,notice){this.canvas=canvas;this.notice=notice;this.renderer=new THREE.WebGLRenderer({canvas,antialias:true});this.renderer.setClearColor(0xf6f8fb);this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera();}
 set(points){this.clear();if(!points?.length){this.notice.textContent='未生成表面，无法显示';return;}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(points,3));const color=this.canvas.dataset.cloud==='hull'?0xa48b67:this.canvas.dataset.cloud==='astra'?0x168e8b:0x324f75;this.points=new THREE.Points(g,new THREE.PointsMaterial({color,size:2.3,sizeAttenuation:false}));this.scene.add(this.points);this.notice.hidden=true;}
 clear(){if(this.points){this.scene.remove(this.points);this.points.geometry.dispose();this.points.material.dispose();this.points=null;}this.notice.textContent='正在加载点云…';this.notice.hidden=false;this.renderer.clear();}
 render(){const r=this.canvas.getBoundingClientRect();if(!r.width)return;this.renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));this.renderer.setSize(r.width,r.height,false);updateCamera(this.camera,pose,r.width,r.height,true);this.renderer.render(this.scene,this.camera);}
}
function render(){frame=0;pointViews.forEach(v=>v.render());views.forEach(v=>v.render(pose,true,$('overlay').checked));}
function redraw(){if(!frame)frame=requestAnimationFrame(render);}
async function read(path,signal,json=false){const r=await fetch(path,{signal});if(!r.ok)throw Error('HTTP '+r.status);let b=await r.arrayBuffer();const h=new Uint8Array(b);if(h[0]===31&&h[1]===139)b=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();return json?JSON.parse(new TextDecoder().decode(b)):b;}
function ensureViews(){if(pointViews.length)return;pointViews=pointKeys.map(k=>new PointView(document.querySelector(`[data-cloud="${k}"]`),$(k==='input'?'input-notice':k+'-cloud-notice')));views=keys.map(k=>new MeshView(document.querySelector(`[data-mesh="${k}"]`),$(k+'-notice')));}
function link(id,path,show=true){const a=$(id);a.hidden=!show;a.href=path;}
async function select(i){
 if(!entries.length)return;index=clamp(i,0,entries.length-1);const c=entries[index];$('objects').value=c.case_id;$('position').textContent=`${index+1} / ${entries.length}`;$('previous').disabled=index===0;$('next').disabled=index===entries.length-1;
 $('case-title').textContent=c.family_label+' · '+c.case_id;$('astra-metric').textContent=`F-score ${fmt(c.fscore)} · 距离 ${fmt(c.chamfer_l1,5)}`;$('hull-metric').textContent=`F-score ${fmt(c.convex_hull_fscore)} · 距离 ${fmt(c.convex_hull_chamfer_l1,5)}`;
 $('case-status').textContent=c.surface_exists?'已生成有效权重与零等值面。':c.valid_weights?'权重有效，但固定提面网格未检出零等值面。':(c.failure_label||'未生成有效权重')+'；本例保留在统计中。';
 link('source-link','source/'+c.case_id+'.py',c.source_available);link('weights-link','weights/'+c.case_id+'.npz',c.valid_weights);link('input-link','inputs/'+c.case_id+'.npy');link('review-link','reviews/'+c.case_id+'.json',!!c.review_reason);link('image-link','images/'+c.case_id+'.jpg');$('saved-image').src='images/'+c.case_id+'.jpg';
 document.querySelectorAll('[data-case]').forEach(r=>r.classList.toggle('selected',r.dataset.case===c.case_id));const url=new URL(location.href);url.hash=c.case_id;history.replaceState(null,'',url);
 const own=++requestId;controller?.abort();controller=new AbortController();const request=controller,signal=request.signal,timer=setTimeout(()=>request.abort(),45000);$('load-status').hidden=false;$('load-status').textContent='正在加载 '+c.case_id+'…';$('retry').hidden=true;document.body.dataset.loadState='loading';
 try{
  ensureViews();pointViews.forEach(v=>v.clear());views.forEach(v=>v.clear());
  let data=cache.get(c.case_id);
  if(!data){const prefix='viewer-data/'+c.case_id;const [points,...meshes]=await Promise.all([read(prefix+'-points.json',signal,true),...keys.map(k=>k==='astra'&&!c.surface_exists?Promise.resolve(null):read(prefix+'-'+k+'.mesh.gz',signal))]);if(points.input.length!==6144||points.input.some(x=>!Number.isFinite(x)||Math.abs(x)>.60001))throw Error('Invalid input');data={points:Float32Array.from(points.input),meshes:meshes.map(m=>m?decodeMesh(m):null)};cache.set(c.case_id,data);if(cache.size>5)cache.delete(cache.keys().next().value);}
  if(own!==requestId)return;
  if(!data.clouds)data.clouds=pointKeys.map(k=>k==='input'?data.points:sampleSurface(data.meshes[keys.indexOf(k)],c.case_id+k));
  pointViews.forEach((v,j)=>v.set(data.clouds[j]));views.forEach((v,j)=>v.setMesh(data.meshes[j],c.ground_y,data.points));$('load-status').hidden=true;document.body.dataset.loadState='ready';redraw();
 }catch(e){if(own!==requestId)return;$('load-status').textContent='交互视图加载失败，可重试或查看静态对照。';$('retry').hidden=false;$('saved-views').open=true;document.body.dataset.loadState='error';}
 finally{clearTimeout(timer);}
}
function filter(family,target){entries=summary.cases.filter(c=>family==='all'||c.family===family);$('objects').replaceChildren(...entries.map(c=>new Option(c.case_id,c.case_id)));$('objects').disabled=false;select(Math.max(0,entries.findIndex(c=>c.case_id===target)));}
function cell(row,text,tag='td'){const c=document.createElement(tag);c.textContent=text;row.append(c);return c;}
function fillTables(){
 const a=summary.aggregate;$('overall').textContent=`完成 ${summary.count} 例：${a.valid_weights} 份有效权重，${a.surfaces} 例生成表面。平均 F-score ${fmt(a.means.fscore)}，凸包 ${fmt(a.means.convex_hull_fscore)}。`;
 for(const f of [...summary.families,{...a,label:'全部 50 例'}]){const r=document.createElement('tr');cell(r,f.label);cell(r,`${f.valid_weights} / ${f.surfaces}（共 ${f.count}）`);cell(r,fmt(f.means.fscore));cell(r,fmt(f.means.convex_hull_fscore));cell(r,fmt(f.means.chamfer_l1,5)+(f.distance_count<f.count?`（${f.distance_count} 例）`:''));cell(r,fmt(f.paired_convex_hull_chamfer_l1,5));$('family-metrics').append(r);}
 for(const c of summary.cases){const r=document.createElement('tr');r.dataset.case=c.case_id;const td=cell(r,''),a=document.createElement('a');a.href='#'+c.case_id;a.textContent=c.case_id;a.addEventListener('click',e=>{e.preventDefault();$('families').value='all';filter('all',c.case_id);$('case-title').scrollIntoView({behavior:'smooth'});});td.append(a);cell(r,c.surface_exists?'已生成表面':c.valid_weights?'无表面':(c.failure_label||'未生成权重'));for(const [k,n] of [['fscore',3],['convex_hull_fscore',3],['chamfer_l1',5],['convex_hull_chamfer_l1',5]])cell(r,fmt(c[k],n));$('all-metrics').append(r);}
 for(const f of summary.families){$('families').append(new Option(f.label+'（10 例）',f.family));const a=document.createElement('a');a.href='images/'+f.family+'_comparison.jpg';a.target='_blank';a.rel='noreferrer';a.textContent=f.label+'对照';$('family-downloads').append(a);}
}
$('families').addEventListener('change',e=>filter(e.target.value));$('objects').addEventListener('change',e=>select(entries.findIndex(c=>c.case_id===e.target.value)));$('previous').onclick=()=>select(index-1);$('next').onclick=()=>select(index+1);$('retry').onclick=()=>select(index);$('overlay').onchange=redraw;
function zoom(f){pose.zoom=clamp(pose.zoom*f,.4,7);redraw();}$('zoom-in').onclick=()=>zoom(1.2);$('zoom-out').onclick=()=>zoom(1/1.2);$('reset').onclick=()=>{pose=preset('oblique');redraw();};document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{pose=preset(b.dataset.view);redraw();});
for(const canvas of document.querySelectorAll('canvas')){
 canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,[e.clientX,e.clientY]);});
 canvas.addEventListener('pointermove',e=>{const old=pointers.get(e.pointerId);if(!old)return;pointers.set(e.pointerId,[e.clientX,e.clientY]);if(pointers.size===1){pose.yaw+=(e.clientX-old[0])*.008;pose.pitch=clamp(pose.pitch+(e.clientY-old[1])*.008,-Math.PI/2,Math.PI/2);}else{const other=[...pointers.entries()].find(([k])=>k!==e.pointerId)[1];const before=Math.hypot(old[0]-other[0],old[1]-other[1]),after=Math.hypot(e.clientX-other[0],e.clientY-other[1]);if(before>0)pose.zoom=clamp(pose.zoom*after/before,.4,7);}redraw();});
 for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,e=>pointers.delete(e.pointerId));canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.001));},{passive:false});
 canvas.addEventListener('keydown',e=>{let handled=true;if(e.key==='ArrowLeft')pose.yaw-=.12;else if(e.key==='ArrowRight')pose.yaw+=.12;else if(e.key==='ArrowUp')pose.pitch=clamp(pose.pitch-.12,-Math.PI/2,Math.PI/2);else if(e.key==='ArrowDown')pose.pitch=clamp(pose.pitch+.12,-Math.PI/2,Math.PI/2);else if(e.key==='+'||e.key==='=')zoom(1.2);else if(e.key==='-')zoom(1/1.2);else if(e.key.toLowerCase()==='r')pose=preset('oblique');else handled=false;if(handled){e.preventDefault();redraw();}});
 canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();$('load-status').hidden=false;$('load-status').textContent='3D 显示暂不可用，请查看静态对照或刷新页面。';$('saved-views').open=true;});
}
window.addEventListener('resize',redraw);
try{summary=await read('summary.json',undefined,true);fillTables();filter('all',decodeURIComponent(location.hash.slice(1)));}catch(e){$('load-status').textContent='结果数据加载失败，请刷新页面，或下载指标与静态图。';}
