import * as THREE from '../e5-s1-results/three.module.js';
import {MeshView,decodeMesh,updateCamera} from './mesh-viewer.js';

const $=id=>document.getElementById(id),keys=['original','target','edited'];
const colors={original:0x64748b,target:0x287ab4,edited:0xc95f59};
const preset=name=>({yaw:name==='oblique'?-.35:0,pitch:name==='top'?Math.PI/2:name==='front'?0:.75,roll:0,zoom:1.55});
let pose=preset('oblique'),pending=false,generation=0;
const views=[],pointers=new Map();
function draw(){pending=false;for(const view of views)view.render(pose,true,false);}
function queueDraw(){if(!pending){pending=true;requestAnimationFrame(draw);}}
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function zoom(factor){pose.zoom=clamp(pose.zoom*factor,.6,4);queueDraw();}
function markView(name){document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===name)));}
class CloudView{
  constructor(canvas,notice){
    this.canvas=canvas;this.notice=notice;this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera();
    this.renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});this.renderer.setClearColor(0xf6f8fb,1);this.renderer.outputColorSpace=THREE.SRGBColorSpace;this.points=null;
  }
  setPoints(points,color){
    if(this.points){this.scene.remove(this.points);this.points.geometry.dispose();this.points.material.dispose();}
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(points,3));
    this.points=new THREE.Points(geometry,new THREE.PointsMaterial({color,size:1.65,sizeAttenuation:false}));this.scene.add(this.points);this.notice.hidden=true;
  }
  render(pose){const rect=this.canvas.getBoundingClientRect();if(!rect.width||!rect.height)return;this.renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));this.renderer.setSize(rect.width,rect.height,false);updateCamera(this.camera,pose,rect.width,rect.height,true);this.renderer.render(this.scene,this.camera);}
}
let manifest,currentBatch,cache=new Map();
async function json(path){const zipped=path.startsWith('data/geometry/');
 const response=await fetch(zipped ? path+'.gz' : path,{signal:AbortSignal.timeout(45000)});if(!response.ok)throw Error('HTTP '+response.status);if(!zipped)return response.json();
 const bytes=await response.arrayBuffer();
 if(new Uint8Array(bytes)[0]!==31)return JSON.parse(new TextDecoder().decode(bytes));
 return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json();}
async function geometry(path){if(!path)return null;if(!cache.has(path)){cache.set(path,json('data/'+path));if(cache.size>24)cache.delete(cache.keys().next().value);}try{const raw=await cache.get(path);return {positions:Float32Array.from(raw.p,x=>x/raw.scale),triangles:Uint32Array.from(raw.i),cloud:Float32Array.from(raw.c,x=>x/raw.scale)};}catch(e){cache.delete(path);throw e;}}
function options(id,entries,value){$(id).replaceChildren(...entries.map(([key,label])=>{const o=document.createElement('option');o.value=key;o.textContent=label;return o}));if(entries.some(x=>String(x[0])===String(value)))$(id).value=value;}
function chooseBatch(){currentBatch=manifest.batches.find(b=>b.id===$('batch').value);options('object',Array.from({length:24},(_,i)=>[i+1,'物体 '+String(i+1).padStart(2,'0')]),$('object').value);options('task',[...new Set(currentBatch.cases.map(c=>c.task))].map(t=>[t,manifest.tasks[t]]),$('task').value);options('method',currentBatch.methods.map(m=>[m.id,m.label]),$('method').value);$('batch-note').textContent=currentBatch.note+(currentBatch.id==='5e'?' 此页展示主方法；全部 6 种方法见本批完整指标。':'');$('surface-note').textContent=currentBatch.resolution+'³ · 从已保存场数据提取的零等值面';$('download-metrics').href='data/records/'+currentBatch.id+'-metrics.csv';$('download-summary').href='data/records/'+currentBatch.id+'-summary.json';load();}
async function load(){
 if(!currentBatch)return;
 const current=++generation,entry=currentBatch.cases.find(c=>c.id===Number($('object').value)&&c.task===$('task').value),result=entry.results[$('method').value];
 history.replaceState(null,'','?'+new URLSearchParams({batch:currentBatch.id,object:entry.id,task:entry.task,method:$('method').value}));
 $('case-title').textContent='物体 '+String(entry.id).padStart(2,'0')+' · '+manifest.tasks[entry.task];$('case-title').title=entry.shape_id;
 const m=result.metrics;$('case-status').textContent=m.success?'通过':'未通过';$('case-status').className='badge'+(m.success?'':' failed');
 $('metrics').innerHTML='<tr>'+[m.target_iou.toFixed(6),...( ['achievement','precision','protect'].map(k=>(m[k]*100).toFixed(2)+'%')),m.success?'通过':'未通过'].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 $('load-status').hidden=false;$('load-status').textContent='正在加载点云与表面…';$('retry').hidden=true;document.body.dataset.state='loading';
 for(const view of views){if(view.clear)view.clear();else{if(view.points){view.scene.remove(view.points);view.points.geometry.dispose();view.points.material.dispose();view.points=null;}view.notice.hidden=false;view.notice.textContent='正在加载…';}}queueDraw();
 const paths={original:entry.original,target:entry.target,edited:result.geometry};
 const jobs=keys.map(async key=>{
  try{const data=await geometry(paths[key]);if(current!==generation)return;
   for(const type of ['cloud','mesh']){
    const notice=$(type+'-'+key+'-notice');let view=views.find(v=>v.canvas.dataset[type]===key);
    if(!view){view=type==='cloud'?new CloudView(document.querySelector('[data-cloud="'+key+'"]'),notice):new MeshView(document.querySelector('[data-mesh="'+key+'"]'),notice);if(type==='mesh'){view.material.color.setHex(colors[key]);view.floor.visible=false;}views.push(view);}
    if(!data){notice.hidden=false;notice.textContent='无零等值面';continue;}
    if(type==='cloud')view.setPoints(data.cloud,colors[key]);else view.setMesh(data,-.55,[]);
   }queueDraw();
  }catch(e){if(current===generation)for(const type of ['cloud','mesh']){const notice=$(type+'-'+key+'-notice');notice.hidden=false;notice.textContent='加载失败，请重试';}throw e;}
 });
 const results=await Promise.allSettled(jobs);if(current!==generation)return;const failed=results.some(r=>r.status==='rejected');document.body.dataset.state=failed?'error':'ready';$('retry').hidden=!failed;$('load-status').hidden=!failed;$('load-status').textContent=failed?'部分视图加载失败，请重新加载。':'';queueDraw();
}
async function init(){try{manifest=await json('data/manifest.json');const q=new URLSearchParams(location.search);options('batch',manifest.batches.map(b=>[b.id,b.label]),q.get('batch')||'5e');chooseBatch();for(const id of ['object','task','method'])if(q.has(id)&&[...$(id).options].some(o=>o.value===q.get(id)))$(id).value=q.get(id);load();}catch(e){$('load-status').textContent='结果目录加载失败，请刷新重试。';document.body.dataset.state='error';}}
$('batch').addEventListener('change',chooseBatch);for(const id of ['object','task','method'])$(id).addEventListener('change',load);
for(const canvas of document.querySelectorAll('canvas')){
  canvas.addEventListener('pointerdown',e=>{if(e.pointerType==='mouse'&&e.button!==0)return;canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});});
  canvas.addEventListener('pointermove',e=>{const old=pointers.get(e.pointerId);if(!old)return;const before=[...pointers.values()];pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});if(pointers.size===1){pose.yaw+=(e.clientX-old.x)*.008;pose.pitch=clamp(pose.pitch+(e.clientY-old.y)*.008,-Math.PI/2,Math.PI/2);markView(null);queueDraw();}else if(pointers.size===2){const distance=a=>Math.hypot(a[0].x-a[1].x,a[0].y-a[1].y);const previous=distance(before);if(previous>0)zoom(distance([...pointers.values()])/previous);}});
  for(const type of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(type,e=>pointers.delete(e.pointerId));
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.001));},{passive:false});
  canvas.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','r','R'].includes(e.key))return;e.preventDefault();if(e.key==='ArrowLeft')pose.yaw-=.1;if(e.key==='ArrowRight')pose.yaw+=.1;if(e.key==='ArrowUp')pose.pitch=clamp(pose.pitch-.1,-Math.PI/2,Math.PI/2);if(e.key==='ArrowDown')pose.pitch=clamp(pose.pitch+.1,-Math.PI/2,Math.PI/2);if(e.key==='+')zoom(1.15);if(e.key==='-')zoom(1/1.15);if(e.key.toLowerCase()==='r'){pose=preset('oblique');markView('oblique');}else markView(null);queueDraw();});
}
document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>{pose=preset(b.dataset.view);markView(b.dataset.view);queueDraw();}));
$('zoom-in').addEventListener('click',()=>zoom(1.18));$('zoom-out').addEventListener('click',()=>zoom(1/1.18));$('reset').addEventListener('click',()=>{pose=preset('oblique');markView('oblique');queueDraw();});$('retry').addEventListener('click',load);
window.addEventListener('blur',()=>pointers.clear());window.addEventListener('resize',queueDraw);
new ResizeObserver(queueDraw).observe(document.querySelector('.panels'));
init();
