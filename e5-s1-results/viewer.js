import * as THREE from './three.module.js';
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
async function read(path){const response=await fetch(path,{signal:AbortSignal.timeout(30000)});if(!response.ok)throw Error('HTTP '+response.status);return response.arrayBuffer();}
async function load(){
  const current=++generation;$('load-status').hidden=false;$('load-status').textContent='正在加载点云与表面…';$('retry').hidden=true;document.body.dataset.state='loading';
  const jobs=[];
  for(const key of keys){
    jobs.push((async()=>{const notice=$('cloud-'+key+'-notice');try{let view=views.find(v=>v.canvas.dataset.cloud===key);if(!view){view=new CloudView(document.querySelector('[data-cloud="'+key+'"]'),notice);views.push(view);}const points=new Float32Array(await read('data/'+key+'-points.bin'));if(current!==generation)return;if(points.length!==8192*3||points.some(x=>!Number.isFinite(x)||Math.abs(x)>.6))throw Error('Invalid cloud');view.setPoints(points,colors[key]);queueDraw();}catch(e){notice.hidden=false;notice.textContent='点云加载失败，请重试';throw e;}})());
    jobs.push((async()=>{const notice=$('mesh-'+key+'-notice');try{let view=views.find(v=>v.canvas.dataset.mesh===key);if(!view){view=new MeshView(document.querySelector('[data-mesh="'+key+'"]'),notice);view.material.color.setHex(colors[key]);views.push(view);}const data=decodeMesh(await read('data/'+key+'.bin'));if(current!==generation)return;view.setMesh(data,-.095,[]);queueDraw();}catch(e){notice.hidden=false;notice.textContent='表面加载失败，请重试';throw e;}})());
  }
  const results=await Promise.allSettled(jobs);if(current!==generation)return;
  const failed=results.some(r=>r.status==='rejected');document.body.dataset.state=failed?'error':'ready';$('retry').hidden=!failed;$('load-status').hidden=!failed;$('load-status').textContent=failed?'部分视图加载失败，请重新加载。':'';queueDraw();
}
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
load();
