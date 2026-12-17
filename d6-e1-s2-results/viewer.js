const binaryRoot = 'https://raw.githubusercontent.com/YueCheong/weight-editing-exploration/experiment-data/d6-e1-s2-results/';
import * as T from './three.module.js';
import {decodeMotion,nearestFrame} from './data.js';
const $=id=>document.getElementById(id),modes=['truth-points','astra-points','truth-mesh','astra-mesh'];
const names=['老虎 · 奔跑','兔 · 行走','驼鹿 · 进食','熊 · 下蹲移动','狐狸 · 小跑','浣熊 · 攀爬','浣熊 · 潜行','狗 · 攻击','乌鸦 · 动作 1','龙 · 动作 11','鸡 · 动作 6','大象 · 动作 6','人形 · 挥手','人形 · 拍手','人形 · 俯卧撑','人形 · 扭动舞蹈','人形 · 跳下','人形 · 攀爬','人形 · 桑巴舞','人形 · 跳越'];
const label=c=>names[Number(c.id.slice(4))-1]||c.kind,fmt=(v,n=4)=>v==null?'—':Number(v).toFixed(n),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let data,index=0,progress=0,playing=false,last=0,dirty=true,single,overview,epoch=0,loadEpoch=0,schedule;
let pose={yaw:.65,pitch:.36,zoom:1};const loaded=new Map(),pending=new Map(),failed=new Map();
const available=c=>c.available!==false&&!!c.all,frameOf=c=>c.times?.length?nearestFrame(c.times,progress):0,observed=(c,j)=>c.observed_indices?.includes(j);
const stateLabel=c=>available(c)?'已完成':({calling:'处理中',evaluating:'评价中',awaiting_publication:'待发布',failed_transport:'连接失败',failed_submission_or_evaluation:'输出或评价失败'}[c.state]||'待完成');
const strongCase=c=>available(c)&&Number.isFinite(c.all.mean_fscore)&&c.all.mean_fscore>=0.80;
async function fetchOK(url,signal){const r=await fetch(url.endsWith('.gz') ? binaryRoot + url : url,{signal});if(!r.ok)throw Error('HTTP '+r.status);return r;}
function visibleCases(){if(!data||!$('all-comparison').open)return [];const root=$('all-scroll').getBoundingClientRect();return data.cases.filter(c=>{const b=$('all-stage').querySelector('[data-case="'+c.id+'"]').getBoundingClientRect();return b.bottom>root.top&&b.top<root.bottom&&b.right>root.left&&b.left<root.right;});}
function wantedIDs(){return new Set([data.cases[index],...visibleCases()].filter(available).map(c=>c.id));}
function columnStatus(id,state){const el=$('all-stage').querySelector('[data-case="'+id+'"]');if(!el)return;el.dataset.state=state;for(const n of el.querySelectorAll('.empty-note'))n.textContent=state==='error'?'加载失败，可重试':state==='loading'?'正在加载…':'滚动到此行加载';}
function evict(){if(!data)return;const keep=wantedIDs();let changed=false;for(const id of loaded.keys())if(!keep.has(id)){loaded.delete(id);columnStatus(id,'idle');changed=true;}for(const [id,p]of pending)if(!keep.has(id))p.controller.abort();if(changed){single?.clear();overview?.clear();dirty=true;}}
async function getCase(c){if(!available(c))return null;if(loaded.has(c.id))return loaded.get(c.id);if(pending.has(c.id))return pending.get(c.id).job;
 const controller=new AbortController(),timer=setTimeout(()=>controller.abort('timeout'),120000);columnStatus(c.id,'loading');
 const job=(async()=>{try{const r=await fetchOK('data/'+c.id+'.bin.gz',controller.signal);const buffer=await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();const result=decodeMotion(buffer,c);if(wantedIDs().has(c.id)){loaded.set(c.id,result);failed.delete(c.id);columnStatus(c.id,'ready');dirty=true;}return result;}catch(e){if(wantedIDs().has(c.id)){failed.set(c.id,e.message);columnStatus(c.id,'error');}throw e;}finally{clearTimeout(timer);pending.delete(c.id);}})();pending.set(c.id,{job,controller});return job;
}
function geo(mesh){const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(mesh.v,3));g.setIndex(new T.BufferAttribute(mesh.f,1));g.computeVertexNormals();return g;}
function points(a){const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(a,3));return g;}
class Stage{
 constructor(el){this.el=el;this.renderer=new T.WebGLRenderer({canvas:el.querySelector('canvas'),antialias:true});this.renderer.setPixelRatio(1);this.renderer.setClearColor(0xf7fafb);this.renderer.outputColorSpace=T.SRGBColorSpace;this.renderer.autoClear=false;this.camera=new T.OrthographicCamera(-.8,.8,.8,-.8,.01,20);this.camera.up.set(0,0,1);this.panels=new Map();this.signature='';this.broken=false;let drag;
 el.addEventListener('pointerdown',e=>{if(e.target.closest('button,a')||(el.id==='all-stage'&&e.pointerType==='touch'))return;drag={x:e.clientX,y:e.clientY};el.setPointerCapture(e.pointerId);});el.addEventListener('pointermove',e=>{if(!drag)return;pose.yaw-=(e.clientX-drag.x)*.007;pose.pitch=Math.max(-1.5,Math.min(1.5,pose.pitch+(e.clientY-drag.y)*.007));drag={x:e.clientX,y:e.clientY};dirty=true;});for(const type of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(type,()=>drag=null);
 el.addEventListener('wheel',e=>{if(el.id==='all-stage'&&!e.ctrlKey)return;e.preventDefault();pose.zoom=Math.max(.5,Math.min(4,pose.zoom*Math.exp(-e.deltaY*.001)));dirty=true;},{passive:false});el.querySelector('canvas').addEventListener('webglcontextlost',e=>{e.preventDefault();this.broken=true;playing=false;clockUI();$(el.id==='single-stage'?'load-status':'all-status').textContent='图形上下文已中断，请刷新页面。';});
 }
 clear(){for(const p of this.panels.values()){p.object.geometry.dispose();p.object.material.dispose();p.box.geometry.dispose();p.box.material.dispose();}this.panels.clear();this.signature='';}
 panel(c,mode){const fd=loaded.get(c.id)?.frames[frameOf(c)];if(!fd)return null;const key=c.id+mode;if(this.panels.has(key))return this.panels.get(key);const original=mode.startsWith('truth'),scene=new T.Scene();let object;
 if(mode.endsWith('points'))object=new T.Points(points(original?fd.truth:fd.pred),new T.PointsMaterial({color:original?0x8795a0:0x009caa,size:1.7,sizeAttenuation:false}));
 else{object=new T.Mesh(geo(original?fd.truthMesh:fd.predMesh),new T.MeshStandardMaterial({color:original?0x99a6af:0x10a0ad,roughness:.72,metalness:0,side:T.DoubleSide,flatShading:true}));scene.add(new T.HemisphereLight(0xffffff,0x718393,2.1));const light=new T.DirectionalLight(0xffffff,2.5);light.position.set(1,2,4);scene.add(light);}
 scene.add(object);const base=new T.BoxGeometry(1.2,1.2,1.2),edges=new T.EdgesGeometry(base);base.dispose();const box=new T.LineSegments(edges,new T.LineBasicMaterial({color:0xdbe4e9,transparent:true,opacity:.65}));scene.add(box);const p={scene,object,box};this.panels.set(key,p);return p;
 }
 render(records){if(this.broken)return;const all=this.el.id==='all-stage',scroll=$('all-scroll'),w=all?scroll.clientWidth:this.el.clientWidth,h=all?scroll.clientHeight:this.el.clientHeight;if(!w||!h)return;const signature=records.map(c=>c.id+':'+frameOf(c)+':'+loaded.has(c.id)).join('|');if(signature!==this.signature){this.clear();this.signature=signature;}
 const renderer=this.renderer,canvas=renderer.domElement;if(canvas.width!==w||canvas.height!==h)renderer.setSize(w,h,false);if(all){canvas.style.left=scroll.scrollLeft+'px';canvas.style.top=scroll.scrollTop+'px';}renderer.setScissorTest(false);renderer.clear();renderer.setScissorTest(true);const root=(all?scroll:this.el).getBoundingClientRect(),cam=this.camera;cam.position.set(3*Math.cos(pose.pitch)*Math.sin(pose.yaw),-3*Math.cos(pose.pitch)*Math.cos(pose.yaw),3*Math.sin(pose.pitch));cam.lookAt(0,0,0);
 for(const c of records){const col=all?this.el.querySelector('[data-case="'+c.id+'"]'):this.el;for(const mode of modes){const slot=col.querySelector('[data-mode="'+mode+'"]'),b=slot.getBoundingClientRect(),x=Math.round(b.left-root.left),y=Math.round(h-(b.bottom-root.top)),sw=Math.round(b.width),sh=Math.round(b.height);if(x+sw<0||x>w||y+sh<0||y>h)continue;const aspect=sw/sh,extent=.6*1.32/pose.zoom;cam.left=-extent*Math.max(1,aspect);cam.right=-cam.left;cam.top=extent*Math.max(1,1/aspect);cam.bottom=-cam.top;cam.updateProjectionMatrix();renderer.setViewport(x,y,sw,sh);renderer.setScissor(x+1,y+1,sw-2,sh-2);const p=this.panel(c,mode);if(p)renderer.render(p.scene,cam);}}
 }
}
function clockUI(){if(!data)return;for(const key of ['time','all-time'])$(key).value=Math.round(progress*1000);const c=data.cases[index],j=frameOf(c);$('stamp').textContent=available(c)?'t = '+fmt(c.times[j],3)+' · '+(observed(c,j)?'输入时刻':'中间评价时刻'):stateLabel(c);$('play').disabled=!available(c);$('all-stamp').textContent='共同进度 '+fmt(progress,3);for(const id of ['play','all-play']){$(id).textContent=playing?(id==='play'?'暂停':'暂停全部'):(id==='play'?'播放':'播放全部');$(id).setAttribute('aria-pressed',String(playing));}for(const c of visibleCases()){const j=frameOf(c),el=$('all-stage').querySelector('[data-case="'+c.id+'"] [data-stamp]');el.textContent=available(c)?'t '+fmt(c.times[j],3)+' · '+(observed(c,j)?'输入':'中间'):stateLabel(c);}}
function reset(){pose={yaw:.65,pitch:.36,zoom:1};dirty=true;}
async function select(i){index=(i+data.cases.length)%data.cases.length;const own=++epoch,c=data.cases[index];$('case-select').value=index;$('load-status').classList.remove('error');$('retry').hidden=true;evict();clockUI();dirty=true;
 if(!available(c)){playing=false;clockUI();$('load-status').textContent=c.id+' · '+stateLabel(c)+'，当前没有可发布的 Astra 可视化结果。';$('case-metrics').textContent=c.id+' · '+c.kind;$('downloads').textContent='';document.body.dataset.state='pending';return;}
 $('load-status').textContent='正在加载 '+c.id+' 的点云与表面…';$('case-metrics').textContent=c.id+' · '+c.kind+'　全部 F-score '+fmt(c.all.mean_fscore)+'　输入时刻 '+fmt(c.observed?.mean_fscore)+'　中间时刻 '+fmt(c.intermediate?.mean_fscore)+'　Chamfer L1 '+fmt(c.all.mean_chamfer_l1_valid_frames,5)+'　表面 '+c.all.surface_frames+'/'+c.frame_count+' 个时刻';$('downloads').innerHTML='<a href="data/'+c.id+'-evaluation.json" download>逐帧指标</a>';document.body.dataset.state='loading';
 try{await getCase(c);if(own!==epoch)return;$('load-status').textContent='';document.body.dataset.state='ready';}catch(e){if(own!==epoch)return;$('load-status').textContent='加载失败：'+e.message;$('load-status').classList.add('error');$('retry').hidden=false;document.body.dataset.state='error';}dirty=true;}

function statusAll(){const list=visibleCases(),ready=list.filter(c=>loaded.has(c.id)).length,errors=list.filter(c=>failed.has(c.id)).length,pendingCount=list.filter(c=>!available(c)).length;$('all-status').textContent='共 100 行；当前可见 '+list.length+' 行，已加载 '+ready+' 例'+(pendingCount?'，'+pendingCount+' 例待完成':'')+(errors?'，'+errors+' 例加载失败':'')+'。上下滚动加载其他案例；四列共用时间和视角。';$('all-retry').hidden=!errors;}
function requestVisible(){clearTimeout(schedule);schedule=setTimeout(loadVisible,100);dirty=true;}
async function loadVisible(){if(!$('all-comparison').open)return;const current=++loadEpoch;evict();const list=visibleCases().filter(c=>available(c)&&!loaded.has(c.id)&&!failed.has(c.id));let cursor=0;statusAll();await Promise.all(Array.from({length:2},async()=>{while(cursor<list.length&&current===loadEpoch){const c=list[cursor++];if(!wantedIDs().has(c.id))continue;try{await getCase(c);}catch{}if(current===loadEpoch)statusAll();}}));if(current===loadEpoch){evict();clockUI();dirty=true;statusAll();}}
function tick(now){if(data){if(playing&&!document.hidden&&now-last>=100){progress=progress>=1?0:Math.min(1,progress+1/30);last=now;clockUI();dirty=true;}if(dirty){dirty=false;single?.render([data.cases[index]]);if(overview&&$('all-comparison').open)overview.render(visibleCases());}}requestAnimationFrame(tick);}
let refreshBusy=false,publishedSignature='';
const resultSignature=d=>JSON.stringify(d.cases.map(c=>[c.id,c.available,c.state,c.source_run,c.asset_bytes]));
async function refreshPublished(){
 if(!data||document.hidden||refreshBusy)return;refreshBusy=true;
 try{
  const next=await(await fetchOK('data/results.json',AbortSignal.timeout(30000))).json();
  if(next.schema_version!==2||next.cases.length!==100||next.cases.some((c,i)=>c.id!==data.cases[i].id))throw Error('结果版本不一致');
  const completed=next.cases.filter(available).length;
  $('publication-status').textContent=completed===100?'100 例结果已全部发布。':'目标 100 例；当前页面已发布 '+completed+' 例；未发布案例明确标记状态。';
  const signature=resultSignature(next);if(signature===publishedSignature)return;
  const old=data;data=next;publishedSignature=signature;
  for(const [i,c]of data.cases.entries()){
   $('case-select').options[i].textContent=c.id.slice(4)+' · '+label(c)+' · '+stateLabel(c);
   const row=$('all-stage').querySelector('[data-case="'+c.id+'"]');
   if(!available(old.cases[i])&&available(c))failed.delete(c.id);
   row.classList.toggle('quality-high',strongCase(c));
   row.dataset.state=!available(c)?'pending':loaded.has(c.id)?'ready':pending.has(c.id)?'loading':failed.has(c.id)?'error':'idle';
   row.querySelector('h3 small').textContent=c.kind+' · '+stateLabel(c)+(available(c)?' · F-score '+fmt(c.all.mean_fscore):'')+(strongCase(c)?' · 高分表现':'');
   row.querySelector('[data-stamp]').textContent=stateLabel(c);
   for(const note of row.querySelectorAll('.empty-note'))note.textContent=available(c)?'滚动到此行加载':'待实验完成';
  }
  $('metrics').innerHTML=data.cases.map(c=>'<tr><td>'+c.id+'</td><td>'+esc(c.kind)+'</td><td>'+fmt(c.observed?.mean_fscore)+'</td><td>'+fmt(c.intermediate?.mean_fscore)+'</td><td>'+fmt(c.all?.mean_fscore)+'</td><td>'+fmt(c.all?.mean_chamfer_l1_valid_frames,5)+'</td><td>'+(available(c)?c.all.surface_frames+' / '+c.frame_count:'—')+'</td><td>'+stateLabel(c)+'</td></tr>').join('');
  if($('coverage-note')&&data.summary.all)$('coverage-note').textContent='当前发布 '+completed+' 例，'+data.summary.all.surface_frames+'/'+data.summary.all.frames+' 个评价时刻提取到表面。部分原始网格不封闭，本轮不报告体积 IoU；表面指标和动态对照不能单独证明语义部位理解。';
  evict();clockUI();dirty=true;
  if(available(data.cases[index])&&!loaded.has(data.cases[index].id))await select(index);
  if($('all-comparison').open)loadVisible();
 }catch{$('publication-status').textContent='暂未取得新版结果，当前仍保留已发布的 '+data.cases.filter(available).length+' 例。';}
 finally{refreshBusy=false;}
}

async function init(){try{data=await(await fetchOK('data/results.json',AbortSignal.timeout(30000))).json();if(data.cases.length!==100||data.schema_version!==2)throw Error('案例数据版本不匹配');for(const c of data.cases){if(available(c)&&(c.times.length!==c.frame_count||c.observed_indices.length!==16))throw Error('时间标记不匹配');}
 const completed=data.cases.filter(available).length;$('publication-status').textContent=completed===100?'100 例结果已全部发布。':'目标 100 例；当前页面已发布 '+completed+' 例；未发布案例明确标记状态。';
 $('case-select').innerHTML=data.cases.map((c,i)=>'<option value="'+i+'">'+c.id.slice(4)+' · '+esc(label(c))+' · '+stateLabel(c)+'</option>').join('');
 $('metrics').innerHTML=data.cases.map(c=>'<tr><td>'+c.id+'</td><td>'+esc(c.kind)+'</td><td>'+fmt(c.observed?.mean_fscore)+'</td><td>'+fmt(c.intermediate?.mean_fscore)+'</td><td>'+fmt(c.all?.mean_fscore)+'</td><td>'+fmt(c.all?.mean_chamfer_l1_valid_frames,5)+'</td><td>'+(available(c)?c.all.surface_frames+' / '+c.frame_count:'—')+'</td><td>'+stateLabel(c)+'</td></tr>').join('');
 $('all-stage').insertAdjacentHTML('beforeend',data.cases.map((c,i)=>'<article class="case-row'+(strongCase(c)?' quality-high':'')+'" data-case="'+c.id+'" data-state="'+(available(c)?'idle':'pending')+'"><h3><button class="case-link" data-select="'+i+'">'+c.id.slice(4)+' · '+esc(label(c))+'</button><small>'+esc(c.kind)+' · '+stateLabel(c)+(available(c)?' · F-score '+fmt(c.all.mean_fscore):'')+(strongCase(c)?' · 高分表现':'')+'</small><small data-stamp>'+stateLabel(c)+'</small></h3>'+modes.map((m,k)=>'<div class="slot" data-mode="'+m+'"><span>'+['原始 · 点云','Astra · 点云','原始 · 数据集表面','Astra · 零水平面'][k]+'</span><div class="empty-note">'+(available(c)?'滚动到此行加载':'待实验完成')+'</div></div>').join('')+'</article>').join(''));

 single=new Stage($('single-stage'));$('case-select').onchange=e=>select(+e.target.value);$('previous').onclick=()=>select(index-1);$('next').onclick=()=>select(index+1);$('retry').onclick=()=>select(index);for(const b of document.querySelectorAll('[data-select]'))b.onclick=()=>{select(+b.dataset.select);$('single-title').scrollIntoView({behavior:'smooth',block:'start'});};
 for(const id of ['play','all-play'])$(id).onclick=()=>{playing=!playing;last=performance.now();clockUI();};for(const id of ['time','all-time'])$(id).oninput=e=>{progress=+e.target.value/1000;playing=false;clockUI();dirty=true;};for(const id of ['reset','all-reset'])$(id).onclick=reset;document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{pose={yaw:b.dataset.view==='oblique'?.65:0,pitch:b.dataset.view==='top'?1.55:b.dataset.view==='oblique'?.36:0,zoom:1};dirty=true;});
 $('all-comparison').addEventListener('toggle',()=>{if($('all-comparison').open){try{overview??=new Stage($('all-stage'));loadVisible();}catch(e){$('all-status').textContent='无法建立全案例视图：'+e.message;}}else{loadEpoch++;overview?.clear();evict();}dirty=true;});$('all-scroll').addEventListener('scroll',requestVisible);$('all-retry').onclick=()=>{for(const c of visibleCases())failed.delete(c.id);loadVisible();};window.addEventListener('resize',()=>{requestVisible();dirty=true;});document.addEventListener('visibilitychange',()=>{last=performance.now();dirty=true;});new ResizeObserver(()=>{dirty=true;requestVisible();}).observe($('single-stage'));publishedSignature=resultSignature(data);clockUI();await select(0);requestAnimationFrame(tick);setInterval(refreshPublished,60000);document.addEventListener('visibilitychange',()=>{if(!document.hidden)refreshPublished();});
 }catch(e){$('load-status').textContent='页面初始化失败：'+e.message;document.body.dataset.state='error';}}
init();
