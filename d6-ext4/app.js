"use strict";
const $=id=>document.getElementById(id);
const el=(tag,txt,cls='')=>{let e=document.createElement(tag);e.className=cls;if(txt!=null)e.textContent=txt;return e};
const result=x=>x?'通过':'未通过',rate=(items,fn)=>items.filter(fn).length+'/'+items.length;
function makePair(g,boxes,r,key,resetters){
 if(!g.vertices.length){boxes.forEach(c=>c.replaceWith(el('div','无零等值面','blank')));return}
 let az=r.az,angle=r.el,zoom=1,drag,queued=false;
 const init=key==='C'&&r.view?r.view:getView([measure(g,az,angle)]);
 const draw=()=>{
  queued=false;
  const pos=az===r.az&&angle===r.el?init:getView([measure(g,az,angle)]);
  const view=[pos[0],pos[1],zoom*init[2]];
  boxes.forEach((c,i)=>{
   c.getContext('2d').putImageData(new ImageData(paint(g,c.width,c.height,az,angle,view,!i),c.width,c.height),0,0)
  });
 };
 function schedule(){if(!queued){queued=true;requestAnimationFrame(draw)}}
 function reset(){az=r.az;angle=r.el;zoom=1;schedule()}
 resetters.push(reset);
 boxes.forEach(c=>{
  c.onpointerdown=e=>{drag=[e.clientX,e.clientY,az,angle];c.setPointerCapture(e.pointerId)};
  c.onpointermove=e=>{if(!drag)return;az=drag[2]-(e.clientX-drag[0])*.012;angle=drag[3]+(e.clientY-drag[1])*.012;schedule()};
  c.onlostpointercapture=c.onpointercancel=c.onpointerup=()=>{drag=null};
  c.ondblclick=reset;
  function resize(factor){zoom=Math.min(5,Math.max(.3,zoom*factor));schedule()}
  c.onwheel=e=>{e.preventDefault();resize(Math.exp(-.001*e.deltaY))};
  c.onkeydown=e=>{
   switch(e.key){
    case 'ArrowRight':az+=.15;break;case 'ArrowLeft':az-=.15;break;case 'ArrowUp':angle+=.15;break;case 'ArrowDown':angle-=.15;break;
    case '+':case '=':resize(1.15);break;case '-':resize(.87);break;case 'Home':reset();break;default:return;
   }
   e.preventDefault();schedule()
  };
 });
 draw();
}
let all=[], activeGroup, cleanup=[];
const loaders=new WeakMap(), visibility=new WeakMap();
const preload=new IntersectionObserver(entries=>{
 for(const e of entries)if(e.isIntersecting && loaders.has(e.target)){
  preload.unobserve(e.target);
  loaders.get(e.target)();
  loaders.delete(e.target);
 }
},{rootMargin:'650px 0px'});
const watch=new IntersectionObserver(entries=>{
 for(const e of entries)visibility.get(e.target)?.(e.isIntersecting)
});
function createCase(r){
 const article=$('case').content.firstElementChild.cloneNode(true);
 const find=selector=>article.querySelector(selector);
 const pilot=r.id.startsWith('p');
 article.id=r.id;
 article.setAttribute('aria-labelledby','title-'+r.id);
 find('h2').id='title-'+r.id;
 find('.number').textContent=String(r.number).padStart(2,'0');
 find('.number').href='#'+r.id;
 find('.title').textContent=r.title;
 if(r.objects)find('h2').append(el('small',r.kind,'kind'));
 find('.motion').textContent='目标动作　'+r.motion;
 if(r.review&&(!r.objects||!r.static||!r.metrics.initial)) find('.motion').after(el('p',r.review,'review'));
 if(r.id==='m29'||(pilot&&r.title==='让行')){
  const link=el('a','查看复测 →','comparison');
  link.href=r.id==='m29'?'#l03':'#l12';
  const msg=el('p',r.id==='m29'?'原布局中手与提手分离。':'原布局中车辆朝向有误。','review');
  if(all.some(x=>'#'+x.id===link.hash))msg.append('　',link);
  find('.motion').after(msg);
 }
 find('.status').title=pilot?'两阶段独立评估':'首帧通过并不代表后续动作符合指令';
 for(const [label,pass] of [['静态几何',r.static],[pilot?'动态几何':'首帧几何',pilot?r.dynamic:r.metrics?.initial]]){
  if(typeof pass==='boolean')find('.status').append(el('span',label+result(pass),pass?'ok':'fail'));
 }
 const sources=r.objects||[r.a,r.b], keys=[...'ABEFG'.slice(0,sources.length),'C'];
 const labels=[...sources,'静态组合'];
 const box=find('.matrix'), pairs=keys.map(()=>[]), videos=[],resetters=[];
 if(r.id.startsWith('j')){
  box.classList.add('joint');
  requestAnimationFrame(()=>{if(box.isConnected)box.scrollLeft=box.scrollWidth});
  box.style.setProperty('--sources',sources.length);
  const slow=el('button','慢放','slow');slow.setAttribute('aria-pressed','false');
  slow.onclick=()=>{const on=slow.getAttribute('aria-pressed')!=='true';slow.setAttribute('aria-pressed',String(on));videos.forEach(v=>v.playbackRate=on?.5:1)};
  find('.player').prepend(slow);
 }
 box.style.setProperty('--columns',keys.length+1);
 const button=find('.play'), slider=find('input'), error=find('.error');
 const cancel=new AbortController();
 let visible=false,auto=true,anim,version=0,loaded=false;
 function stamp(frame){
  slider.value=frame;
  find('output').textContent='t = '+(frame/(r.frames-1)).toFixed(2);
 }
 function tick(){
  const [a,b]=videos;
  if(Math.abs(b.currentTime-a.currentTime)>.075&&b.readyState>=2&&!b.seeking)b.currentTime=a.currentTime;
  stamp(Math.min(r.frames-1,Math.floor(a.currentTime*r.fps)));
  anim=requestAnimationFrame(tick);
 }
 function pause(){
  version++;
  cancelAnimationFrame(anim);
  videos.forEach(v=>v.pause());
  button.textContent='播放';
 }
 async function sync(){
  pause();
  if(!loaded||!visible||!auto||document.hidden)return;
  const token=version;
  button.textContent='暂停';
  try{
   await Promise.all(videos.map(v=>v.play()));
   if(version===token)tick();
  }catch(err){
   if(version!==token)return;
   pause();auto=false;
   if(err.name!=='NotAllowedError')error.textContent='视频暂时无法播放，请重试。';
  }
 }
 button.onclick=()=>{auto=!auto;sync()};
 slider.max=r.frames-1;stamp(0);
 slider.oninput=()=>{
  auto=false;pause();
  const i=Number(slider.value);stamp(i);
  videos.forEach(v=>v.currentTime=(i+.2)/r.fps);
 };
 find('.reset').onclick=()=>resetters.forEach(fn=>fn());
 box.append(...['',...sources.map((name,i)=>'原始 '+(i+1)+' · '+name),'静态组合','动态组合'].map(t=>el('div',t)));
 if(r.id.startsWith('j')){
  const zoom=el('button','动态组合 ⤢','enlarge');
  zoom.title='放大动态画面';zoom.setAttribute('aria-pressed','false');
  box.lastElementChild.replaceChildren(zoom);
  zoom.onclick=()=>{
   const large=box.classList.toggle('expanded');
   zoom.setAttribute('aria-pressed',String(large));
   zoom.title=large?'恢复原比例':'放大动态画面';
   zoom.textContent=large?'恢复原比例 ↙':'动态组合 ⤢';
   box.scrollLeft=box.scrollWidth;
  };
 }
 for(const [kind,label] of [['cloud','点云'],['surface','表面']]){
  box.append(el('div',label,'label'));
  for(let i=0;i<keys.length;i++){
   const c=el('canvas');c.width=640;c.height=480;c.tabIndex=0;
   c.setAttribute('aria-label',labels[i]+label+'，方向键旋转，加减键缩放');
   pairs[i].push(c);box.append(c);
  }
  const v=el('video');v.loop=v.playsInline=v.muted=true;v.preload='none';
  v.setAttribute('aria-label','动态'+label);v.dataset.kind=kind;
  v.onclick=button.onclick;box.append(v);videos.push(v);
 }
 loaders.set(box,()=>{
  for(const v of videos){
   const kind=v.dataset.kind;
   v.poster=r.url+'/'+kind+'.png';
   for(const ext of ['mp4','webm']){
    const s=el('source');s.src=r.url+'/'+kind+'.'+ext;s.type='video/'+ext;v.append(s);
   }
  }
  loaded=true;sync();
  for(const [i,k] of keys.entries()){
   fetch(r.url+'/'+k+'.bin',{signal:cancel.signal}).then(res=>{
    if(!res.ok)throw Error(res.status);
    return res.arrayBuffer();
   }).then(buf=>{
    if(!cancel.signal.aborted)makePair(readGeometry(buf),pairs[i],r,k,resetters);
   }).catch(()=>{
    if(!cancel.signal.aborted)error.textContent=labels[i]+' 的三维数据加载失败，请刷新。';
   });
  }
 });
 visibility.set(box,on=>{visible=on;sync()});
 preload.observe(box);watch.observe(box);
 document.addEventListener('visibilitychange',sync,{signal:cancel.signal});
 cleanup.push(()=>{
  preload.unobserve(box);watch.unobserve(box);
  loaders.delete(box);visibility.delete(box);
  cancel.abort();pause();
  videos.forEach(v=>{v.replaceChildren();v.removeAttribute('poster');v.load()});
 });
 const metrics=['静态 F@0.02　'+r.f02.toFixed(3)];
 if(pilot){
  metrics.push('动态平均 F@0.02　'+r.mean02.toFixed(3),'几何通过帧　'+r.valid+' / '+r.frames);
  if(r.error)metrics.push('末帧位移误差 A / B　'+r.error.map(x=>x.toFixed(4)).join(' / '))
 }else if(r.metrics)metrics.push('存在等值面的帧　'+r.metrics.nonempty+' / '+r.frames);
 find('.metrics').replaceChildren(...metrics.map(t=>el('span',t)));
 if(pilot&&r.reason)find('.metrics').append(el('div',r.reason,'fail'));
 const info=find('.info');info.replaceChildren();
 const note=t=>info.append(el('p',t));
 if(pilot){
  note('本组取自方向 6 实验 3 设置 2。Astra 先读 A、B 的权重和布局，直接给出 C，再读 A、B、C 和位移指令，给出 D。静态网络为 3 → 64 → 64 → 1，动态只增加时间输入。两个物体均作匀速刚体平移，未要求关节动作。');
  note('A、B 在原坐标中单独放大展示。组合时两者缩放至 0.55 倍。初始原点分别为 '+r.origins.map(x=>'('+x.join(', ')+')').join(' 和 ')+'，目标位移分别为 '+r.moves.map(x=>'('+x.join(', ')+')').join(' 和 ')+'。');
  note('对组合表面按最近目标物体分配样本。每个物体在距离 0.05 下的精确率与召回率均需达到 70%。质心、相对位置和间距误差均不超过 0.075，估计重叠体积不超过 0.01。动态需 21 帧全部达标，首帧与 C 的双向平均最近点距离不超过 0.05，两个末帧位移误差均不超过 0.075。');
  note('F@0.02 是更严格距离下两个物体 F1 的平均值，仅作参考。动态的分数以按指令移动后的源物体为目标。');
  if(r.outside!=null)note('事后检查中，静态 C 的 10,000 个表面采样点有 '+(r.outside*100).toFixed(2)+'% 落在两个源网络经缩放和平移后的定义域之外。该检查不参与判分。');
  if(r.audit)note('本例 C '+(r.audit.sum?'与':'不同于')+' A、B 逐元素相加的结果。D 首层有 '+r.audit.moving+' 个非零时间系数，其中 '+r.audit.matched+' 个符合其中一个物体的平移关系 wt = −wxyz · Δ（绝对误差小于 0.0001）。');
  for(const [key,text] of [['scores','逐例指标'],['frames','逐帧指标'],['weight_audit','权重检查'],['extent','范围检查']]){
   const link=el('a',text+'（CSV）');link.href='pilot/'+key+'.csv';link.download=key+'.csv';info.append(link,'　')
  }
 }else if(r.objects){
  note('初始布局　'+r.layout);
  if(r.review)note('画面复核　'+r.review);
  if(r.kind==='刚体与形变')note('第二个物体保持固定姿态做刚体平移。');
  if(r.id.startsWith('j')){
   note('本组按部位控制动作。人物和动物取自实验 3 的静态 MLP，Astra 读取完整权重和预设布局，提交分组参数，编译为单个 3 → 64 → 64 → 1 静态 ReLU 网络。');
   if(r.origin.some(x=>x.dataset.includes('ModelNet40')))note('场景中的道具来自 ModelNet40。Astra 读取这些网络的首尾参数及等值面分层统计。');
   note('Astra 再读静态组合权重和分部位动作指令，选择周期、侧别、起止位置和两种幅度。固定的动作模板将参数编译成时间和局部空间控制层，接入静态网络。视频由这个四维网络逐帧求值。');
  }else note('本组复用方向 6 实验 3 中已有的静态权重。Astra 读取各物体的完整参数和指定布局，在同一套 3 → 64 → 64 → 1 的 ReLU 权重中重新组织特征，再读组合权重，加入时间输入和对应的连接。视频由单个 4 → 64 → 64 → 1 网络逐帧求值。');
  note('原物体按场景朝向单独放大。组合表面的采样点分给最近的源物体。每个物体在距离 0.05 内的精确率和召回率须达到 70%，质心误差须在 0.075 以内。F@0.02 取各物体的平均值。首帧另与静态组合比较，几何指标不评价动作语义。');
  note('各物体静态 F@0.02　'+r.scores.map((s,i)=>sources[i]+' '+s.f02.toFixed(3)).join('　'));
 }else if(r.layout){
  note('初始布局　'+r.layout);
  note('Astra 先读取两套权重，分析部件、朝向和空间关系，再生成单个同结构静态网络 C。动态阶段根据 C、布局与动作指令生成含时间输入的 D。两个隐藏层各有 64 个 ReLU 单元。');
  note('前两列按场景朝向单独展示源物体。将组合表面采样点分给最近的目标物体。距离阈值 0.05 下，两个物体各自的精确率和召回率均须达到 70%，质心误差不超过 0.075。首帧同时对照静态组合与目标布局。');
  note('几何指标不判定手是否握住提手、轮胎是否着地或运动是否自然。');

 }else{
  note('Astra 根据两个原始网络的权重和布局生成同结构的 C，动态阶段只读取 C 和文字指令。D 仅在第一层增加时间输入。');
  note(r.source==='ModelNet40'?'源模型为 ModelNet40 的四隐藏层正弦网络，每层宽 512。':'源模型为实验 3 设置 2 的两隐藏层 ReLU 网络，每层宽 64。');
  note('两个物体分别缩放至原来的 '+(r.source==='ModelNet40'?'0.30':'0.55')+' 倍，两个物体的局部原点分别位于 '+(r.source==='ModelNet40'?'z':'x')+' 轴的 −0.39 和 0.39 处。');
  note('沿世界坐标左右分区评价。两侧在距离 0.05 下的精确率和召回率均须达到 70%，质心误差不超过 0.075。动态首帧分别与 C 和原始目标布局比较。存在等值面只说明能提取表面，动作是否符合指令需另行判断。');
  if(r.details)note(r.details);
  if(r.id==='m10')note('本组因多次返回不完整而补跑。静态阶段沿用前九轮的权重读取记录，补跑时要求 Astra 用较少的分块和覆盖项提交权重。');
 }
 note('点云与表面均由对应网络的零等值面生成。两段视频共用一个进度条，每段展示 '+r.frames+' 个时间点。')
 const provenance=el('details');
 provenance.append(el('summary','原始权重与 SHA-256'));
 r.origin.forEach((src,i)=>{
  const item=el('p',sources[i]+' · '+src.dataset+' · '+src.identity+' · '+src.case);
  item.append(el('br'),el('code',src.original),el('br'),el('code',src.sha256));
  provenance.append(item);
 });
 if(r.sha256)r.sha256.forEach((h,i)=>provenance.append(el('p',(i?'动态组合　':'静态组合　')+h)));
 info.append(provenance);
 return article;
}
// Visual review within each source and motion type. Keep stable case IDs for links.
// Prioritize clear shapes, plausible contact, and motion without breakup across frames.
const displayOrder = [
  'm09 m04 m08 m05 m03 m02 m07 m01 m10 m06',
  'm15 m11 m13 m16 m14 m19 m17 m20 m12 m18',
  'l12 p01 p06 p07 p02 p08 p10 p04 p03 p05 p09',
  'j03 j02 j29 j19 j06 j26 w04 w27 w25 j08 l03 j01 w01 j25 m24 w23 j18 w21 w06 j15 w03 j21 l07 w07 w29 j30 w16 w02 j20 m30 w19 j22 w28 j05 m22 w24 j27 m28 w13 j14 w09 j11 w26 m29 j16 m27 l05 j04 m21 j24 j28 l06 w10 w30 j12 l04 j17 w22 j13 m26 w14 w20 j23 l10 j09 l01 j10 w15 l02 w08 j07 l09 w05 l08 m23 m25 w18 w11 w12 w17',
].join(' ').split(' ');
const rank = new Map(displayOrder.map((id,i)=>[id,i]));
const priority = r=>rank.get(r.id)??rank.size;

function show(){
 const hash=location.hash.slice(1);
 const target=all.find(x=>x.id===hash);
 const source=target?.source||(/^s[1-4]$/.test(hash)?'ModelNet40':'Astra 构建');
 const motion=target?.motionType||(['s1','s2'].includes(hash)?'刚体':'含形变');
 const group=source+motion;
 if(group!==activeGroup){
  cleanup.forEach(fn=>fn());cleanup=[];
  activeGroup=group;
  $('source').value=source;
  $('group').value=motion;
  const rows=all.filter(x=>x.source===source&&x.motionType===motion);
  const evaluated=rows.filter(x=>typeof x.metrics?.initial==='boolean');
  const summary=[rows.length+' 组','静态几何通过 '+rate(rows,x=>x.static)];
  const triples=rows.filter(r=>r.objects?.length>=3);
  if(triples.length)summary.push('三物体及以上 '+triples.length+' 组');
  if(evaluated.length===rows.length)summary.push('首帧几何通过 '+rate(rows,x=>x.metrics.initial));
  $('summary').textContent=summary.join(' · ');
  $('cases').replaceChildren(...rows.map(createCase));
 }
 if(target&&target.id!==$('cases').firstElementChild.id)$(target.id).scrollIntoView();
 else window.scrollTo(0,0);
}
$('source').onchange=$('group').onchange=()=>{
 const first=all.find(x=>x.source===$('source').value&&x.motionType===$('group').value);
 history.pushState(null,'','#'+first.id);
 show();
};
window.addEventListener('hashchange',show);
Promise.all(['main','pilot','layout','existing','joints','origins'].map(k=>fetch(k+'.json?v=joints30',{cache:'no-cache'}).then(res=>res.json()))).then(data=>{
 const counts=new Map();
 const origins=data.pop();
 all=data.flat().sort((a,b)=>priority(a)-priority(b)).map(r=>{
  const source=r.group.includes('ModelNet')?'ModelNet40':'Astra 构建';
  const motionType=r.group.includes('含形变')?'含形变':'刚体';
  const key=source+motionType;
  const number=(counts.get(key)||0)+1;
  counts.set(key,number);
  return {...r,source,motionType,number,origin:r.origin||origins[r.id]};
 });
 if(all.length!==111||all.some(r=>!r.origin||!rank.has(r.id))||counts.size!==4||new Set(all.map(r=>r.id)).size!==all.length)throw Error('incomplete case list');
 show()
}).catch(err=>{$('notice').textContent='无法加载案例清单，请刷新页面。';console.error(err)});
