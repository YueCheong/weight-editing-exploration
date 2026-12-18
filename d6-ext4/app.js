"use strict";
const $=id=>document.getElementById(id);
const el=(tag,txt,cls='')=>{let e=document.createElement(tag);e.className=cls;if(txt!=null)e.textContent=txt;return e};
const result=x=>x?'通过':'未通过',rate=(items,fn)=>items.filter(fn).length+'/'+items.length;
let all=[],rows=[],current,version=0,resetters=[],videos=[],cancel,playing=false,anim;
$('orig').onclick=()=>document.querySelector('.scroll').scrollTo({left:0,behavior:'instant'});
$('pair').onclick=()=>document.querySelector('.scroll').scrollTo({left:9999,behavior:'instant'});
function jump(id){if(location.hash==='#'+id)show();else location.hash=id}
function step(dir){jump(rows[(rows.indexOf(current)+dir+rows.length)%rows.length].id)}
$('group').onchange=()=>jump(all.find(x=>x.group===$('group').value).id);
$('choice').onchange=()=>jump($('choice').value);
$('back').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('reset').onclick=()=>resetters.forEach(fn=>fn());
function makePair(g,boxes,r,key){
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
function updateTime(frame){$('time').value=frame;$('stamp').textContent='t = '+(frame/(current.frames-1)).toFixed(2)}
function tick(){
 if(!playing)return;
 const [a,b]=videos;
 if(Math.abs(b.currentTime-a.currentTime)>.075&&b.readyState>=2&&!b.seeking)b.currentTime=a.currentTime;
 updateTime(Math.min(current.frames-1,Math.floor(a.currentTime*current.fps)));
 anim=requestAnimationFrame(tick)
}
function pause(){
 playing=false;videos.forEach(v=>v.pause());cancelAnimationFrame(anim);$('play').textContent='播放'
}
async function play(){
 const v=version;playing=true;$('play').textContent='暂停';
 try{await Promise.all(videos.map(x=>x.play()));if(v===version&&playing){cancelAnimationFrame(anim);tick()}}
 catch(err){if(v===version&&playing){pause();if(err.name!=='NotAllowedError')$('notice').textContent='视频暂时无法播放，请重试。'}}
}
$('play').onclick=()=>playing?pause():play();
$('time').oninput=()=>{pause();const i=+$('time').value;updateTime(i);videos.forEach(v=>v.currentTime=(i+.2)/current.fps)};
function show(){
 const hash=location.hash.slice(1);
 const legacy={s1:'ModelNet40 · 刚体',s2:'ModelNet40 · 刚体',s3:'ModelNet40 · 含形变',s4:'ModelNet40 · 含形变'};
 let r=all.find(x=>x.id===hash)||all.find(x=>x.group===legacy[hash])||all[0];
 if(!r)return;
 const rev=++version;
 if(cancel)cancel.abort();cancel=new AbortController();
 pause();videos=[];resetters=[];current=r;
 const pilot=r.id.startsWith('p');
 $('notice').textContent='';$('group').value=r.group;rows=all.filter(x=>x.group===r.group);
 $('choice').replaceChildren(...rows.map(x=>new Option(x.id.slice(1)+'　'+x.title+' · '+x.a+'与'+x.b+(pilot&&!x.joint?'　未通过':''),x.id)));
 $('choice').value=r.id;
 $('choice').setAttribute('title',r.a+' × '+r.b);
 $('status').title=pilot?'两阶段独立评估':'首帧通过并不代表后续动作符合指令';
 $('next').disabled=$('back').disabled=rows.length<2;
 $('summary').textContent='本组已展示 '+rows.length+' / 10　 ·　静态组合通过 '+rate(rows,x=>x.static)+(pilot?'　 ·　动态通过 '+rate(rows,x=>x.dynamic)+'　 ·　两阶段均通过 '+rate(rows,x=>x.joint):'　 ·　动态首帧通过 '+rate(rows,x=>x.metrics?.initial));
 $('title').textContent=r.title;
 $('motion').textContent='目标动作　'+r.motion;
 $('status').replaceChildren(...[['静态',r.static],[pilot?'动态':'动态首帧',pilot?r.dynamic:r.metrics?.initial]].filter(x=>typeof x[1]==='boolean').map(([label,pass])=>el('span',label+result(pass)+'　',pass?'ok':'fail')));
 const box=$('matrix');
 box.replaceChildren(...['','原始 A · '+r.a,'原始 B · '+r.b,'静态组合 C','动态组合 D'].map(t=>el('div',t)));
 document.querySelector('article').hidden=false;
 const pairs=[[],[],[]];
 for(const [kind,label] of [['cloud','点云'],['surface','表面']]){
  box.append(el('div',label,'label'));
  for(let i=0;i<3;i++){
   const c=el('canvas');c.width=768;c.height=576;c.tabIndex=0;c.setAttribute('aria-label',[r.a,r.b,'静态组合'][i]+label+'，方向键旋转，加减键缩放');pairs[i].push(c);box.append(c)
  }
  const v=el('video');v.loop=v.playsInline=v.muted=true;v.preload='auto';v.poster=r.url+'/'+kind+'.png';v.setAttribute('aria-label','动态'+label);
  for(const ext of ['mp4','webm']){const s=el('source');s.src=r.url+'/'+kind+'.'+ext;s.type='video/'+ext;v.append(s)}
  v.onclick=$('play').onclick;box.append(v);videos.push(v)
 }
 $('time').max=r.frames-1;updateTime(0);play();
 for(const [i,k] of [...'ABC'].entries()){
  fetch(r.url+'/'+k+'.bin',{signal:cancel.signal}).then(res=>{if(!res.ok)throw Error(res.status);return res.arrayBuffer()}).then(buf=>{
   if(version===rev)makePair(readGeometry(buf),pairs[i],r,k)
  }).catch(e=>{if(version===rev)$('notice').textContent=k+' 的三维数据加载失败，请刷新。'})
 }
 const metrics=['静态 F@0.02　'+r.f02.toFixed(3)];
 if(pilot){
  metrics.push('动态平均 F@0.02　'+r.mean02.toFixed(3),'几何通过帧　'+r.valid+' / '+r.frames);
  if(r.error)metrics.push('末帧位移误差 A / B　'+r.error.map(x=>x.toFixed(4)).join(' / '))
 }else if(r.metrics)metrics.push('存在等值面的帧　'+r.metrics.nonempty+' / '+r.frames,'动作语义需结合视频判断');
 $('metrics').replaceChildren(...metrics.map(t=>el('span',t)));
 if(pilot&&r.reason)$('metrics').append(el('div',r.reason,'fail'));
 $('hint').firstChild.textContent='前三列可拖动旋转、滚轮缩放。各列上下视角同步。';
 const info=$('info');info.replaceChildren();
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
 }else{
  note('Astra 根据两个原始网络的权重和布局生成同结构的 C，动态阶段只读取 C 和文字指令。D 仅在第一层增加时间输入。');
  note(r.group.includes('ModelNet')?'源模型为 ModelNet40 的四隐藏层正弦网络，每层宽 512。':'源模型为实验 3 设置 2 的两隐藏层 ReLU 网络，每层宽 64。');
  note('两个物体分别缩放至原来的 '+(r.group.includes('ModelNet')?'0.30':'0.55')+' 倍，中心布局以 x = −0.39 和 x = 0.39 为原点。');
  note('沿世界坐标左右分区评价。两侧在距离 0.05 下的精确率和召回率均须达到 70%，质心误差不超过 0.075。动态首帧分别与 C 和原始目标布局比较。存在等值面只说明能提取表面，动作是否符合指令需另行判断。');
  if(r.details)note(r.details);
 }
 note('点云与表面均由对应网络的零等值面生成。两段视频共用一个进度条，每段展示 21 个时间点。')
}
window.addEventListener('hashchange',show);
Promise.all(['main','pilot'].map(k=>fetch(k+'.json',{cache:'no-cache'}).then(res=>res.json()))).then(data=>{
 all=data.flat();if(!all.length)throw Error('empty');
 for(const group of new Set(all.map(x=>x.group)))$('group').add(new Option(group,group));
 show()
}).catch(err=>{$('notice').textContent='无法加载案例清单，请刷新页面。';console.error(err)});
