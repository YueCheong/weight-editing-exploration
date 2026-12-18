"use strict";
function readGeometry(buf){
 const [n,m,k]=new Uint32Array(buf,0,3);
 if(buf.byteLength!==12+12*(2*n+m+k))throw Error('模型数据不完整');
 return {vertices:new Float32Array(buf,12,n*3),normals:new Float32Array(buf,12+n*12,n*3),faces:new Uint32Array(buf,12+n*24,m*3),points:new Float32Array(buf,12+n*24+m*12,k*3)}
}
function basis(az,el){
 const c=Math.cos(az),s=Math.sin(az),u=Math.cos(el),v=Math.sin(el);
 return [c,s,0,-s*v,c*v,-u,s*u,-c*u,-v]
}
function measure(geo,az,el){
 const a=geo.vertices,b=basis(az,el),bounds=[Infinity,Infinity,-Infinity,-Infinity];
 for(let j=0;j<a.length;j+=3){
  const x=a[j]*b[0]+a[j+1]*b[1],y=a[j]*b[3]+a[j+1]*b[4]+a[j+2]*b[5];
  bounds[0]=Math.min(bounds[0],x);bounds[1]=Math.min(bounds[1],y);bounds[2]=Math.max(bounds[2],x);bounds[3]=Math.max(bounds[3],y)
 }
 return bounds;
}
function getView(bounds){
 const l=Math.min(...bounds.map(a=>a[0])),r=Math.max(...bounds.map(a=>a[2])),t=Math.min(...bounds.map(a=>a[1])),b=Math.max(...bounds.map(a=>a[3]));
 return isFinite(l)?[(l+r)/2,(t+b)/2,0.85/Math.max((r-l)*.75,b-t,.01)]:[0,0,1]
}
function paint(g,W,H,az,el,view,cloud){
 const a=cloud?g.points:g.vertices,ns=g.normals,f=g.faces,B=basis(az,el),pix=new Uint32Array(W*H),depth=new Float32Array(W*H);
 pix.fill(0xfff9f7f4);depth.fill(-Infinity);
 const scale=H*view[2],ox=W/2-scale*view[0],oy=H/2-scale*view[1],v=new Float32Array(a.length),light=new Float32Array(a.length/3);
 function color(t){
  t=Math.min(1,Math.max(0,t));return 0xff000000|((89+t*147)<<16)|((49+174*t)<<8)|(22+171*t);
 }
 const radius=H*.00225,rr=radius*radius;
 for(let i=0;i<a.length;i+=3){
  const x=a[i],y=a[i+1],z=a[i+2],px=ox+scale*(x*B[0]+y*B[1]),py=oy+scale*(x*B[3]+y*B[4]+z*B[5]),pz=x*B[6]+y*B[7]+z*B[8];
  if(cloud){
   const rgb=color(.33+.55*pz*view[2]);
   for(let Y=Math.max(0,Math.ceil(py-radius));Y<=Math.min(H-1,py+radius);Y++)for(let X=Math.max(0,Math.ceil(px-radius));X<=Math.min(W-1,px+radius);X++){
    const j=Y*W+X;
    if((X-px)**2+(Y-py)**2<=rr&&pz>depth[j]){pix[j]=rgb;depth[j]=pz}
   }
  }else{
   v[i]=px;v[i+1]=py;v[i+2]=pz;
   const nx=ns[i]*B[0]+ns[i+1]*B[1],ny=ns[i]*B[3]+ns[i+1]*B[4]+ns[i+2]*B[5],nz=ns[i]*B[6]+ns[i+1]*B[7]+ns[i+2]*B[8];
   light[i/3]=.12+.65*Math.max(0,-nx*.38-ny*.65+nz*.65)+.14*(1-Math.abs(nz))+.11*Math.max(0,-nx*.2-ny*.34+nz*.918)**20
  }
 }
 if(!cloud)for(let i=0;i<f.length;i+=3){
  const ia=f[i]*3,ib=f[i+1]*3,ic=f[i+2]*3;
  const x=v[ia],y=v[ia+1],z=v[ia+2],bx=v[ib],by=v[ib+1],cx=v[ic],cy=v[ic+1];
  const x0=Math.max(0,Math.ceil(Math.min(x,bx,cx))),x1=Math.min(W-1,Math.floor(Math.max(x,bx,cx))),y0=Math.max(0,Math.ceil(Math.min(y,by,cy))),y1=Math.min(H-1,Math.floor(Math.max(y,by,cy)));
  const u=bx-x,w=by-y,h=cx-x,k=cy-y,det=u*k-w*h;
  if(Math.abs(det)<1e-8)continue;
  for(let Y=y0;Y<=y1;Y++)for(let X=x0;X<=x1;X++){
   const l=((X-x)*k-(Y-y)*h)/det,m=((Y-y)*u-(X-x)*w)/det,n=1-l-m;
   if(l<-.00001||m<-.00001||n<-.00001)continue;
   const j=Y*W+X,d=n*z+l*v[ib+2]+m*v[ic+2];
   if(d>depth[j]){depth[j]=d;pix[j]=color(n*light[f[i]]+l*light[f[i+1]]+m*light[f[i+2]])}
  }
 }
 return new Uint8ClampedArray(pix.buffer)
}
if(typeof module!=='undefined')module.exports={paint,measure,getView,readGeometry}
