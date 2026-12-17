export function nearestFrame(times,t){let best=0;for(let i=1;i<times.length;i++)if(Math.abs(times[i]-t)<Math.abs(times[best]-t))best=i;return best;}
export function decodeMotion(buffer,record){let offset=0;const d=new DataView(buffer);const u=()=>{if(offset+4>buffer.byteLength)throw Error('数据被截断');const v=d.getUint32(offset,true);offset+=4;return v;};const array=(Type,n)=>{if(!Number.isSafeInteger(n)||n<0||offset+n*4>buffer.byteLength)throw Error('数据长度异常');const v=new Type(buffer,offset,n);offset+=n*4;return v;};
 const version=u(),count=u(),nv=u(),nf=u();if(version!==2||count!==record.times.length||count<1||count>128||nv>1000000||nf>2000000)throw Error('不支持的动态数据');const faces=array(Uint32Array,nf*3),frames=[];
 for(let i=0;i<count;i++){const nt=u(),np=u();if(nt>16384||np>16384)throw Error('点数异常');const truth=array(Float32Array,nt*3),pred=array(Float32Array,np*3),v=array(Float32Array,nv*3);const pv=u(),pf=u();if(pv>1000000||pf>2000000)throw Error('网格规模异常');frames.push({truth,pred,truthMesh:{v,f:faces},predMesh:{v:array(Float32Array,pv*3),f:array(Uint32Array,pf*3)}});}
 if(offset!==buffer.byteLength)throw Error('数据长度不匹配');return {frames,bytes:buffer.byteLength};
}
