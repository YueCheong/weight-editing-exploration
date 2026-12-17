import * as THREE from '../e1-s2-results/vendor/three.module.js';

export function decodeMesh(buffer){
  const header=new DataView(buffer);
  if(buffer.byteLength<16||String.fromCharCode(...new Uint8Array(buffer,0,4))!=='MSH1')throw new Error('网格文件格式不符');
  const count=header.getUint32(4,true),indices=header.getUint32(8,true),width=header.getUint32(12,true);
  if(!count||indices%3||![2,4].includes(width)||buffer.byteLength!==16+count*12+indices*width)throw new Error('网格文件长度不符');
  const positions=new Float32Array(buffer,16,count*3);
  const triangles=width===2?new Uint16Array(buffer,16+count*12,indices):new Uint32Array(buffer,16+count*12,indices);
  for(const x of positions)if(!Number.isFinite(x)||Math.abs(x)>.60001)throw new Error('网格坐标不符');
  for(const x of triangles)if(x>=count)throw new Error('网格索引不符');
  return {positions,triangles};
}
function viewMatrix(c){
  const cy=Math.cos(c.yaw),sy=Math.sin(c.yaw),cp=Math.cos(c.pitch),sp=Math.sin(c.pitch),cr=Math.cos(c.roll),sr=Math.sin(c.roll);
  return new THREE.Matrix4().set(cr*cy-sr*sp*sy,-sr*cp,cr*sy+sr*sp*cy,0,sr*cy+cr*sp*sy,cr*cp,sr*sy-cr*sp*cy,0,-cp*sy,sp,cp*cy,-4,0,0,0,1);
}
export function updateCamera(camera,pose,width,height,orthographic){
  const scale=Math.min(width,height)*.58*pose.zoom;
  if(orthographic){camera.left=-width/(2*scale);camera.right=width/(2*scale);camera.top=height/(2*scale);camera.bottom=-height/(2*scale);}
  else{camera.aspect=width/height;camera.fov=2*Math.atan(height/(8*scale))*180/Math.PI;}
  camera.near=.1;camera.far=20;camera.updateProjectionMatrix();
  const view=viewMatrix(pose);camera.matrixAutoUpdate=false;camera.matrix.copy(view).invert();camera.matrixWorld.copy(camera.matrix);camera.matrixWorldInverse.copy(view);camera.matrixWorldNeedsUpdate=false;
}
export class MeshView{
  constructor(canvas,notice){
    this.canvas=canvas;this.notice=notice;
    this.renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:false,preserveDrawingBuffer:true});
    this.renderer.setClearColor(0xf6f8fb,1);this.renderer.outputColorSpace=THREE.SRGBColorSpace;this.renderer.toneMapping=THREE.ACESFilmicToneMapping;this.renderer.toneMappingExposure=1.05;
    this.renderer.shadowMap.enabled=true;this.renderer.shadowMap.type=THREE.PCFSoftShadowMap;this.renderer.shadowMap.autoUpdate=false;
    this.scene=new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff,0x7d8290,1.8));
    const light=new THREE.DirectionalLight(0xffffff,2.4);light.position.set(-1.3,2.4,1.8);light.castShadow=true;light.shadow.mapSize.set(1024,1024);light.shadow.camera.left=-.9;light.shadow.camera.right=.9;light.shadow.camera.top=.9;light.shadow.camera.bottom=-.9;light.shadow.camera.near=.1;light.shadow.camera.far=7;light.shadow.bias=-.00015;light.shadow.normalBias=.001;this.scene.add(light);this.scene.add(light.target);
    const fill=new THREE.DirectionalLight(0xcadcf5,.5);fill.position.set(2,1,-2);this.scene.add(fill);
    this.material=new THREE.MeshStandardMaterial({color:canvas.dataset.mesh==='hull'?0xbea98a:canvas.dataset.mesh==='source'?0x679db3:0x168e8b,roughness:.72,metalness:0,flatShading:true,side:THREE.DoubleSide,shadowSide:THREE.DoubleSide});
    this.floor=new THREE.Mesh(new THREE.PlaneGeometry(2.5,2.5),new THREE.MeshStandardMaterial({color:0xf0f3f8,roughness:1,metalness:0}));this.floor.visible=false;this.floor.rotation.x=-Math.PI/2;this.floor.receiveShadow=true;this.scene.add(this.floor);
    this.perspective=new THREE.PerspectiveCamera();this.orthographic=new THREE.OrthographicCamera();this.mesh=null;this.points=null;this.ready=false;
  }
  clear(message='正在加载实体网格…'){
    this.ready=false;
    if(this.mesh){this.scene.remove(this.mesh);this.mesh.geometry.dispose();this.mesh=null;}
    if(this.points){this.scene.remove(this.points);this.points.geometry.dispose();this.points.material.dispose();this.points=null;}
    this.notice.textContent=message;this.notice.hidden=false;this.renderer.clear();
  }
  setMesh(data,groundY,input){
    this.clear();
    if(!data){this.notice.textContent='未生成模型，无法显示';return;}
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(data.positions,3));geometry.setIndex(new THREE.BufferAttribute(data.triangles,1));geometry.computeVertexNormals();geometry.computeBoundingSphere();
    this.mesh=new THREE.Mesh(geometry,this.material);this.mesh.castShadow=true;this.mesh.receiveShadow=true;this.scene.add(this.mesh);
    this.floor.position.y=groundY;
    const pointsGeometry=new THREE.BufferGeometry();pointsGeometry.setAttribute('position',new THREE.BufferAttribute(Float32Array.from(input),3));this.points=new THREE.Points(pointsGeometry,new THREE.PointsMaterial({color:0x53667a,size:2.2,sizeAttenuation:false,transparent:true,opacity:.42,depthWrite:false}));this.points.visible=false;this.scene.add(this.points);
    this.ready=true;this.notice.hidden=true;this.renderer.shadowMap.needsUpdate=true;
  }
  render(pose,orthographic,overlay){
    const rect=this.canvas.getBoundingClientRect();if(!rect.width||!rect.height)return;
    const ratio=Math.min(window.devicePixelRatio||1,2);this.renderer.setPixelRatio(ratio);this.renderer.setSize(rect.width,rect.height,false);
    if(!this.ready){this.renderer.clear();return;}
    this.points.visible=overlay;
    const camera=orthographic?this.orthographic:this.perspective;updateCamera(camera,pose,rect.width,rect.height,orthographic);
    this.renderer.render(this.scene,camera);
  }
}
export function projectionCheck(pose,width,height,orthographic,point){const c=orthographic?new THREE.OrthographicCamera():new THREE.PerspectiveCamera();updateCamera(c,pose,width,height,orthographic);const p=new THREE.Vector3(...point).project(c);return {x:(p.x+1)*width/2,y:(1-p.y)*height/2};}
