import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useMemo, useRef, useEffect } from 'react'
import * as THREE from 'three'

function buildNetwork(){
 let seed=81
 const random=()=> (seed=seed*16807%2147483647)/2147483647
 const lines:number[]=[],colors:number[]=[],nodes:number[]=[],sizes:number[]=[],tints:number[]=[],phases:number[]=[]
 const cyan=new THREE.Color('#10eaff'),amber=new THREE.Color('#ff9031')
 function node(p:THREE.Vector3,color:THREE.Color,size:number,phase:number){
   nodes.push(...p.toArray());sizes.push(size);tints.push(...color.toArray());phases.push(phase)
 }
 function branch(start:THREE.Vector3,a:number,len:number,level:number,color:THREE.Color,phase:number){
   let p=start
   for(let i=0;i<14;i++){
     a+=(random()-.5)*.52
     const q=p.clone().add(new THREE.Vector3(Math.cos(a),Math.sin(a),(random()-.5)*1.6).multiplyScalar(len/14))
     lines.push(...p.toArray(),...q.toArray())
     const tint=color.clone().multiplyScalar(.15+level*.12)
     colors.push(...tint.toArray(),...tint.toArray())
     if(i%2===0)node(q,color,1.2+level*1.5,phase+i/70)
     p=q
   }
   node(p,color,5+level*3,phase+.2)
   if(level>0)for(const side of [-1,1])branch(p,a+side*(.16+random()*.72),len*(.55+random()*.38),level-1,color,phase+.2)
 }
 for(const [x,y,z,scale] of [[0,0,0,1],[3.2,1.1,-.8,.52],[-3,-1,.1,.47],[2.4,-1.9,.4,.36]]){
   const origin=new THREE.Vector3(x,y,z)
   for(let j=0;j<16;j++)branch(origin,j*Math.PI/8,(.82+random()*.68)*scale,3,j%5?cyan:amber,random()*.25)
   for(let i=0;i<240;i++)node(origin.clone().add(new THREE.Vector3().randomDirection().multiplyScalar((.12+random()**3*.47)*scale)),amber,random()*9,random())
   node(origin,amber,195*scale,-1)
   node(origin,amber,80*scale,-1)
 }
 return {lines:new Float32Array(lines),colors:new Float32Array(colors),nodes:new Float32Array(nodes),sizes:new Float32Array(sizes),tints:new Float32Array(tints),phases:new Float32Array(phases)}
}
function Neurons({active}:{active:boolean}){
 const invalidate=useThree(s=>s.invalidate)
 useEffect(()=>{
   if(!active)return
   const timer=window.setInterval(()=>invalidate(),40)
   return()=>window.clearInterval(timer)
 },[active,invalidate])
 const group=useRef<THREE.Group>(null)
 const data=useMemo(buildNetwork,[])
 const uniforms=useMemo(()=>({clock:{value:0}}),[])
 useFrame(({clock,pointer})=>{
   const t=clock.elapsedTime
   uniforms.clock.value=t
   if(group.current){
     group.current.rotation.y=THREE.MathUtils.lerp(group.current.rotation.y,Math.sin(t*.35)*.17+pointer.x*.25,.05)
     group.current.rotation.x=THREE.MathUtils.lerp(group.current.rotation.x,Math.cos(t*.28)*.11-pointer.y*.2,.05)
     group.current.scale.setScalar(1+.025*Math.sin(t*1.4))
   }
 })
 return <group ref={group}>
 <lineSegments><bufferGeometry>
 <bufferAttribute attach="attributes-position" args={[data.lines,3]}/>
 <bufferAttribute attach="attributes-color" args={[data.colors,3]}/>
 </bufferGeometry><lineBasicMaterial vertexColors transparent opacity={.58} blending={THREE.AdditiveBlending} depthWrite={false}/></lineSegments>
 <points><bufferGeometry>
 <bufferAttribute attach="attributes-position" args={[data.nodes,3]}/>
 <bufferAttribute attach="attributes-tint" args={[data.tints,3]}/>
 <bufferAttribute attach="attributes-phase" args={[data.phases,1]}/>
 <bufferAttribute attach="attributes-size" args={[data.sizes,1]}/>
 </bufferGeometry>
 <shaderMaterial uniforms={uniforms} transparent blending={THREE.AdditiveBlending} depthWrite={false}
 vertexShader={`attribute vec3 tint;attribute float size,phase;uniform float clock;varying vec3 v;
 void main(){vec4 p=modelViewMatrix*vec4(position,1.);
 float pulse=phase<0.?0.7+0.2*sin(clock*3.):pow(max(0.,cos(6.28*(phase-clock*.39))),22.);
 v=tint*(.42+pulse*1.9);gl_Position=projectionMatrix*p;gl_PointSize=size*(.8+pulse)*6./(-p.z);}`}
 fragmentShader={`varying vec3 v;void main(){float r=length(gl_PointCoord-.5);gl_FragColor=vec4(v+vec3(.54)*exp(-r*32.),pow(max(0.,1.-2.*r),3.));}`}/>
 </points></group>
}
export default function Scene({active}:{active:boolean}){
 return <Canvas dpr={1} frameloop="demand" camera={{position:[0,0,6],fov:48}} gl={{alpha:true,antialias:true,powerPreference:'low-power'}}><Neurons active={active}/></Canvas>
}
