import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'
import { planes, type Genome } from '../lib/topology'

type Props = { genomes: Genome[]; active: boolean; still: boolean; evolve?: boolean; aside?: boolean }

// Batch the wire grid, connections and moving pulses into three draw calls.
function buffers(genome: Genome) {
  const stages = planes(genome)
  const wires: number[] = [], colors: number[] = [], points: number[] = [], paths: number[] = []
  const count = stages.length
  const line = (a: number[], b: number[], c: THREE.Color) => {
    wires.push(...a,...b)
    colors.push(c.r,c.g,c.b,c.r,c.g,c.b)
  }
  const depth = Math.min(5.3, (count-1)*.96)
  const z = (i:number) => depth*(i/Math.max(1,count-1)-.5)
  stages.forEach(({color,size},i)=>{
    const c = new THREE.Color(color)
    const r = size * 1.27
    const n = count > 16 ? 5 : 10
    for(let k=0;k<=n;k++){
      const x = r*(2*k/n-1)
      const shade = c.clone().multiplyScalar(k===0||k===n ? 1.8 : .24)
      line([x,-r,z(i)],[x,r,z(i)],shade)
      line([-r,x,z(i)],[r,x,z(i)],shade)
      for(let j=0;j<=n;j++) points.push(x,r*(2*j/n-1),z(i))
    }
    if(!i)return
    for(let j=0;j<25;j++){
      const a = [(j%5-2)*.51*stages[i-1].size,(Math.floor(j/5)-2)*.51*stages[i-1].size,z(i-1)]
      const b = [((j*3)%5-2)*.51*size,(Math.floor(j/5)-2)*.51*size,z(i)]
      line(a,b,new THREE.Color('#3472ba').multiplyScalar(.32))
      paths.push(...a,...b)
    }
  })
  return {wires:new Float32Array(wires),colors:new Float32Array(colors),points:new Float32Array(points),paths,depth,stages}
}

function Stack({genomes,aside,still,evolve}:Props){
  const group=useRef<THREE.Group>(null)
  const time=useRef(0)
  const size=useThree(s=>s.size)
  const width=useThree(s=>s.viewport.width)
  const height=useThree(s=>s.viewport.height)
  const offset=aside && size.width>640
  const {wires,colors,points,paths,depth,stages}=useMemo(()=>buffers(genomes[0]),[genomes])
  const pulses=useMemo(()=>new THREE.BufferAttribute(new Float32Array(paths.length/2),3),[paths])
  useFrame(({pointer},delta)=>{
    const g=group.current
    if(!g)return
    const dt=still ? 0 : Math.min(delta,.05)
    time.current+=dt
    const t=time.current
    g.rotation.y=THREE.MathUtils.damp(g.rotation.y,1.02+Math.sin(t*.45)*.12+pointer.x*.24,4,dt)
    g.rotation.x=THREE.MathUtils.damp(g.rotation.x,.42+Math.sin(t*.34)*.09-pointer.y*.2,4,dt)
    const step=Math.max(1,Math.min(7,stages.length-1))
    for(let k=0;k<pulses.count;k++){
      const a=k*6
      const u=(t*(evolve ? .42 : .32)*step+(k%25)*.618)%1
      for(let j=0;j<3;j++) pulses.array[k*3+j]=paths[a+j]+(paths[a+3+j]-paths[a+j])*u
    }
    pulses.needsUpdate=true
    g.position.y=Math.sin(t*.72)*.08
  })
  return <group position={[offset?width*.23:0,0,0]} scale={Math.min(height/5.25,width*(offset ? .51 : .94)/(depth+2.25))}>
    <group ref={group} rotation={[.42,1.02,-.12]}>
      <lineSegments><bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[wires,3]}/>
        <bufferAttribute attach="attributes-color" args={[colors,3]}/>
      </bufferGeometry><lineBasicMaterial vertexColors transparent opacity={.87} depthWrite={false}/></lineSegments>
      <points><bufferGeometry><bufferAttribute attach="attributes-position" args={[points,3]}/></bufferGeometry>
        <pointsMaterial color="#96dfff" size={2} sizeAttenuation={false} transparent opacity={.68} depthWrite={false}/></points>
      <points frustumCulled={false} renderOrder={2}><bufferGeometry><primitive object={pulses} attach="attributes-position"/></bufferGeometry>
        <shaderMaterial transparent depthWrite={false} blending={THREE.AdditiveBlending}
          vertexShader="void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=13.;}"
          fragmentShader="void main(){float d=length(gl_PointCoord-.5);gl_FragColor=vec4(.38,.82,1.,exp(-d*d*28.)*.7+exp(-d*d*220.)*2.);}" />
      </points>
      {stages.map(({color,size},i)=><mesh key={i} position={[0,0,depth*(i/Math.max(1,stages.length-1)-.5)]}>
        <planeGeometry args={[size*2.54,size*2.54]}/><meshBasicMaterial color={color} transparent opacity={.14} side={THREE.DoubleSide} depthWrite={false}/>
      </mesh>)}
    </group>
  </group>
}
export default function Scene(props:Props){
  return <Canvas orthographic flat dpr={[1,1.25]} frameloop={props.active?'always':'demand'} camera={{position:[0,0,10],zoom:85}} gl={{alpha:true,antialias:true,powerPreference:'low-power'}}>
    <Stack {...props}/>
  </Canvas>
}
