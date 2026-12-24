import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { bloom, type Genome, type Ring } from '../lib/bloom'

const LONG = 22, WIDE = 18
/** A curved petal lying along +y, cupped towards the viewer. */
function petalGeometry(ring: Ring) {
  const length = ring.reach / 50, half = Math.min(length * .46, (Math.PI * length / ring.count) * ring.width)
  const base = new THREE.Color(ring.color), deep = base.clone().multiplyScalar(.5), pale = base.clone().lerp(new THREE.Color('#fff'), .3)
  const positions: number[] = [], colors: number[] = [], index: number[] = []
  for (let i = 0; i <= LONG; i++) for (let j = 0; j <= WIDE; j++) {
    const u = i / LONG, v = j / WIDE * 2 - 1
    let profile = Math.sin(Math.PI * Math.min(1, u ** .85 * .82 + .04)) ** .7
    if (ring.petal === 'narrow') profile *= .62
    if (ring.petal === 'point') profile = Math.sin(Math.PI * u ** .8) * .85
    if (ring.petal === 'sepal') profile *= .45
    const tip = ring.petal === 'notch' ? -Math.max(0, 1 - Math.abs(v) * 1.7) * u ** 8 * .14 * length : ring.petal === 'round' ? -(v * v) * u ** 6 * .14 * length : -(v * v) * u ** 4 * .3 * length
    positions.push(v * half * profile * 1.1, u * length + tip, .2 * length * u * u - .22 * length * u ** 4 + v * v * half * .34 * (1 - u * .4) - Math.exp(-((v * 5) ** 2)) * .018)
    const tint = deep.clone().lerp(base, Math.min(1, u * 1.7)).lerp(pale, Math.max(0, u - .62) * 1.3)
    if (Math.abs(v) < .1) tint.multiplyScalar(.9)
    colors.push(tint.r, tint.g, tint.b)
    if (i < LONG && j < WIDE) { const a = i * (WIDE + 1) + j, b = a + WIDE + 1; index.push(a, a + 1, b, b, a + 1, b + 1) }
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  geometry.setIndex(index); geometry.computeVertexNormals()
  return geometry
}
const spin = new THREE.Quaternion(), lean = new THREE.Quaternion(), matrix = new THREE.Matrix4(), place = new THREE.Vector3(), size = new THREE.Vector3()
const Z = new THREE.Vector3(0, 0, 1), X = new THREE.Vector3(1, 0, 0)
const ease = (t: number) => { const x = Math.min(1, Math.max(0, t)); return 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2 }

function Petals({ ring, order, total, openness }: { ring: Ring; order: number; total: number; openness: React.RefObject<number> }) {
  const mesh = useRef<THREE.InstancedMesh>(null)
  const geometry = useMemo(() => petalGeometry(ring), [ring])
  useEffect(() => () => geometry.dispose(), [geometry])
  useFrame(({ clock }) => {
    if (!mesh.current) return
    const t = clock.elapsedTime, depth = order / Math.max(1, total)
    for (let i = 0; i < ring.count; i++) {
      const open = ease(openness.current * 1.9 - depth * .7 - (i % 3) * .06)
      const tilt = THREE.MathUtils.lerp(1.42, .1 + depth * .62, open) + Math.sin(t * 1.1 + i * 1.7 + order) * .028
      spin.setFromAxisAngle(Z, -(ring.turn * Math.PI / 180 + i * Math.PI * 2 / ring.count))
      lean.setFromAxisAngle(X, tilt)
      size.setScalar(.12 + .88 * open)
      mesh.current.setMatrixAt(i, matrix.compose(place.set(0, 0, order * .075), spin.multiply(lean), size))
    }
    mesh.current.instanceMatrix.needsUpdate = true
  })
  return <instancedMesh ref={mesh} args={[geometry, undefined, ring.count]} castShadow receiveShadow frustumCulled={false}><meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={.62}/></instancedMesh>
}

function Heart({ classes, lift }: { classes: number; lift: number }) {
  const seeds = Array.from({ length: Math.max(3, Math.min(classes, 24)) }, (_, k) => { const n = Math.max(3, Math.min(classes, 24)), a = k * 2.39996, r = .2 * Math.sqrt((k + .5) / n); return [Math.cos(a) * r, Math.sin(a) * r, Math.sqrt(Math.max(0, .075 - r * r)) + .02] as const })
  return <group position={[0, 0, lift]}><mesh castShadow><sphereGeometry args={[.27, 24, 16]}/><meshStandardMaterial color="#0f4a35" roughness={.7}/></mesh>
    {seeds.map((p, i) => <mesh key={i} position={[p[0], p[1], p[2]]}><sphereGeometry args={[classes > 9 ? .035 : .055, 12, 10]}/><meshStandardMaterial color="#ffdf5a" roughness={.4}/></mesh>)}</group>
}

function Flower({ genome, position, scale, delay, still, phase }: { genome: Genome; position: [number, number, number]; scale: number; delay: number; still: boolean; phase: number }) {
  const recipe = useMemo(() => bloom(genome), [genome])
  const head = useRef<THREE.Group>(null), openness = useRef(still ? 1 : 0), age = useRef(0)
  const stem = useMemo(() => new THREE.TubeGeometry(new THREE.CatmullRomCurve3([new THREE.Vector3(0, 0, -.12), new THREE.Vector3(.12, -1.3, -.5), new THREE.Vector3(-.15, -3, -.5), new THREE.Vector3(.1, -6, -.6)]), 40, .055, 8), [])
  useEffect(() => { openness.current = still ? 1 : 0; age.current = 0 }, [genome, still])
  useFrame(({ clock, pointer }, delta) => {
    age.current += Math.min(delta, .5)
    if (!still) openness.current = Math.min(1, Math.max(0, (age.current - delay) / 1.9))
    if (!head.current) return
    const t = clock.elapsedTime + phase
    head.current.rotation.set(THREE.MathUtils.lerp(head.current.rotation.x, -.42 + Math.cos(t * .6) * .07 - pointer.y * .28, .06), THREE.MathUtils.lerp(head.current.rotation.y, Math.sin(t * .5) * .16 + pointer.x * .42, .06), Math.sin(t * .22) * .22)
  })
  return <group position={position} scale={scale}>
    <mesh geometry={stem} castShadow><meshStandardMaterial color="#1f8a5b" roughness={.7}/></mesh>
    <group ref={head} rotation={[-.42, 0, 0]}>{recipe.rings.map((ring, i) => <Petals key={i} ring={ring} order={i} total={recipe.rings.length} openness={openness}/>)}<Heart classes={recipe.classes} lift={recipe.rings.length * .075 + .05}/></group>
  </group>
}

const spots: [number, number, number, number][] = [[0, .15, 0, 1], [-2, -1.45, -1.6, .55], [2.2, -1.2, -1.3, .6], [1.75, 1.75, -2.4, .5], [-1.95, 1.5, -2.6, .46]]
function Bed({ genomes, active, still, evolve, aside }: { genomes: Genome[]; active: boolean; still: boolean; evolve?: boolean; aside?: boolean }) {
  const invalidate = useThree(state => state.invalidate), full = useThree(state => state.viewport.width)
  // Beside a headline the canvas spans the whole hero, so no petal is cut off, and the bed sits right of the text.
  const beside = useThree(state => state.size.width) > 640 && aside, width = beside ? full * .54 : full
  const [turn, setTurn] = useState(0)
  useEffect(() => { invalidate(); if (!active) return; const timer = window.setInterval(() => invalidate(), 33); return () => window.clearInterval(timer) }, [active, invalidate, genomes])
  useEffect(() => { if (!evolve || !active) return; const timer = window.setInterval(() => setTurn(value => value + 1), 6500); return () => window.clearInterval(timer) }, [evolve, active])
  const shown = genomes.slice(0, spots.length), fit = Math.min(1, width / 4.6)
  return <group scale={fit} position={[beside ? full * .21 : 0, 0, 0]}>{shown.map((_, i) => { const [x, y, z, s] = spots[i], genome = i ? shown[i] : genomes[turn % genomes.length]; return <Flower key={i ? i : `main-${turn}`} genome={genome} position={[x, y, z]} scale={s} delay={i ? .25 + i * .16 : 0} still={still} phase={i * 2.1}/> })}</group>
}

export default function Scene(props: { genomes: Genome[]; active: boolean; still: boolean; evolve?: boolean; aside?: boolean }) {
  return <Canvas shadows flat dpr={[1, 1.5]} frameloop="demand" camera={{ position: [0, 0, 6.4], fov: 42 }} gl={{ alpha: true, antialias: true, powerPreference: 'low-power' }}>
    <hemisphereLight args={['#ffffff', '#7d8f86', 1.75]}/>
    <directionalLight position={[-3, 5, 6]} intensity={1.9} castShadow shadow-mapSize={[1024, 1024]} shadow-bias={-.002} shadow-normalBias={.03}/>
    <directionalLight position={[4, -1, 2]} intensity={.35} color="#ffc9e6"/>
    <Bed {...props}/>
  </Canvas>
}
