import React, { createContext, lazy, memo, Suspense, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { bloom, petalPaths, type Genome } from '../lib/bloom'
import type { Architecture } from '../types'

/** The best recorded design of each run, by experiment id. */
export const Designs = createContext<Map<string, Architecture>>(new Map())
export const useDesign = (experimentId: string | undefined) => useContext(Designs).get(experimentId || '')

/** The flower itself, for use inside an svg. */
export const BloomGlyph = memo(function BloomGlyph({ genome, lit }: { genome: Genome | undefined; lit?: number }) {
  const { rings, classes } = useMemo(() => bloom(genome), [genome])
  return <g className={lit === undefined ? 'bloomRings' : 'bloomRings picking'}>
    {rings.map((ring, i) => {
      const [path, half] = petalPaths(ring), angles = Array.from({ length: ring.count }, (_, k) => ring.turn + k * 360 / ring.count)
      return <g key={i} className={ring.layer === lit ? 'ring lit' : 'ring'} style={{ '--i': i } as React.CSSProperties}>
        {angles.map(angle => <g key={angle} transform={`rotate(${angle})`}><path d={path} fill={ring.color}/><path d={half} className="shade"/>
          {ring.dots > 0 && ring.petal !== 'sepal' && <circle cy={-ring.reach * .78} r={1 + ring.dots * .7} className="freckle"/>}</g>)}
      </g>
    })}
    <circle r={rings.length ? 13 : 30} className="heart"/>
    {Array.from({ length: Math.min(classes, 24) }, (_, k) => { const a = k * 2.39996, r = 10 * Math.sqrt((k + .5) / Math.min(classes, 24)); return <circle key={k} cx={Math.cos(a) * r} cy={Math.sin(a) * r} r={classes > 9 ? 1.3 : 2.1} className="seed"/> })}
  </g>
})

export function Bloom({ genome, size = 64, lit, label }: { genome: Genome | undefined; size?: number | string; lit?: number; label?: string }) {
  return <svg className="bloom" viewBox="-102 -102 204 204" width={size} height={size} role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : true}><BloomGlyph genome={genome} lit={lit}/></svg>
}

const Scene = lazy(() => import('./Scene'))
class Fallback extends React.Component<{ instead: React.ReactNode; children: React.ReactNode }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? this.props.instead : this.props.children }
}

/** 3D flowers. Drawing pauses when off screen or in a hidden tab, because training may be using the GPU. */
export function Garden({ genomes, evolve, aside }: { genomes: Genome[]; evolve?: boolean; aside?: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(false), [loaded, load] = useState(false)
  const reduced = useReducedMotion()
  useEffect(() => {
    let onscreen = false
    const update = () => { setVisible(onscreen && !document.hidden); if (onscreen) load(true) }
    const observer = new IntersectionObserver(([entry]) => { onscreen = entry.isIntersecting; update() })
    observer.observe(ref.current!)
    document.addEventListener('visibilitychange', update)
    return () => { observer.disconnect(); document.removeEventListener('visibilitychange', update) }
  }, [])
  const flat = <div className="gardenFlat"><Bloom genome={genomes[0]} size="100%"/></div>
  return <div className="garden" ref={ref} aria-hidden="true"><Fallback instead={flat}><Suspense fallback={null}>{loaded && <Scene genomes={genomes} active={visible && !reduced} still={!!reduced} evolve={evolve && !reduced} aside={aside}/>}</Suspense></Fallback></div>
}
