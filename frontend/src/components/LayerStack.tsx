import React, { createContext, lazy, memo, Suspense, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { planes, type Genome } from '../lib/topology'
import type { Architecture } from '../types'

/** The best recorded design of each run, by experiment id. */
export const Designs = createContext<Map<string, Architecture>>(new Map())
export const useDesign = (experimentId: string | undefined) => useContext(Designs).get(experimentId || '')

/** Isometric layer stack, in input-to-output order from left to right. */
export const LayerStackGlyph = memo(function LayerStackGlyph({ genome, lit }: { genome: Genome | undefined; lit?: number }) {
  const layers = useMemo(() => planes(genome), [genome])
  if(!layers.length)return <path d="M-42 0H42" stroke="currentColor" strokeWidth="6" strokeDasharray="12 8"/>
  const gap = Math.min(34,128/Math.max(1,layers.length-1))
  return <g className={lit===undefined?'stack':'stack picking'}>
    {layers.map(({size,color,index})=><g key={index} transform={`translate(${(index-(layers.length-1)/2)*gap} 0) skewY(-24) scale(${size})`}>
      <g className={lit===index?'sheetLayer lit':'sheetLayer'} style={{'--i':Math.min(index,10)} as React.CSSProperties}>
        <rect x="-28" y="-55" width="56" height="110" rx="3" fill="#091629" stroke={color} strokeWidth="4"/>
        <path d="M-26 -53H26V53H-26Z" fill={color} opacity=".28"/>
        <path d="M-14 -55V55M0 -55V55M14 -55V55M-28 -28H28M-28 0H28M-28 28H28" stroke={color} strokeWidth="2" opacity=".65"/>
        <path d="M-27 -55V55" stroke={color} strokeWidth="6"/>
      </g>
    </g>)}
  </g>
})

export function LayerStack({ genome, size = 64, lit, label }: { genome: Genome | undefined; size?: number | string; lit?: number; label?: string }) {
  return <svg className="layerStack" viewBox="-102 -102 204 204" width={size} height={size} role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : true}><LayerStackGlyph genome={genome} lit={lit}/></svg>
}

const Scene = lazy(() => import('./Scene'))
class Fallback extends React.Component<{ instead: React.ReactNode; children: React.ReactNode }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? this.props.instead : this.props.children }
}

/** Layered 3D network. Drawing pauses when off screen or in a hidden tab, because training may be using the GPU. */
export function NetworkScene({ genomes, evolve, aside }: { genomes: Genome[]; evolve?: boolean; aside?: boolean }) {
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
  const flat = <div className="networkFlat"><LayerStack genome={genomes[0]} size="100%"/></div>
  return <div className="networkScene" ref={ref} aria-hidden="true"><Fallback instead={flat}><Suspense fallback={flat}>{loaded && <Scene genomes={genomes} active={visible && !reduced} still={!!reduced} evolve={evolve && !reduced} aside={aside}/>}</Suspense></Fallback></div>
}
