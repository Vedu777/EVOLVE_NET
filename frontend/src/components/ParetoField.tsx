import { useEffect, useMemo, useRef, useState } from 'react'
import type { Genome } from '../lib/topology'
import { LayerStackGlyph } from './LayerStack'

export type FieldPoint = { key: string; name: string; x: number; y: number; algorithm: string; genome?: Genome }
/** Round steps in the unit people read (KB, ms), not in raw bytes or seconds. */
function ticks(low: number, high: number, unit: number) {
  low /= unit; high /= unit
  const raw = (high - low) / 5 || 1, power = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(n => n * power).find(n => n >= raw)!
  const start = Math.ceil(low / step - 1e-9) * step
  return Array.from({ length: 8 }, (_, i) => start + i * step).filter(n => n <= high + step * 1e-6).map(n => n * unit)
}
/** A scatter chart whose marks are the designs themselves. */
export function ParetoField({ points, xLabel, yLabel, formatX, formatY, unitX = 1, unitY = 1, selected, onSelect }: { unitX?: number; unitY?: number; points: FieldPoint[]; xLabel: string; yLabel: string; formatX: (n: number) => string; formatY: (n: number) => string; selected?: string; onSelect: (key: string) => void }) {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0), [near, setNear] = useState<string>()
  useEffect(() => { const watch = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width)); watch.observe(box.current!); return () => watch.disconnect() }, [])
  const height = width < 600 ? 380 : 500, left = 74, right = 40, top = 44, bottom = 58
  const { sx, sy, tx, ty } = useMemo(() => {
    const span = (values: number[]) => { const low = Math.min(...values), high = Math.max(...values), pad = (high - low || Math.abs(high) || 1) * .12; return [low - pad, high + pad] }
    const [x0, x1] = span(points.map(p => p.x)), [y0, y1] = span(points.map(p => p.y))
    return { sx: (n: number) => left + (n - x0) / (x1 - x0) * (width - left - right), sy: (n: number) => height - bottom - (n - y0) / (y1 - y0) * (height - top - bottom), tx: ticks(x0, x1, unitX), ty: ticks(y0, y1, unitY) }
  }, [points, width, height, unitX, unitY])
  const focus = points.find(p => p.key === near), networks = points.length <= 80
  return <div className="field" ref={box}>{width > 0 && <svg width={width} height={height} role="group" aria-label={`${yLabel} against ${xLabel}`}>
    {ty.map(n => <g key={n} className="tick"><line x1={left} x2={width - 12} y1={sy(n)} y2={sy(n)}/><text x={left - 12} y={sy(n) + 4} textAnchor="end">{formatY(n)}</text></g>)}
    {tx.filter((_, i) => width > 600 || i % 2 === 0).map(n => <g key={n} className="tick"><line x1={sx(n)} x2={sx(n)} y1={top - 20} y2={height - bottom}/><text x={sx(n)} y={height - bottom + 22} textAnchor="middle">{formatX(n)}</text></g>)}
    <text className="axis" x={(left + width) / 2} y={height - 8} textAnchor="middle">{xLabel}</text><text className="axis" x={8} y={16}>{yLabel}</text>
    {points.map((p, i) => <g key={p.key} transform={`translate(${sx(p.x)} ${sy(p.y)})`}><g className={p.key === selected ? 'mark chosen' : 'mark'} style={{ '--i': Math.min(i, 30) } as React.CSSProperties} tabIndex={0} role="button" aria-label={`${p.name}: ${yLabel} ${formatY(p.y)}, ${xLabel} ${formatX(p.x)}`}
      onPointerEnter={() => setNear(p.key)} onPointerLeave={() => setNear(undefined)} onFocus={() => setNear(p.key)} onBlur={() => setNear(undefined)} onClick={() => onSelect(p.key)} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(p.key) } }}>
      <circle className="halo" r={27}/>{networks ? <g transform="scale(.23)"><LayerStackGlyph genome={p.genome}/></g> : <circle r={6} fill="var(--accent)"/>}</g></g>)}
  </svg>}
    {focus && <div className="fieldTip" style={{ left: Math.min(Math.max(sx(focus.x), 120), width - 120), top: sy(focus.y) }}><b>{formatY(focus.y)}</b> {yLabel.toLowerCase()}<br/><b>{formatX(focus.x)}</b> {xLabel.toLowerCase()}<br/><small>{focus.algorithm.replaceAll('_', ' ')} · {focus.name.slice(0, 8)}</small></div>}
  </div>
}
