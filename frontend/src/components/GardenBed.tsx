import type { Genome } from '../lib/bloom'
import { percent } from '../lib/format'
import { Bloom } from './Bloom'

export type Plant = { score: number | null; label: string; genome?: Genome; best?: boolean }

/** A bar chart that grows: stem height is the measured score, the flower is the design. */
export function GardenBed({ plants, waiting = 0, growing, onPick, picked }: { plants: Plant[]; waiting?: number; growing?: string; onPick?: (index: number) => void; picked?: number }) {
  const seeds = Math.min(waiting, Math.max(0, 40 - plants.length))
  return <div className="bedWrap"><div className="bedScale" aria-hidden="true">{[100, 75, 50, 25, 0].map(n => <span key={n}>{n}%</span>)}</div>
    <div className="bed" role="group" aria-label="Validation accuracy of each candidate">
      {plants.map((plant, i) => { const Tag = onPick ? 'button' : 'div'; return <Tag key={i} {...(onPick ? { type: 'button' as const, onClick: () => onPick(i), 'aria-pressed': picked === i } : {})} className={plant.best ? 'plant best' : 'plant'} style={{ '--h': plant.score ?? 0, '--i': Math.min(i, 24) } as React.CSSProperties} aria-label={`${plant.label}: ${plant.score == null ? 'no score' : percent(plant.score)}${plant.best ? ', selected model' : ''}`}>
        <span className="plantBody"><b>{plant.score == null ? 'n/a' : percent(plant.score, 0)}</b>{plant.genome ? <Bloom genome={plant.genome} size={plants.length > 14 ? 50 : 76}/> : <i className="bead"/>}<i className="stalk"/></span><small>{plant.label.replace('Candidate ', '')}</small></Tag> })}
      {growing && <div className="plant sprouting"><span className="plantBody"><i className="sprout"/></span><small>{growing}</small></div>}
      {Array.from({ length: seeds }, (_, i) => <div className="plant" key={`seed-${i}`}><span className="plantBody"><i className="grain"/></span><small>·</small></div>)}
    </div></div>
}
