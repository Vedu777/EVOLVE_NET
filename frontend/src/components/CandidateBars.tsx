import type { Genome } from '../lib/topology'
import { percent } from '../lib/format'


export type Plant = { score: number | null; label: string; genome?: Genome; best?: boolean }

/** Bar height is measured validation accuracy. */
export function CandidateBars({ plants, waiting = 0, growing, onPick, picked }: { plants: Plant[]; waiting?: number; growing?: string; onPick?: (index: number) => void; picked?: number }) {
  const seeds = Math.min(waiting, Math.max(0, 40 - plants.length))
  return <div className="bedWrap"><div className="bedScale" aria-hidden="true">{[100, 75, 50, 25, 0].map(n => <span key={n}>{n}%</span>)}</div>
    <div className="bed" role="group" aria-label="Validation accuracy of each candidate">
      {plants.map((plant, i) => { const Tag = onPick ? 'button' : 'div'; return <Tag key={i} {...(onPick ? { type: 'button' as const, onClick: () => onPick(i), 'aria-pressed': picked === i } : {})} className={plant.best ? 'plant best' : 'plant'} style={{ '--h': plant.score ?? 0, '--i': Math.min(i, 24) } as React.CSSProperties} aria-label={`${plant.label}: ${plant.score == null ? 'no score' : percent(plant.score)}${plant.best ? ', selected model' : ''}`}>
        <span className="plantBody"><b>{plant.score == null ? 'n/a' : percent(plant.score, 1)}</b><i className="scoreBar"/></span><small>{plant.label.replace('Candidate ', '')}</small></Tag> })}
      {growing && <div className="plant pendingNodeing"><span className="plantBody"><i className="pendingNode"/></span><small>{growing}</small></div>}
      {Array.from({ length: seeds }, (_, i) => <div className="plant" key={`seed-${i}`}><span className="plantBody"><i className="grain"/></span><small>·</small></div>)}
    </div></div>
}
