import { describeResult } from '../lib/summary'
import type { Experiment } from '../types'
import { BadgePanel } from './Badges'

export function ResultSummary({ experiment }: { experiment: Experiment }) {
  const description = describeResult(experiment)
  if (!description) return <section className="panel result-summary"><div className="eyebrow">RUN QUALITY</div>{experiment.status === 'completed' && <p className="muted">A plain-language summary is not available for this run.</p>}<BadgePanel experiment={experiment} /></section>
  return <section className="panel result-summary"><div className="eyebrow">IN PLAIN WORDS</div><h2>{description.headline}</h2><ul>{description.points.map(point => <li key={point}>{point}</li>)}</ul><p className="muted">{description.caveats.join(' ')}</p><BadgePanel experiment={experiment} /></section>
}
