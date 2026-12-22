import { rankedBadges } from '../lib/quality'
import type { ResultExperiment } from '../types'

export function BadgeChips({ experiment, limit }: { experiment: ResultExperiment; limit?: number }) {
  const badges = rankedBadges(experiment)
  return <div className="field-tags quality-badges">{badges.slice(0, limit ?? badges.length).map(badge => <span key={badge.id} className={badge.severity} title={badge.explanation}>{badge.label}</span>)}</div>
}

export function BadgePanel({ experiment }: { experiment: ResultExperiment }) {
  const badges = rankedBadges(experiment)
  return <><BadgeChips experiment={experiment} /><details className="help-details"><summary>What do these labels mean?</summary>{badges.map(badge => <p key={badge.id}><b>{badge.label}:</b> {badge.explanation}</p>)}</details></>
}
