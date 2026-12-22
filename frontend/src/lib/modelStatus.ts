import { isNumber } from './format'

export type Status = { id: string; label: string; warning: boolean }

const warn = (id: string, label: string): Status => ({ id, label, warning: true })
const note = (id: string, label: string): Status => ({ id, label, warning: false })
const stale = (isStale?: boolean) => isStale ? [warn('stale', 'Report out of date')] : []

export function controllerStatus(data: any, isStale?: boolean): Status[] {
  const badges = stale(isStale)
  if (data?.status !== 'ok') return badges
  const all = data.leave_one_group_out
  const count = all ? all.classified_count : data.heldout?.problem_count
  if (!isNumber(count) || count < 5) badges.push(warn('few', 'Too few held-out examples'))
  const accuracy = all?.accuracy
  const baseline = all?.baseline_accuracy?.random_search
  const regret = all ? all.mean_regret?.controller : data.heldout?.mean_regret
  const fixed = all ? all.mean_regret?.random_search : data.heldout?.fixed_strategy_regret?.random_search
  if ((isNumber(regret) && isNumber(fixed) && regret >= fixed) || (isNumber(accuracy) && isNumber(baseline) && accuracy <= baseline)) badges.push(warn('not-better', 'Not better than a fixed strategy'))
  return badges
}

export function targetStatus(row: any): Status[] {
  if (row?.status !== 'trained') return [note('untrained', 'Not trained')]
  const badges: Status[] = []
  const r2 = row.recorded?.r2
  const count = row.heldout_count
  if (!isNumber(count) || count < 5) badges.push(warn('few', 'Too few held-out examples'))
  if (!isNumber(r2) || r2 < 0.5) badges.push(warn('weak', 'Weak predictor'))
  else if (count < 100) badges.push(note('small', 'Promising, small sample'))
  if (isNumber(row.ranking?.spearman) && row.ranking.spearman < 0.5) badges.push(warn('ordering', 'Weak at ordering designs'))
  return badges
}

export function referenceStatus(data: any, isStale?: boolean): Status[] {
  const badges = stale(isStale)
  const count = data?.replayed?.sample_count ?? data?.recorded?.sample_count
  if (isNumber(count) && count < 200) badges.push(warn('small-test', 'Small test set'))
  if (data?.status === 'could_not_reproduce') badges.push(warn('mismatch', 'Could not reproduce'))
  return badges
}
