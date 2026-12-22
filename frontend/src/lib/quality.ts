import type { ResultExperiment } from '../types'
import { isNumber, marginOfError, percent } from './format'

export type Badge = { id: string; label: string; severity: 'info' | 'warn'; explanation: string }

export const MIN_BUDGET = 10
export const MIN_TEST_IMAGES = 200
export const MAX_FAILED_SHARE = 0.25

export function qualityBadges(experiment: ResultExperiment): Badge[] {
  const config = experiment.config || {}
  const result = (experiment.result as any) || {}
  const badges: Badge[] = []
  const add = (id: string, severity: Badge['severity'], label: string, explanation: string) => badges.push({ id, severity, label, explanation })

  const budget = Number(config.evaluation_budget)
  if (budget > 0 && budget < MIN_BUDGET) add('demo', 'warn', `Demo run: only ${budget} candidates`, 'Very few designs were tried, so a much better one may exist.')
  if (Number(config.epochs) === 1) add('one-epoch', 'warn', '1 epoch: noisy scores', 'Each design was trained on the data only once, so its score can change a lot between runs.')
  if (config.max_batches != null) add('capped', 'warn', 'Training capped (smoke test)', 'Only part of the data was used to train each design.')
  add('single-seed', 'info', 'Single seed', 'One run cannot show whether one search strategy is better than another.')

  const test = result.final_test_metrics
  if (test && isNumber(test.accuracy) && test.sample_count > 0 && test.sample_count < MIN_TEST_IMAGES) {
    add('small-test', 'warn', `Small test set: ±${percent(marginOfError(test.accuracy, test.sample_count)!, 0)}`, `Only ${test.sample_count} test images, so the accuracy figure is uncertain.`)
  }
  const evaluations: any[] = result.evaluations || []
  const failed = evaluations.filter(item => item.status === 'failed' || item.status === 'invalid').length
  if (evaluations.length && failed / evaluations.length > MAX_FAILED_SHARE) add('failures', 'warn', 'Many candidates failed', `${failed} of ${evaluations.length} candidate designs did not finish.`)

  if (!config.phase4_calibration) add('uncalibrated', 'info', 'Confidence not calibrated', 'The model’s percentage scores are not checked against how often it is right.')
  if (config.adaptive_search || config.use_meta_controller) add('controller', 'warn', 'Controller: weak evidence', 'The strategy controller has not shown a benefit on held-out problems.')

  const dataset = result.dataset || {}
  const duplicates = dataset.exact_duplicate_group_count || dataset.exact_duplicate_removals?.length || 0
  if (duplicates > 0) add('duplicates', 'info', 'Duplicate images found', `The dataset had exact duplicate images (${duplicates}).`)
  return badges
}

/** Warnings first, so short lists show the most important ones. */
export const rankedBadges = (experiment: ResultExperiment) => [...qualityBadges(experiment)].sort((a, b) => Number(b.severity === 'warn') - Number(a.severity === 'warn'))
