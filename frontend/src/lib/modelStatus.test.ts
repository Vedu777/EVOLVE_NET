import { describe, expect, it } from 'vitest'
import { confusionFacts } from './summary'
import { controllerStatus, referenceStatus, targetStatus } from './modelStatus'

const ids = (badges: { id: string }[]) => badges.map(badge => badge.id)
const controller = (classified: number, accuracy: number, regret: number) => ({
  status: 'ok', heldout: { problem_count: 1 },
  leave_one_group_out: { classified_count: classified, accuracy, baseline_accuracy: { random_search: 0.25 }, mean_regret: { controller: regret, random_search: 0.01 } },
})

describe('model status badges', () => {
  it('flags a controller that is small or no better than a fixed strategy', () => {
    expect(ids(controllerStatus(controller(4, 0, 0.03)))).toEqual(['few', 'not-better'])
    expect(ids(controllerStatus(controller(40, 0.8, 0.001)))).toEqual([])
    expect(ids(controllerStatus(controller(40, 0.8, 0.001), true))).toEqual(['stale'])
  })
  it('grades surrogate targets', () => {
    const row = (r2: number, heldout_count: number, spearman = 0.9) => ({ status: 'trained', recorded: { r2 }, heldout_count, ranking: { spearman } })
    expect(ids(targetStatus(row(-2.7, 14)))).toEqual(['weak'])
    expect(ids(targetStatus(row(0.8, 50)))).toEqual(['small'])
    expect(ids(targetStatus(row(0.88, 484, 0.25)))).toEqual(['ordering'])
    expect(ids(targetStatus(row(0.9, 484)))).toEqual([])
    expect(ids(targetStatus({ status: 'insufficient_actual_data' }))).toEqual(['untrained'])
  })
  it('flags a small or unreproduced reference test', () => {
    expect(ids(referenceStatus({ status: 'could_not_reproduce', replayed: { sample_count: 100 } }))).toEqual(['small-test', 'mismatch'])
    expect(ids(referenceStatus({ status: 'reproduced', replayed: { sample_count: 500 } }))).toEqual([])
  })
  it('reads matrices with any label list, such as strategies', () => {
    expect(confusionFacts({ labels: ['random search', 'genetic algorithm'], matrix: [[0, 2], [0, 1]] })?.mistake).toEqual({ actual: 'random search', predicted: 'genetic algorithm', count: 2 })
  })
})
