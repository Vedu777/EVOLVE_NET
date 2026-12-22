import { describe, expect, it } from 'vitest'
import { compareSentence, meanWithSpread } from './comparison'
import { percent } from './format'
import { estimateDuration } from './estimate'

const baseline = { name: 'Plain CNN', model_size_bytes: 1200, test_accuracy: 0.8 }

describe('baseline comparison sentence', () => {
  it('states size and accuracy differences', () => {
    expect(compareSentence({ model_size_bytes: 100, test_accuracy: 0.6 }, baseline, 1000)).toBe('The found model is 12.0× smaller than the Plain CNN, with 20.0 points lower test accuracy.')
  })
  it('stays neutral inside the margin of error or without a test count', () => {
    expect(compareSentence({ model_size_bytes: 1200, test_accuracy: 0.82 }, baseline, 50)).toContain('about the same test accuracy')
    expect(compareSentence({ model_size_bytes: 1200, test_accuracy: 0.99 }, baseline, undefined)).toContain('within the margin of error')
  })
  it('formats mean and spread', () => {
    expect(meanWithSpread({ mean: 0.6, std: 0.02 }, percent)).toBe('60.0% ± 2.0%')
    expect(meanWithSpread({ mean: 0.6, std: null }, percent)).toBe('60.0%')
    expect(meanWithSpread(undefined, percent)).toBe('n/a')
  })
  it('counts seeds, baselines and retraining in the time estimate', () => {
    const form = { evaluation_budget: 4, epochs: 2, batch_size: 16, input_height: 64, input_width: 64, device: 'cpu', validation_fraction: .15, test_fraction: .15 }
    const seconds = (extra: object) => estimateDuration({ ...form, ...extra }, { num_samples: 1000 }, null, false)!.seconds
    expect(seconds({ n_seeds: 3 })).toBeCloseTo(3 * seconds({}))
    expect(seconds({ compare_baseline: true })).toBeGreaterThan(seconds({}))
    expect(seconds({ final_retrain_epochs: 20 })).toBeGreaterThan(seconds({}))
  })
})
