import { describe, expect, it } from 'vitest'
import { describeResult, confusionFacts } from './summary'
import { qualityBadges, rankedBadges } from './quality'
import { fieldHelp } from './fieldHelp'
import { applyPreset, applySampleStart, matchPreset, presets } from './presets'
import { estimateDuration, formWarnings, splitCounts } from './estimate'
import { describeGenome } from './genomeLabels'
import { formatBytes, formatDuration, formatLatency, marginOfError } from './format'
import builderSource from '../components/NewExperiment.tsx?raw'
import appSource from '../App.tsx?raw'
import { chartHelp } from './chartHelp'
import matrixSource from '../components/ConfusionMatrix.tsx?raw'
import wrongSource from '../components/WrongPredictions.tsx?raw'
import reportSource from '../components/ModelReport.tsx?raw'
import groupSource from '../components/GroupView.tsx?raw'
import extrasSource from '../components/RunExtras.tsx?raw'
import liveSource from '../components/LiveProgress.tsx?raw'
import compareSource from '../components/Compare.tsx?raw'
import evidenceSource from '../components/Evidence.tsx?raw'

const experiment = (test: Record<string, any> | null, config: Record<string, any> = {}, extra: Record<string, any> = {}) => ({
  config: { evaluation_budget: 20, epochs: 3, max_batches: null, phase4_calibration: true, ...config },
  result: { dataset: { classes: ['Earthquake', 'Fire', 'Flood', 'Normal'], num_classes: 4 }, final_test_metrics: test, ...extra },
})
const real = { accuracy: 0.598, sample_count: 500, parameter_count: 12740, model_size_bytes: 51752, latency_median_seconds: 0.00056, device: 'cuda', gpu_model: 'NVIDIA GeForce RTX 5050 Laptop GPU' }
const ids = (value: ReturnType<typeof qualityBadges>) => value.map(badge => badge.id)

describe('format', () => {
  it('uses human units', () => {
    expect(formatBytes(51752)).toBe('51 KB')
    expect(formatBytes(100)).toBe('100 bytes')
    expect(formatLatency(0.00056)).toBe('0.56 ms')
    expect(formatDuration(30)).toBe('under a minute')
    expect(formatDuration(600)).toBe('about 10 min')
    expect(formatDuration(7200)).toBe('about 2.0 hours')
  })
  it('computes a binomial margin of error', () => {
    expect(marginOfError(0.598, 500)).toBeCloseTo(0.043, 3)
    expect(marginOfError(0.5, 0)).toBeNull()
  })
})

describe('describeResult', () => {
  it('states accuracy, chance level, margin, size and speed', () => {
    const description = describeResult(experiment(real))!
    expect(description.headline).toBe('Best model: 59.8% correct on 500 unseen images (random guessing would be 25%).')
    expect(description.points.join(' ')).toContain('modestly above random guessing')
    expect(description.points.join(' ')).toContain('59.8% ± 4.3%')
    expect(description.points.join(' ')).toContain('51 KB with 12,740 parameters')
    expect(description.points.join(' ')).toContain('RTX 5050')
  })
  it('omits confusion sentences without a matrix and adds them with one', () => {
    expect(describeResult(experiment(real))!.points.join(' ')).not.toContain('weakest')
    const matrix = { labels: ['a', 'b'], matrix: [[9, 1], [6, 4]] }
    expect(describeResult(experiment({ ...real, confusion_matrix: matrix }))!.points.join(' ')).toContain('b labeled as a (6 times)')
    expect(confusionFacts(matrix)!.weakest).toEqual({ label: 'b', recall: 0.4 })
  })
  it('handles many classes, missing latency and unknown sample count', () => {
    const many = describeResult({ config: {}, result: { dataset: { num_classes: 10 }, final_test_metrics: { accuracy: 0.11, sample_count: 100 } } })!
    expect(many.headline).toContain('random guessing would be 10%')
    expect(many.points.join(' ')).toContain('close to random guessing')
    expect(many.points.join(' ')).not.toContain('classifies one image')
    const unknown = describeResult(experiment({ accuracy: 0.9, sample_count: 0 }))!
    expect(unknown.caveats.join(' ')).toContain('not recorded')
  })
  it('returns nothing for a run without test results', () => {
    expect(describeResult(experiment(null))).toBeNull()
    expect(describeResult({ config: {}, result: null })).toBeNull()
  })
})

describe('qualityBadges', () => {
  it('always marks a single seed and stays quiet for a sound run', () => {
    expect(ids(qualityBadges(experiment(real)))).toEqual(['single-seed'])
  })
  it.each([
    ['demo', { evaluation_budget: 4 }],
    ['one-epoch', { epochs: 1 }],
    ['capped', { max_batches: 10 }],
    ['uncalibrated', { phase4_calibration: false }],
    ['controller', { adaptive_search: true }],
  ])('flags %s', (id, config) => expect(ids(qualityBadges(experiment(real, config)))).toContain(id))
  it('flags small test sets, failures and duplicates', () => {
    expect(ids(qualityBadges(experiment({ accuracy: 0.6, sample_count: 50 })))).toContain('small-test')
    expect(ids(qualityBadges(experiment(real, {}, { evaluations: [{ status: 'failed' }, { status: 'completed' }] })))).toContain('failures')
    expect(ids(qualityBadges(experiment(real, {}, { evaluations: [{ status: 'failed' }, ...Array(3).fill({ status: 'completed' })] })))).not.toContain('failures')
    expect(ids(qualityBadges(experiment(real, {}, { dataset: { exact_duplicate_removals: [{}] } })))).toContain('duplicates')
  })
  it('ranks warnings first', () => {
    expect(rankedBadges(experiment(real, { evaluation_budget: 4 }))[0].id).toBe('demo')
  })
})

describe('field help', () => {
  it('covers every hint used in the builder', () => {
    const used = [...builderSource.matchAll(/<Hint id="(\w+)"/g)].map(match => match[1])
    expect(used.length).toBeGreaterThan(0)
    expect(used.filter(id => !(id in fieldHelp))).toEqual([])
    expect(Object.keys(fieldHelp).filter(id => !used.includes(id))).toEqual([])
  })
})

const form = { name: 'x', dataset_id: 'd', device: 'auto', algorithm: 'random_search', objectives: ['accuracy'], evaluation_budget: 4, population_size: 2, generations: 2, epochs: 1, batch_size: 16, max_batches: null, input_height: 64, input_width: 64, validation_fraction: .15, test_fraction: .15, phase4_robustness: false, phase4_calibration: false, adaptive_search: false, use_meta_controller: false }

describe('presets', () => {
  it('trains the sample run on every image for longer than a plain quick test', () => {
    const form = applySampleStart({ max_batches: 20 } as Record<string, any>, 'd1')
    expect(form).toMatchObject({ dataset_id: 'd1', epochs: 15, max_batches: null, input_height: 32, evaluation_budget: presets.quick.values.evaluation_budget })
  })
  it('changes only the fields it owns and can be recognised', () => {
    const applied = applyPreset(form, 'balanced')
    expect(applied.form.dataset_id).toBe('d')
    expect(applied.form.device).toBe('auto')
    expect(applied.form.evaluation_budget).toBe(20)
    expect(applied.changed).toBeGreaterThan(0)
    expect(matchPreset(applied.form)).toBe('balanced')
    expect(matchPreset({ ...applied.form, epochs: 4 })).toBe('custom')
    expect(applyPreset(applied.form, 'balanced').changed).toBe(0)
  })
  it('keeps every preset inside the API limits', () => {
    for (const preset of Object.values(presets)) expect(preset.values.population_size).toBeLessThanOrEqual(preset.values.evaluation_budget)
  })
})

describe('estimate', () => {
  const metadata = { num_samples: 1000 }
  it('derives split sizes', () => {
    expect(splitCounts(form, metadata)).toEqual({ train: 700, validation: 150, test: 150 })
    expect(splitCounts(form, { partitioned: true, partition_counts: { Train: 80, Val: 10, Test: 10 } })).toEqual({ train: 80, validation: 10, test: 10 })
    expect(splitCounts(form, undefined)).toBeNull()
  })
  it('uses measured history when present', () => {
    const rate = 1 / (1000 * 64 * 64)
    const estimate = estimateDuration(form, metadata, { seconds_per_pixel_image_epoch: rate, based_on_runs: 3, scope: 'dataset' }, true)!
    expect(estimate.seconds).toBeCloseTo(4 * (0.85 + 2), 5)
    expect(estimate.text).toContain('based on 3 earlier runs')
  })
  it('labels a guess without history and honors the batch cap', () => {
    const full = estimateDuration({ ...form, epochs: 10 }, { num_samples: 100000 }, null, true)!
    const capped = estimateDuration({ ...form, epochs: 10, max_batches: 2 }, { num_samples: 100000 }, null, true)!
    expect(full.text).toContain('rough guess')
    expect(capped.seconds).toBeLessThan(full.seconds)
    expect(estimateDuration(form, { num_samples: 100000 }, null, false)!.seconds).toBeGreaterThan(estimateDuration(form, { num_samples: 100000 }, null, true)!.seconds)
  })
  it('warns about settings that mean little', () => {
    const warnings = formWarnings({ ...form, objectives: ['memory'], population_size: 9 }, metadata).join(' ')
    expect(warnings).toContain('only a demo')
    expect(warnings).toContain('1 epoch')
    expect(warnings).toContain('150 test images')
    expect(warnings).toContain('CUDA')
    expect(warnings).toContain('Population size')
    expect(formWarnings({ ...form, evaluation_budget: 20, epochs: 3 }, { num_samples: 10000 })).toEqual([])
  })
})

describe('describeGenome', () => {
  it('labels layers and tracks shapes like the backend rules', () => {
    const layers = describeGenome({ input_shape: [3, 64, 64], num_classes: 4, layers: [
      { type: 'residual', out_channels: 32, kernel_size: 3, stride: 1 },
      { type: 'conv', out_channels: 16, kernel_size: 3, padding: 0 },
      { type: 'max_pool', kernel_size: 2 },
      { type: 'flatten' },
      { type: 'linear', out_features: 64 },
      { type: 'classifier', out_features: 4 },
    ] })
    expect(layers.map(layer => layer.shape)).toEqual(['32 × 64 × 64', '16 × 62 × 62', '16 × 31 × 31', '15376', '64', '4'])
    expect(layers[0].label).toBe('Residual 3×3 · 32 ch')
    expect(layers[5].label).toBe('Classifier → 4 classes')
  })
  it('tolerates a genome without layers or input shape', () => {
    expect(describeGenome({})).toEqual([])
    expect(describeGenome({ layers: [{ type: 'relu' }] })[0].shape).toBe('')
  })
})

describe('chart help', () => {
  it('gives every result graph its own explanation', () => {
    const used = [...(appSource + matrixSource + wrongSource + reportSource + groupSource + extrasSource + liveSource + compareSource + evidenceSource).matchAll(/<ChartHint id="(\w+)"/g)].map(match => match[1])
    expect([...new Set(used)].sort()).toEqual(Object.keys(chartHelp).sort())
    const charts = (appSource.match(/<ResponsiveContainer|<ResponsiveScatter /g) || []).length - 1 // ResponsiveScatter has its own container
    const chartPanels = appSource.split('<section className="panel chart-panel">').filter(part=>part.includes('<ResponsiveContainer')||part.includes('<ResponsiveScatter '))
    expect(appSource.match(/<ChartHint id="(?:tradeoffs|training|evolution|pareto|strategies)"/g)?.length).toBeGreaterThanOrEqual(charts)
    expect(chartPanels.length).toBeGreaterThan(0)
  })
})
