import { describe, expect, it } from 'vitest'
import { modelSnippet } from './modelSnippet'
import { groupReportHtml, reportHtml } from './reportHtml'

const titles = ['Summary', 'Quality labels and caveats', 'Setup', 'Search history', 'Confusion matrix', 'Scores for each class', 'Baseline comparison', 'Final retrain', 'Calibration', 'Robustness', 'Reproducibility']
const base = { id: 'abc', name: '<script>alert(1)</script>', algorithm: 'random_search', status: 'completed', created_at: '2026-12-23', config: { evaluation_budget: 4, epochs: 2, seed: 7 } }
const full = {
  ...base,
  result: {
    best_architecture_id: 'a', dataset: { name: 'shapes', classes: ['<b>', 'square'], num_classes: 2 },
    evaluations: [{ architecture_id: 'a', metrics: { validation_accuracy: 0.5 } }, { architecture_id: 'b', metrics: { validation_accuracy: 0.4 } }],
    final_test_metrics: { accuracy: 0.75, sample_count: 40, parameter_count: 100, model_size_bytes: 400, confusion_matrix: { labels: ['<b>', 'square'], matrix: [[3, 1], [1, 3]] }, per_class: [{ class: 'square', precision: 0.75, recall: 0.75, f1: 0.75, support: 4 }] },
    baseline_comparison: [{ name: 'Plain CNN', parameter_count: 50, model_size_bytes: 200, validation_accuracy: 0.5, test_accuracy: 0.5 }],
    final_retrain: { epochs_run: 3, exported: true, search_validation_accuracy: 0.5, validation_metrics: { accuracy: 0.9 }, test_metrics: { accuracy: 0.88 } },
    calibration_metrics: { evaluation_sample_count: 12, raw_metrics: { ece: 0.1 }, temperature_scaled_metrics: { ece: 0.05 } },
    robustness_metrics: { robustness_conditions: { clean: 0.75, 'noise@0.2': 0.5 } },
  },
}

describe('HTML report', () => {
  it('has every section, a chart and print styles', () => {
    const html = reportHtml(full)
    for (const title of titles) expect(html).toContain(`<h2>${title}</h2>`)
    expect(html).toContain('<svg')
    expect(html).toContain('@media print')
    expect(html).not.toContain('Not recorded for this run.')
    expect(html).not.toMatch(/https?:\/\//)
  })
  it('escapes user text', () => {
    const html = reportHtml(full)
    expect(html).not.toContain('<script>')
    expect(html).not.toContain('<b></')
    expect(html).toContain('&lt;script&gt;')
  })
  it('degrades cleanly for an old run', () => {
    const html = reportHtml({ ...base, result: null as any })
    for (const title of titles) expect(html).toContain(`<h2>${title}</h2>`)
    expect(html).toContain('Not recorded for this run.')
    expect(html).not.toContain('undefined')
  })
  it('includes the mean and spread of a seed group', () => {
    const html = groupReportHtml({ name: 'g', completed_count: 3, run_count: 3, split_seed: 1, aggregates: { test_accuracy: { mean: 0.5, std: 0.1, min: 0.4, max: 0.6, n: 3 } }, runs: [{ seed: 1, status: 'completed', test_accuracy: 0.5 }] })
    expect(html).toContain('50.0% ± 10.0%')
    expect(html).toContain('too few runs')
  })
  it('fills the snippet with size and classes', () => {
    const code = modelSnippet(32, 48, ['circle', 'square'])
    expect(code).toContain('32 x 48')
    expect(code).toContain('["circle","square"]')
  })
})
