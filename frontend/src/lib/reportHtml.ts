import type { ResultExperiment } from '../types'
import { compareSentence, meanWithSpread } from './comparison'
import { formatBytes, formatDuration, formatLatency, isNumber, percent } from './format'
import { rankedBadges } from './quality'
import { describeResult } from './summary'

type ReportExperiment = ResultExperiment & { id: string; name: string; algorithm: string; status: string; created_at: string }

export const escapeHtml = (value: unknown) => String(value ?? 'n/a').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!))

const style = `body{font:14px/1.5 system-ui,sans-serif;color:#1b1b22;background:#fff;max-width:860px;margin:32px auto;padding:0 20px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12px}th,td{border:1px solid #ddd;padding:5px 8px;text-align:left}th{background:#f4f3f8}
.muted{color:#666}svg{max-width:100%;height:auto}
@media print{body{margin:0;max-width:none}h2{break-after:avoid}table,svg{break-inside:avoid}}`

const fmt = (format: (n: number) => string, value: unknown) => isNumber(value) ? format(value) : 'n/a'
const count = (n: number) => n.toLocaleString('en-US')
const table = (head: unknown[], rows: unknown[][]) => `<table><thead><tr>${head.map(cell => `<th>${escapeHtml(cell)}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${escapeHtml(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table>`
const list = (items: string[]) => `<ul>${items.map(item => `<li>${escapeHtml(item)}</li>`).join('')}</ul>`
const missing = '<p class="muted">Not recorded for this run.</p>'
const section = (title: string, body: string) => `<section><h2>${title}</h2>${body || missing}</section>`
const page = (title: string, body: string) => `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${escapeHtml(title)}</title><style>${style}</style></head><body>${body}<p class="muted">Made by EVOLVE-NET. Use Print, then “Save as PDF”, for a PDF copy.</p></body></html>`

/** Validation accuracy of each candidate as dots, with the best so far as a line. */
function historyChart(scores: number[]) {
  if (!scores.length) return ''
  const x = (i: number) => 40 + (scores.length === 1 ? 0 : i * 560 / (scores.length - 1))
  const y = (v: number) => 170 - v * 160
  let best = 0
  const line = scores.map((score, i) => `${x(i)},${y(best = Math.max(best, score))}`).join(' ')
  return `<svg viewBox="0 0 620 195" role="img" aria-label="Validation accuracy of each candidate">${[0, .5, 1].map(v => `<line x1="40" x2="600" y1="${y(v)}" y2="${y(v)}" stroke="#ddd"/><text x="2" y="${y(v) + 4}" font-size="10">${percent(v, 0)}</text>`).join('')}<polyline points="${line}" fill="none" stroke="#6f4fd0" stroke-width="2"/>${scores.map((score, i) => `<circle cx="${x(i)}" cy="${y(score)}" r="3" fill="#e2582b"/>`).join('')}<text x="40" y="190" font-size="10">Candidates in the order tried. Dots: each score. Line: best so far.</text></svg>`
}

export function reportHtml(experiment: ReportExperiment) {
  const result = (experiment.result as any) || {}
  const config = experiment.config || {}
  const test = result.final_test_metrics || {}
  const description = describeResult(experiment)
  const badges = rankedBadges(experiment)
  const scores = (result.evaluations || []).map((item: any) => item.metrics?.validation_accuracy).filter(isNumber)
  const matrix = test.confusion_matrix
  const retrain = result.final_retrain
  const calibration = result.calibration_metrics
  const conditions = result.robustness_metrics?.robustness_conditions
  const best = (result.evaluations || []).find((item: any) => item.architecture_id === result.best_architecture_id)?.metrics || {}
  const baselines: any[] = result.baseline_comparison || []

  return page(experiment.name, [
    `<h1>${escapeHtml(experiment.name)}</h1><p class="muted">Experiment ${escapeHtml(experiment.id)} · ${escapeHtml(experiment.status)} · ${escapeHtml(experiment.created_at)}</p>`,
    section('Summary', description ? `<p><b>${escapeHtml(description.headline)}</b></p>${list(description.points)}` : ''),
    section('Quality labels and caveats', (badges.length ? list(badges.map(badge => `${badge.label}: ${badge.explanation}`)) : '') + (description ? `<p>${escapeHtml(description.caveats.join(' '))}</p>` : '')),
    section('Setup', table(['Setting', 'Value'], [['Images', result.dataset?.num_samples], ['Classes', (result.dataset?.classes || []).join(', ') || 'n/a'], ['Search strategy', experiment.algorithm], ['Candidates', config.evaluation_budget], ['Epochs per candidate', config.epochs], ['Optimizer', config.optimizer ? `${config.optimizer}, learning rate ${config.learning_rate}, schedule ${config.lr_scheduler}` : 'adam (default)'], ['Image size', `${config.input_height ?? '?'} × ${config.input_width ?? '?'}`], ['Batch size', config.batch_size]])),
    section('Search history', historyChart(scores)),
    section('Confusion matrix', matrix?.labels ? table(['Actual \\ Predicted', ...matrix.labels], matrix.matrix.map((row: number[], i: number) => [matrix.labels[i], ...row])) : ''),
    section('Scores for each class', test.per_class ? table(['Class', 'Precision', 'Recall', 'F1', 'Test images'], test.per_class.map((row: any) => [row.class, fmt(percent, row.precision), fmt(percent, row.recall), fmt(percent, row.f1), row.support])) : ''),
    section('Baseline comparison', baselines.length ? list(baselines.filter(row => !row.skipped).map(row => compareSentence(test.accuracy === undefined ? {} : { ...test, test_accuracy: test.accuracy }, row, test.sample_count)).filter((text): text is string => !!text)) + table(['Model', 'Parameters', 'Size', 'Validation', 'Test'], [['Found by the search', fmt(count, test.parameter_count), fmt(formatBytes, test.model_size_bytes), fmt(percent, best.validation_accuracy), fmt(percent, test.accuracy)], ...baselines.map(row => row.skipped ? [row.name, `Skipped. ${row.skipped}`, '', '', ''] : [row.name, fmt(count, row.parameter_count), fmt(formatBytes, row.model_size_bytes), fmt(percent, row.validation_accuracy), fmt(percent, row.test_accuracy)])]) : ''),
    section('Final retrain', retrain ? table(['Model', 'Validation', 'Test', 'Exported'], [['From the search', fmt(percent, retrain.search_validation_accuracy), fmt(percent, test.accuracy), retrain.exported ? 'No' : 'Yes'], [`Retrained (${retrain.epochs_run} epochs)`, fmt(percent, retrain.validation_metrics?.accuracy), fmt(percent, retrain.test_metrics?.accuracy), retrain.exported ? 'Yes' : 'No']]) : ''),
    section('Calibration', calibration ? table(['Measure', 'Value'], [['Validation images checked', calibration.evaluation_sample_count], ['Calibration error, raw', fmt(n => n.toFixed(4), calibration.raw_metrics?.ece)], ['Calibration error, temperature scaled', fmt(n => n.toFixed(4), calibration.temperature_scaled_metrics?.ece)]]) : ''),
    section('Robustness', conditions ? table(['Condition', 'Accuracy'], Object.entries(conditions).map(([name, value]) => [name, fmt(percent, value)])) : ''),
    section('Reproducibility', table(['Item', 'Value'], [['Random seed', config.seed], ['Data split seed', config.split_seed ?? config.seed], ['Dataset fingerprint', result.dataset?.dataset_fingerprint], ['Best architecture', result.best_architecture_id], ['PyTorch', test.pytorch_version], ['Python', test.python_version], ['CUDA', test.cuda_version], ['Hardware', test.gpu_model || test.cpu_model], ['Time per image', fmt(formatLatency, test.latency_median_seconds)], ['Search time', fmt(formatDuration, result.search_duration_seconds)]])),
  ].join(''))
}

const groupRows: [string, string, (n: number) => string][] = [
  ['validation_accuracy', 'Validation accuracy', percent], ['test_accuracy', 'Test accuracy', percent], ['latency_median_seconds', 'Time per image', formatLatency],
  ['parameter_count', 'Parameters', n => count(Math.round(n))], ['model_size_bytes', 'Model size', formatBytes], ['search_duration_seconds', 'Search time', formatDuration],
]

export function groupReportHtml(group: any) {
  return page(group.name, [
    `<h1>${escapeHtml(group.name)}</h1><p class="muted">${group.completed_count} of ${group.run_count} runs finished · data split seed ${escapeHtml(group.split_seed)}${group.completed_count < 5 ? ' · too few runs for strong claims' : ''}</p>`,
    section('Mean and spread', group.completed_count ? table(['Measure', 'Mean ± std', 'Lowest', 'Highest', 'Runs'], groupRows.filter(([key]) => group.aggregates[key]).map(([key, label, format]) => { const a = group.aggregates[key]; return [label, meanWithSpread(a, format), format(a.min), format(a.max), a.n] })) : ''),
    section('Results by seed', table(['Seed', 'Status', ...groupRows.map(row => row[1])], group.runs.map((run: any) => [run.seed, run.status, ...groupRows.map(([key, , format]) => fmt(format, run[key]))]))),
  ].join(''))
}

export function downloadHtml(filename: string, html: string) {
  const url = URL.createObjectURL(new Blob([html], { type: 'text/html' }))
  const link = document.createElement('a')
  link.href = url; link.download = filename; link.click()
  URL.revokeObjectURL(url)
}
