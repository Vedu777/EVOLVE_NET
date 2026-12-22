import type { ResultExperiment } from '../types'
import { formatBytes, formatLatency, isNumber, marginOfError, percent } from './format'

export type ResultDescription = { headline: string; points: string[]; caveats: string[] }

/** Most frequent off-diagonal cell and weakest class from a confusion matrix, when one was recorded. */
export function confusionFacts(matrix: { labels?: string[]; matrix?: number[][] } | undefined) {
  const labels = matrix?.labels, rows = matrix?.matrix
  if (!labels?.length || rows?.length !== labels.length) return null
  let weakest: { label: string; recall: number } | null = null
  let mistake: { actual: string; predicted: string; count: number } | null = null
  rows.forEach((row, i) => {
    const total = row.reduce((sum, n) => sum + n, 0)
    if (total > 0) {
      const recall = row[i] / total
      if (!weakest || recall < weakest.recall) weakest = { label: labels[i], recall }
    }
    row.forEach((count, j) => {
      if (i !== j && count > 0 && (!mistake || count > mistake.count)) mistake = { actual: labels[i], predicted: labels[j], count }
    })
  })
  return { weakest: weakest as { label: string; recall: number } | null, mistake: mistake as { actual: string; predicted: string; count: number } | null }
}

function comparedWithChance(accuracy: number, chance: number, margin: number) {
  if (accuracy - margin <= chance) return 'close to random guessing'
  return (accuracy - chance) / (1 - chance) < 0.5 ? 'modestly above random guessing' : 'well above random guessing'
}

export function describeResult(experiment: ResultExperiment): ResultDescription | null {
  const result = experiment.result as any
  const test = result?.final_test_metrics
  if (!test || !isNumber(test.accuracy)) return null
  const samples: number | undefined = isNumber(test.sample_count) && test.sample_count > 0 ? test.sample_count : undefined
  const classes: string[] = result.dataset?.classes || []
  const classCount: number | undefined = result.dataset?.num_classes || classes.length || undefined
  const margin = samples ? marginOfError(test.accuracy, samples)! : null
  const chance = classCount && classCount > 1 ? 1 / classCount : null

  const headline = `Best model: ${percent(test.accuracy)} correct${samples ? ` on ${samples.toLocaleString('en-US')} unseen images` : ' on unseen images'}${chance ? ` (random guessing would be ${percent(chance, 0)})` : ''}.`
  const points: string[] = []
  if (chance && margin !== null) points.push(`That is ${comparedWithChance(test.accuracy, chance, margin)}. With ${samples!.toLocaleString('en-US')} test images the true figure is likely ${percent(test.accuracy)} ± ${percent(margin)}.`)

  const size = isNumber(test.model_size_bytes) ? formatBytes(test.model_size_bytes) : null
  const params = isNumber(test.parameter_count) ? `${test.parameter_count.toLocaleString('en-US')} parameters` : null
  if (size || params) points.push(`The model is ${[size, params && `${params}`].filter(Boolean).join(' with ')}.`)

  const latency = isNumber(test.latency_median_seconds) ? test.latency_median_seconds : null
  if (latency !== null) {
    const hardware = test.device === 'cuda' ? test.gpu_model || 'the GPU' : test.device === 'cpu' ? 'the CPU' : 'the worker'
    points.push(`It classifies one image in about ${formatLatency(latency)} on ${hardware}.`)
  }

  const facts = confusionFacts(test.confusion_matrix)
  if (facts?.weakest) points.push(`Its weakest class is ${facts.weakest.label}: it finds ${percent(facts.weakest.recall, 0)} of them.`)
  if (facts?.mistake) points.push(`The most common mistake is ${facts.mistake.actual} labeled as ${facts.mistake.predicted} (${facts.mistake.count} times).`)

  const retrain = result.final_retrain
  if (retrain?.exported && isNumber(retrain.test_metrics?.accuracy)) points.push(`The model you download was retrained afterwards and scores ${percent(retrain.test_metrics.accuracy)} on the test images.`)

  const caveats = ['These numbers describe this dataset and this run only.']
  if (!samples) caveats.push('The number of test images was not recorded.')
  return { headline, points, caveats }
}
