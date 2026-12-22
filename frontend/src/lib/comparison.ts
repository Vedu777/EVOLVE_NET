import { isNumber, marginOfError, percent } from './format'

type Model = { parameter_count?: number; model_size_bytes?: number; test_accuracy?: number }

/** One neutral sentence comparing the found model with a baseline trained the same way. */
export function compareSentence(found: Model, baseline: Model & { name: string }, testImages: number | undefined) {
  if (!isNumber(found.test_accuracy) || !isNumber(baseline.test_accuracy)) return null
  const parts: string[] = []
  if (isNumber(found.model_size_bytes) && isNumber(baseline.model_size_bytes) && found.model_size_bytes > 0 && baseline.model_size_bytes > 0) {
    const ratio = baseline.model_size_bytes / found.model_size_bytes
    parts.push(ratio >= 1.2 ? `${ratio.toFixed(1)}× smaller than` : ratio <= 1 / 1.2 ? `${(1 / ratio).toFixed(1)}× larger than` : 'about the same size as')
  }
  const difference = found.test_accuracy - baseline.test_accuracy
  const margin = testImages ? marginOfError(baseline.test_accuracy, testImages) : null
  const accuracy = margin === null || Math.abs(difference) <= margin
    ? `about the same test accuracy (${percent(found.test_accuracy)} against ${percent(baseline.test_accuracy)}, within the margin of error)`
    : `${(Math.abs(difference) * 100).toFixed(1)} points ${difference > 0 ? 'higher' : 'lower'} test accuracy`
  return `The found model is ${parts[0] ?? 'compared with'} the ${baseline.name}, with ${accuracy}.`
}

export function meanWithSpread(value: { mean: number; std: number | null } | undefined, format: (n: number) => string) {
  if (!value) return 'n/a'
  return value.std === null ? format(value.mean) : `${format(value.mean)} ± ${format(value.std)}`
}
