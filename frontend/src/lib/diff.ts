import { isNumber } from './format'

export type ConfigRow = { key: string; a: string; b: string; differs: boolean }

// Bookkeeping that says nothing about how a run was set up.
const IGNORED = new Set(['name', 'retry_of', 'rerun_of', 'resume_from'])

const text = (value: unknown): string => value === undefined || value === null || value === '' ? 'not set'
  : typeof value === 'object' ? JSON.stringify(value) : String(value)

/** Every setting of two runs side by side, differing ones first. */
export function diffConfig(a: Record<string, unknown>, b: Record<string, unknown>): ConfigRow[] {
  return [...new Set([...Object.keys(a), ...Object.keys(b)])]
    .filter(key => !IGNORED.has(key))
    .map(key => ({ key, a: text(a[key]), b: text(b[key]), differs: text(a[key]) !== text(b[key]) }))
    .sort((left, right) => Number(right.differs) - Number(left.differs) || left.key.localeCompare(right.key))
}

export type MetricRow = { label: string; a: number | null; b: number | null; delta: number | null; percent: boolean }

export function metricDeltas(a: Record<string, any> | null | undefined, b: Record<string, any> | null | undefined): MetricRow[] {
  const read = (result: Record<string, any> | null | undefined) => {
    const test = result?.final_test_metrics || {}
    const best = (result?.evaluations || []).find((item: any) => item.architecture_id === result?.best_architecture_id)?.metrics || {}
    return { validation: best.validation_accuracy, test: test.accuracy, latency: test.latency_median_seconds, parameters: test.parameter_count, size: test.model_size_bytes, duration: result?.search_duration_seconds, evaluations: result?.evaluation_count }
  }
  const left: Record<string, unknown> = read(a), right: Record<string, unknown> = read(b)
  const fields: [string, string, boolean][] = [['validation', 'Validation accuracy', true], ['test', 'Test accuracy', true], ['latency', 'Time per image (seconds)', false], ['parameters', 'Parameters', false], ['size', 'Model size (bytes)', false], ['duration', 'Search time (seconds)', false], ['evaluations', 'Candidates evaluated', false]]
  return fields.map(([key, label, percent]) => {
    const x = isNumber(left[key]) ? left[key] as number : null
    const y = isNumber(right[key]) ? right[key] as number : null
    return { label, a: x, b: y, delta: x === null || y === null ? null : y - x, percent }
  })
}
