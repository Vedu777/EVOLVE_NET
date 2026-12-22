export const isNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`

export function formatBytes(bytes: number) {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`
  return `${Math.round(bytes)} bytes`
}

export function formatLatency(seconds: number) {
  const ms = seconds * 1000
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)} s`
  return `${ms < 10 ? ms.toFixed(2) : ms.toFixed(0)} ms`
}

export function formatDuration(seconds: number) {
  if (seconds < 60) return 'under a minute'
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `about ${minutes} min`
  const hours = seconds / 3600
  return `about ${hours < 10 ? hours.toFixed(1) : Math.round(hours)} hours`
}

/** Half-width of the 95% binomial confidence interval for an accuracy. */
export function marginOfError(accuracy: number, samples: number) {
  if (!(samples > 0)) return null
  return 1.96 * Math.sqrt((accuracy * (1 - accuracy)) / samples)
}
