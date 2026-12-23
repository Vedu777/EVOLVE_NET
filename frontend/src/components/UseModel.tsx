import { useState } from 'react'
import { apiBlob } from '../api'
import { modelSnippet } from '../lib/modelSnippet'
import type { Experiment } from '../types'

export function UseModel({ experiment, token }: { experiment: Experiment; token?: string }) {
  const [note, setNote] = useState('')
  const [error, setError] = useState('')
  const result = (experiment.result || {}) as any
  if (experiment.status !== 'completed' || !result.artifacts?.best_checkpoint) return null
  const code = modelSnippet(experiment.config.input_height, experiment.config.input_width, result.dataset?.classes || [])
  async function copy() {
    try { await navigator.clipboard.writeText(code); setNote('Copied') } catch { setNote('Select the code and copy it by hand') }
  }
  async function download() {
    setError('')
    try {
      const url = URL.createObjectURL(await apiBlob(`/api/v1/experiments/${experiment.id}/export?format=bundle`, token))
      const link = document.createElement('a')
      link.href = url; link.download = `evolve-net-${experiment.id.slice(0, 8)}.zip`; link.click()
      URL.revokeObjectURL(url)
    } catch (e) { setError(e instanceof Error ? e.message : 'Download failed') }
  }
  return <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">ON YOUR OWN COMPUTER</div><h2>Use this model</h2></div></div>
    <p className="muted">The bundle has the trained weights and a small script. It needs only torch and Pillow, not this platform.</p>
    <pre className="mono">{code}</pre>
    <div className="export-actions"><button type="button" className="button secondary" onClick={download}>Download bundle</button><button type="button" className="button ghost" onClick={copy}>{note || 'Copy code'}</button></div>
    {error && <div className="alert error">{error}</div>}
  </section>
}
