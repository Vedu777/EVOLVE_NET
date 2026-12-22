import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, ApiError } from '../api'
import { compareSentence } from '../lib/comparison'
import { formatBytes, formatDuration, formatLatency, isNumber, percent } from '../lib/format'
import type { Experiment } from '../types'
import { ChartHint } from './Hint'
import { SummaryRow } from './ui'

const show = (format: (n: number) => string, n: unknown) => isNumber(n) ? format(n) : 'n/a'
const count = (n: number) => n.toLocaleString('en-US')

function Baselines({ result }: { result: any }) {
  const rows = result.baseline_comparison
  if (!rows?.length) return null
  const test = result.final_test_metrics || {}
  const best = (result.evaluations || []).find((item: any) => item.architecture_id === result.best_architecture_id)?.metrics || {}
  const found = { name: 'Found by the search', parameter_count: test.parameter_count, model_size_bytes: test.model_size_bytes, latency_median_seconds: test.latency_median_seconds, validation_accuracy: best.validation_accuracy, test_accuracy: test.accuracy }
  return <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">SAME DATA, SAME TRAINING SETTINGS</div><h2>Comparison with simple baselines<ChartHint id="baseline"/></h2></div></div>
    {rows.filter((row: any) => !row.skipped).map((row: any) => <p className="muted" key={row.name}>{compareSentence(found, row, test.sample_count)}</p>)}
    <div className="table-wrap"><table><thead><tr><th>MODEL</th><th>PARAMETERS</th><th>SIZE</th><th>TIME PER IMAGE</th><th>VALIDATION</th><th>TEST</th><th>TRAINING TIME</th></tr></thead><tbody>
      {[found, ...rows].map((row: any) => row.skipped
        ? <tr key={row.name}><td>{row.name}</td><td colSpan={6}>Skipped. {row.skipped}</td></tr>
        : <tr key={row.name}><td>{row.name}</td><td>{show(count, row.parameter_count)}</td><td>{show(formatBytes, row.model_size_bytes)}</td><td>{show(formatLatency, row.latency_median_seconds)}</td><td>{show(percent, row.validation_accuracy)}</td><td>{show(percent, row.test_accuracy)}</td><td>{show(formatDuration, row.training_seconds)}</td></tr>)}
    </tbody></table></div></section>
}

function Retrain({ result }: { result: any }) {
  const retrain = result.final_retrain
  if (!retrain) return null
  const test = result.final_test_metrics || {}
  return <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">TRAINED AGAIN FROM SCRATCH</div><h2>Final retrain<ChartHint id="retrain"/></h2></div></div>
    <div className="table-wrap"><table><thead><tr><th>MODEL</th><th>VALIDATION</th><th>TEST</th><th>DOWNLOADS AND INFERENCE USE</th></tr></thead><tbody>
      <tr><td>From the search</td><td>{show(percent, retrain.search_validation_accuracy)}</td><td>{show(percent, test.accuracy)}</td><td>{retrain.exported ? 'No' : 'Yes'}</td></tr>
      <tr><td>Retrained ({retrain.epochs_run} of up to {retrain.epochs} epochs)</td><td>{show(percent, retrain.validation_metrics?.accuracy)}</td><td>{show(percent, retrain.test_metrics?.accuracy)}</td><td>{retrain.exported ? 'Yes' : 'No'}</td></tr>
    </tbody></table></div>
    <p className="chart-caption">{retrain.exported ? 'The retrained model scored higher on validation, so it is the one exported. The confusion matrix and wrong-prediction images above describe the search model.' : 'Retraining did not improve validation accuracy, so the model from the search is exported.'} The test score never decides which one is used.</p>
  </section>
}

export function RunExtras({ experiment, token, created }: { experiment: Experiment; token?: string; created: () => void }) {
  const navigate = useNavigate()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const result = (experiment.result || {}) as any
  const config = experiment.config || {}
  const test = result.final_test_metrics || {}
  async function rerun() {
    setBusy(true); setError('')
    const send = (query = '') => api<Experiment>(`/api/v1/experiments/${experiment.id}/rerun${query}`, { method: 'POST' }, token)
    try {
      let copy: Experiment
      try { copy = await send() } catch (e) {
        if (!(e instanceof ApiError && e.status === 409 && window.confirm(`${e.message}\n\nQueue the re-run anyway?`))) throw e
        copy = await send('?confirm=true')
      }
      created(); navigate(`/experiments/${copy.id}`)
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not queue the re-run') } finally { setBusy(false) }
  }
  return <>
    {experiment.status === 'completed' && <><Retrain result={result}/><Baselines result={result}/></>}
    <section className="panel report-panel">
      {experiment.group_id && <p className="muted"><Link to={`/groups/${experiment.group_id}`}>This run is part of a seed group. See all seeds.</Link></p>}
      <details><summary>Reproducibility</summary>
        <SummaryRow label="Random seed" value={String(config.seed ?? 'n/a')}/>
        <SummaryRow label="Data split seed" value={String(config.split_seed ?? config.seed ?? 'n/a')}/>
        <SummaryRow label="Dataset fingerprint" value={result.dataset?.dataset_fingerprint?.slice(0, 16) || 'n/a'}/>
        <SummaryRow label="PyTorch" value={test.pytorch_version || 'n/a'}/>
        <SummaryRow label="Python" value={test.python_version || 'n/a'}/>
        <SummaryRow label="CUDA" value={test.cuda_version || 'n/a'}/>
        <SummaryRow label="Worker hardware" value={test.gpu_model || test.cpu_model || 'n/a'}/>
        <p className="muted">Re-run queues the same settings and seeds. Small differences can remain between machines and library versions.</p>
      </details>
      <p><button type="button" className="button secondary" onClick={rerun} disabled={busy}>{busy ? 'Queuing…' : 'Re-run this exact experiment'}</button></p>
      {error && <div className="alert error">{error}</div>}
    </section>
  </>
}
