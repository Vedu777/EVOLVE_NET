import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { diffConfig, metricDeltas, type MetricRow } from '../lib/diff'
import { percent } from '../lib/format'
import type { Experiment } from '../types'
import { ChartHint } from './Hint'
import { ResultSummary } from './ResultSummary'
import { LayerStack, useDesign } from './LayerStack'
import { PageTitle } from './ui'

const show = (row: MetricRow, value: number | null) => value === null ? 'n/a' : row.percent ? percent(value) : Number(value.toPrecision(4)).toLocaleString('en-US')
const change = (row: MetricRow) => row.delta === null ? 'n/a'
  : `${row.delta > 0 ? '+' : ''}${row.percent ? `${(row.delta * 100).toFixed(1)} points` : Number(row.delta.toPrecision(4)).toLocaleString('en-US')}`

function useRun(id: string, token: string | undefined) {
  const [run, setRun] = useState<Experiment>()
  useEffect(() => {
    setRun(undefined)
    if (!id) return
    let alive = true
    api<Experiment>(`/api/v1/experiments/${id}`, {}, token).then(value => { if (alive) setRun(value) }).catch(() => {})
    return () => { alive = false }
  }, [id, token])
  return run
}

function Corner({ run, side }: { run: Experiment; side: string }) {
  const design = useDesign(run.id), score = run.result?.final_test_metrics?.accuracy
  return <div className="corner"><LayerStack genome={design?.genome} size="100%"/><div><small>Run {side}</small><b>{run.name}</b><strong>{score == null ? 'No test score' : percent(score)}</strong>{score != null && <small>test accuracy</small>}</div></div>
}

export function Compare({ items, token }: { items: Experiment[]; token: string | undefined }) {
  const [params, setParams] = useSearchParams()
  const ids = [params.get('a') || '', params.get('b') || '']
  const a = useRun(ids[0], token), b = useRun(ids[1], token)
  const pick = (side: 'a' | 'b', value: string) => { const next = new URLSearchParams(params); next.set(side, value); setParams(next) }
  const config = a && b ? diffConfig(a.config, b.config) : []
  const otherDataset = a && b && a.dataset_id !== b.dataset_id
  return <><PageTitle eyebrow="WORKSPACE / COMPARE" title="Compare two runs" description="Settings and measured results side by side."/>
    <section className="panel dataset-form"><div className="form-row">{(['a', 'b'] as const).map((side, index) => <label key={side}>Run {side.toUpperCase()}<select value={ids[index]} onChange={event => pick(side, event.target.value)}><option value="">Choose a run</option>{items.map(item => <option key={item.id} value={item.id}>{item.name} ({item.status})</option>)}</select></label>)}</div></section>
    {a && b ? <>
      <section className="duel" aria-label="The two models"><Corner run={a} side="A"/><Corner run={b} side="B"/></section>
      {otherDataset && <div className="alert info">These runs used different datasets, so their scores cannot be compared directly.</div>}
      <section className="panel report-panel"><h2>What changed<ChartHint id="compare"/></h2>
        <div className="table-wrap"><table><thead><tr><th className="asIs">Measure</th><th className="asIs">Run A</th><th className="asIs">Run B</th><th className="asIs">B minus A</th></tr></thead><tbody>{metricDeltas(a.result, b.result).map(row => <tr key={row.label}><td>{row.label}</td><td>{show(row, row.a)}</td><td>{show(row, row.b)}</td><td>{change(row)}</td></tr>)}</tbody></table></div></section>
      <section className="panel report-panel"><h2>{config.filter(row => row.differs).length} settings differ</h2>
        <div className="table-wrap"><table><thead><tr><th className="asIs">Setting</th><th className="asIs">Run A</th><th className="asIs">Run B</th></tr></thead><tbody>{config.map(row => <tr key={row.key} className={row.differs ? 'selected-row' : ''}><td>{row.key.replaceAll('_', ' ')}</td><td>{row.a}</td><td>{row.b}</td></tr>)}</tbody></table></div></section>
      <div className="two-col"><ResultSummary experiment={a}/><ResultSummary experiment={b}/></div>
    </> : <div className="panel empty-state">Choose two runs to compare them.</div>}
  </>
}
