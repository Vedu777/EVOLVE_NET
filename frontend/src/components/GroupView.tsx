import { Plot } from './Plot'
import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { CartesianGrid, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { meanWithSpread } from '../lib/comparison'
import { formatBytes, formatDuration, formatLatency, isNumber, percent } from '../lib/format'
import { downloadHtml, groupReportHtml } from '../lib/reportHtml'
import { ChartHint } from './Hint'
import { PageTitle } from './ui'

const rows: [string, string, (n: number) => string][] = [
  ['validation_accuracy', 'Validation accuracy', percent], ['test_accuracy', 'Test accuracy', percent],
  ['latency_median_seconds', 'Time per image', formatLatency], ['parameter_count', 'Parameters', n => Math.round(n).toLocaleString('en-US')],
  ['model_size_bytes', 'Model size', formatBytes], ['search_duration_seconds', 'Search time', formatDuration],
]
const value = (format: (n: number) => string, n: unknown) => isNumber(n) ? format(n) : 'n/a'
const banner = (group: any) => `${meanWithSpread(group.aggregates.test_accuracy, percent)} test accuracy`

export function SeedGroups({ token }: { token?: string }) {
  const [groups, setGroups] = useState<any[]>([])
  useEffect(() => {
    let alive = true
    api<any>('/api/v1/experiment-groups', {}, token).then(data => { if (alive) setGroups(data.items) }).catch(() => { })
    return () => { alive = false }
  }, [token])
  if (!groups.length) return null
  return <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">REPEATED RUNS</div><h2>Seed groups</h2></div></div>
    <div className="table-wrap"><table><thead><tr><th>GROUP</th><th>STATUS</th><th>RUNS FINISHED</th><th>RESULT</th></tr></thead><tbody>
      {groups.map(group => <tr key={group.id}><td><Link to={`/groups/${group.id}`}>{group.name}</Link></td><td>{group.status}</td><td>{group.completed_count} of {group.run_count}</td><td>{group.completed_count ? banner(group) : 'n/a'}</td></tr>)}
    </tbody></table></div></section>
}

export function GroupView({ token }: { token?: string }) {
  const { id } = useParams()
  const [group, setGroup] = useState<any>()
  const [error, setError] = useState('')
  useEffect(() => {
    let alive = true
    const poll = () => api<any>(`/api/v1/experiment-groups/${id}`, {}, token).then(data => { if (alive) { setGroup(data); setError('') } }).catch(e => { if (alive) setError(e.message) })
    poll()
    const timer = setInterval(poll, 4000)
    return () => { alive = false; clearInterval(timer) }
  }, [id, token])
  async function cancel() {
    try { setGroup(await api<any>(`/api/v1/experiment-groups/${id}/cancel`, { method: 'POST' }, token)) } catch (e) { setError(e instanceof Error ? e.message : 'Could not cancel') }
  }
  if (!group) return <div className={error ? 'alert error' : 'panel empty-state'}>{error || 'Loading seed group…'}</div>
  const done = group.completed_count
  const points = group.runs.filter((run: any) => isNumber(run.test_accuracy)).map((run: any) => ({ seed: group.seeds.indexOf(run.seed) + 1, accuracy: run.test_accuracy }))
  const active = group.status === 'queued' || group.status === 'running'
  return <><PageTitle eyebrow="SEED GROUP" title={group.name} description="The same settings and data split, repeated with different random seeds." action={<div className="export-actions">{active && <button type="button" className="button secondary" onClick={cancel}>Cancel remaining runs</button>}<button type="button" className="button secondary" onClick={() => downloadHtml(`evolve-net-group-${group.id.slice(0, 8)}.html`, groupReportHtml(group))}>HTML report</button></div>}/>
    {error && <div className="alert error">{error}</div>}
    <section className="panel result-summary"><div className="eyebrow">ACROSS SEEDS</div>
      <h2>{done ? banner(group) : 'No finished runs yet'}</h2>
      <p className="muted">{done} of {group.run_count} runs finished ({group.status}).{done > 0 && done < group.run_count && ' Figures cover the finished runs only.'} The data split is fixed (seed {group.split_seed}), so differences come from search and training.</p>
      {done > 0 && done < 5 && <div className="field-tags quality-badges"><span className="warn">n = {done}, too few for strong claims</span></div>}
    </section>
    <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">EVERY RUN</div><h2>Results by seed<ChartHint id="seeds"/></h2></div></div>
      {points.length > 0 && <div className="chart"><Plot width="100%" height={310}><ScatterChart margin={{ top: 12, right: 25, bottom: 16, left: 8 }}><CartesianGrid stroke="var(--border)"/><XAxis type="number" dataKey="seed" name="Run" domain={[0.5, group.seeds.length + 0.5]} ticks={group.seeds.map((_: number, i: number) => i + 1)} tickFormatter={i => `seed ${group.seeds[i - 1]}`} stroke="var(--muted)" tick={{ fontSize: 11 }}/><YAxis type="number" dataKey="accuracy" name="Test accuracy" domain={[0, 1]} tickFormatter={n => percent(n, 0)} stroke="var(--muted)" tick={{ fontSize: 11 }}/><Tooltip wrapperStyle={{outline:"none"}} formatter={(n: any, name: any) => name === 'Run' ? `seed ${group.seeds[n - 1]}` : percent(n)} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--border)' }}/><Scatter isAnimationActive={false} data={points} fill="var(--violet)" /></ScatterChart></Plot></div>}
      <div className="table-wrap"><table><thead><tr><th>SEED</th><th>STATUS</th>{rows.map(([key, label]) => <th key={key}>{label.toUpperCase()}</th>)}</tr></thead><tbody>
        {group.runs.map((run: any) => <tr key={run.experiment_id}><td><Link to={`/experiments/${run.experiment_id}`}>{run.seed}</Link></td><td>{run.status}</td>{rows.map(([key, , format]) => <td key={key}>{value(format, run[key])}</td>)}</tr>)}
      </tbody></table></div>
    </section>
    {done > 0 && <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">SUMMARY</div><h2>Mean and spread<ChartHint id="spread"/></h2></div></div>
      <div className="table-wrap"><table><thead><tr><th>MEASURE</th><th>MEAN ± STD</th><th>LOWEST</th><th>HIGHEST</th><th>RUNS</th></tr></thead><tbody>
        {rows.filter(([key]) => group.aggregates[key]).map(([key, label, format]) => { const a = group.aggregates[key]; return <tr key={key}><td>{label}</td><td>{meanWithSpread(a, format)}</td><td>{format(a.min)}</td><td>{format(a.max)}</td><td>{a.n}</td></tr> })}
      </tbody></table></div></section>}
  </>
}
