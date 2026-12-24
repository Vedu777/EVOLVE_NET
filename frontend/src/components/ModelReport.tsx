import { Plot } from './Plot'
import { useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { CartesianGrid, ReferenceLine, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { formatBytes, formatLatency, isNumber, marginOfError, percent } from '../lib/format'
import { ConfusionMatrix } from './ConfusionMatrix'
import { ChartHint } from './Hint'
import { controllerStatus, referenceStatus, targetStatus, type Status } from '../lib/modelStatus'
import { SummaryRow } from './ui'

const targetNames: Record<string, string> = {
  validation_accuracy: 'Validation accuracy', validation_loss: 'Validation loss', latency_median_seconds: 'Latency',
  peak_cuda_memory_allocated_bytes: 'GPU memory', robustness_accuracy: 'Accuracy under noise',
}
const strategy = (name: string) => name.replaceAll('_', ' ')
const share = (value: unknown) => isNumber(value) ? percent(value) : 'n/a'
const decimal = (value: unknown, digits = 3) => isNumber(value) ? value.toFixed(digits) : 'n/a'

function amount(target: string, value: unknown) {
  if (!isNumber(value)) return 'n/a'
  if (target.includes('accuracy')) return percent(value)
  if (target.startsWith('latency')) return formatLatency(value)
  if (target.startsWith('peak')) return formatBytes(value)
  return value.toFixed(4)
}

function Badges({ items }: { items: Status[] }) {
  if (!items.length) return null
  return <div className="field-tags quality-badges">{items.map(item => <span key={item.id} className={item.warning ? 'warn' : ''}>{item.label}</span>)}</div>
}

const named = (data: { labels: string[]; matrix: number[][] }) => ({ ...data, labels: data.labels.map(strategy) })

function Controller({ data }: { data: any }) {
  if (data.status !== 'ok') return <div className="alert info">Meta-controller report unavailable. {data.reason}</div>
  const held = data.heldout, all = data.leave_one_group_out
  const fixed = Object.entries(held.fixed_strategy_regret || {}) as [string, number][]
  return <>
    <div className="alert error">Too few problems to conclude anything: the held-out set has {held.problem_count}{all ? `, and leave-one-out has ${all.classified_count} with a single best strategy (${all.tied_count} more were ties)` : ''}.</div>
    <h3 className="subheading">Original held-out test and leave-one-out<ChartHint id="regret"/></h3>
    <div className="table-wrap"><table><thead><tr><th>MEASURE</th><th>HELD-OUT ({held.problem_count})</th>{all && <th>LEAVE-ONE-OUT</th>}</tr></thead><tbody>
      <tr><td>Picked the best strategy</td><td>{share(held.accuracy)}</td>{all && <td>{share(all.accuracy)} of {all.classified_count}</td>}</tr>
      <tr><td>Macro F1</td><td>{share(held.macro_f1)}</td>{all && <td>{share(all.macro_f1)}</td>}</tr>
      <tr><td>Mean regret of the controller (lower is better)</td><td>{decimal(held.mean_regret, 4)}</td>{all && <td>{decimal(all.mean_regret.controller, 4)} over {all.problem_count}</td>}</tr>
      <tr><td>Mean regret of always using random search</td><td>{decimal(held.fixed_strategy_regret?.random_search, 4)}</td>{all && <td>{decimal(all.mean_regret.random_search, 4)}</td>}</tr>
      {all && <tr><td>Mean regret of picking at random</td><td>n/a</td><td>{decimal(all.mean_regret.random_guess, 4)}</td></tr>}
      {all && <tr><td>Accuracy of always guessing the most common strategy</td><td>n/a</td><td>{share(all.baseline_accuracy.majority_class)}</td></tr>}
    </tbody></table></div>
    {fixed.length > 0 && <p className="chart-caption">Held-out regret if one strategy were always used: {fixed.map(([name, value]) => `${strategy(name)} ${decimal(value, 4)}`).join(', ')}.</p>}
    {held.dynamic_checkpoints && <p className="chart-caption">Mid-search switching checkpoints: {share(held.dynamic_checkpoints.accuracy)} correct over {held.dynamic_checkpoints.context_count}.</p>}
    {[['Held-out problem', held], ['Leave-one-out', all]].map(([title, part]: any) => part && <ConfusionMatrix key={title} nested title={`${title}: strategy matrix`} eyebrow="BEST STRATEGY AGAINST CHOSEN STRATEGY" data={named(part.confusion_matrix)} perClass={part.per_class.map((row: any) => ({ ...row, class: strategy(row.class) }))} countLabel="PROBLEMS" hint={<ChartHint id="strategyMatrix"/>} />)}
  </>
}

function ErrorByGroup({ target, title, groups }: { target: string; title: string; groups?: Record<string, { sample_count: number; mae: number | null }> }) {
  if (!groups) return null
  const largest = Math.max(0, ...Object.values(groups).map(group => group.mae || 0))
  return <div><b>{title}</b>{['low', 'middle', 'high'].filter(key => groups[key]).map(key => <div className="prediction" key={key}><span>{key} ({groups[key].sample_count})</span><b>{amount(target, groups[key].mae)}</b><div className="progress-track"><span style={{ width: `${largest ? (groups[key].mae || 0) / largest * 100 : 0}%` }}/></div></div>)}</div>
}

function Surrogate({ data }: { data: any }) {
  const [target, setTarget] = useState('validation_accuracy')
  if (data.status !== 'ok') return <div className="alert info">Surrogate report unavailable. {data.reason}</div>
  const current = data.targets.find((row: any) => row.target === target)
  const points = current?.replay?.points || []
  const values = points.flatMap((point: any) => [point.actual, point.predicted])
  const range: [number, number] = values.length ? [Math.min(...values), Math.max(...values)] : [0, 1]
  return <>
    <div className="table-wrap"><table><thead><tr><th>PREDICTS</th><th>MODEL</th><th>HELD-OUT</th><th>R²</th><th>TYPICAL ERROR (MAE)</th><th>RMSE</th><th>RANK AGREEMENT</th><th>TOP 5 FOUND</th></tr></thead><tbody>
      {data.targets.map((row: any) => row.status !== 'trained'
        ? <tr key={row.target}><td>{targetNames[row.target]}</td><td colSpan={7}>Not trained ({row.sample_count ?? 0} samples)</td></tr>
        : <tr key={row.target}><td>{targetNames[row.target]}<Badges items={targetStatus(row)}/></td><td>{row.selected_model?.replaceAll('_', ' ')}</td><td>{row.heldout_count}</td><td>{decimal(row.recorded?.r2, 2)}</td><td>{amount(row.target, row.recorded?.mae)}</td><td>{amount(row.target, row.recorded?.rmse)}</td><td>{decimal(row.ranking?.spearman, 2)}</td><td>{share(row.ranking?.top_k_hit_rate)}</td></tr>)}
    </tbody></table></div>
    <p className="chart-caption">R² and errors are the ones recorded at training time. Rank agreement (1 is perfect, 0 is chance) and "top 5 found" compare designs within the same task, which is how the search uses the surrogate.</p>
    {data.replay_data_available ? <>
      <h3 className="subheading">Predicted against actual<ChartHint id="predicted"/></h3>
      <div className="review-controls"><select aria-label="Metric to plot" value={target} onChange={event => setTarget(event.target.value)}>{data.targets.filter((row: any) => row.replay?.points).map((row: any) => <option key={row.target} value={row.target}>{targetNames[row.target]}</option>)}</select></div>
      {points.length > 0 && <div className="chart"><Plot width="100%" height={310}><ScatterChart margin={{ top: 12, right: 25, bottom: 10, left: 20 }}><CartesianGrid stroke="var(--border)"/><XAxis type="number" dataKey="actual" name="Actual" domain={range} tickFormatter={value => amount(target, value)} stroke="var(--muted)" tick={{ fontSize: 11 }}/><YAxis type="number" dataKey="predicted" name="Predicted" domain={range} tickFormatter={value => amount(target, value)} stroke="var(--muted)" tick={{ fontSize: 11 }}/><Tooltip wrapperStyle={{outline:"none"}} formatter={(value: any) => amount(target, value)} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--border)' }}/><ReferenceLine segment={[{ x: range[0], y: range[0] }, { x: range[1], y: range[1] }]} stroke="var(--muted)" strokeDasharray="4 4"/><Scatter isAnimationActive={false} data={points} fill="var(--violet)" /></ScatterChart></Plot></div>}
      <p className="chart-caption">{points.length} held-out evaluations, using the saved model. The dashed line is a perfect prediction.</p>
      <h3 className="subheading">Where the error is larger<ChartHint id="errorBySize"/></h3>
      <div className="report-columns"><ErrorByGroup target={target} title="By network depth" groups={current?.error_by_depth}/><ErrorByGroup target={target} title="By channel width" groups={current?.error_by_channels}/></div>
    </> : <div className="alert info">The training records are not on this machine, so predicted-against-actual points cannot be shown.</div>}
    {data.limitations.map((note: string) => <p className="muted" key={note}>Limitation: {note}.</p>)}
  </>
}

function Reference({ data, inWorkspace }: { data: any; inWorkspace: boolean }) {
  if (!data.recorded) return <div className="alert info">Reference CNN report unavailable. {data.reason}</div>
  const run = data.replayed || data.recorded
  const margin = marginOfError(run.accuracy, run.sample_count)
  return <>
    <p><b>{percent(run.accuracy)} correct</b> ({run.correct_count} of {run.sample_count} unseen images{margin !== null && `, likely ${percent(run.accuracy)} ± ${percent(margin)}`}). Random guessing would be {percent(1 / data.classes.length, 0)}.</p>
    <div className={`alert ${data.status === 'reproduced' ? 'info' : 'error'}`}>{data.status === 'reproduced'
      ? `Reproduction check passed: replaying the saved model gave the recorded ${data.recorded.correct_count} of ${data.recorded.sample_count}.`
      : data.status === 'could_not_reproduce'
        ? `Could not reproduce: recorded ${data.recorded.correct_count} of ${data.recorded.sample_count}, replay gave ${run.correct_count} of ${run.sample_count}.`
        : `Artifacts not available on this machine. ${data.reason || ''} The recorded figures are shown.`}</div>
    <SummaryRow label="Model size" value={isNumber(data.model_size_bytes) ? formatBytes(data.model_size_bytes) : 'n/a'}/>
    <SummaryRow label="Parameters" value={data.parameter_count?.toLocaleString('en-US') || 'n/a'}/>
    <SummaryRow label="Time per image" value={isNumber(data.latency_median_seconds) ? `${formatLatency(data.latency_median_seconds)}${data.hardware ? ` on ${data.hardware}` : ''}` : 'n/a'}/>
    {inWorkspace && <p><Link to={`/experiments/${data.experiment_id}`}>Open the experiment this model came from</Link></p>}
    {data.replayed && <ConfusionMatrix nested data={data.replayed.confusion_matrix} perClass={data.replayed.per_class}/>}
  </>
}

function Pilot({ data }: { data: any }) {
  return <>
    <h3 className="subheading">AIDERv2 five-strategy pilot<ChartHint id="pilot"/></h3>
    <div className="alert info">{data.label} ({data.seed_count} seeds, {data.evaluation_budget} evaluations, {data.epochs} epoch, {data.max_batches} batches.)</div>
    <div className="table-wrap"><table><thead><tr><th>STRATEGY</th><th>MEAN TEST ACCURACY</th><th>SPREAD ACROSS SEEDS</th></tr></thead><tbody>{data.strategies.map((row: any) => <tr key={row.strategy}><td>{strategy(row.strategy)}</td><td>{percent(row.mean_test_accuracy)}</td><td>± {percent(row.std_test_accuracy)}</td></tr>)}</tbody></table></div>
  </>
}

export function ModelReport({ token, experimentIds }: { token?: string; experimentIds: string[] }) {
  const [report, setReport] = useState<any>()
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    setError('')
    api('/api/v1/system-models', {}, token).then(data => { if (active) setReport(data) }).catch(e => { if (active) setError(e instanceof Error ? e.message : 'Could not load the report') })
    return () => { active = false }
  }, [token])
  const card = (eyebrow: string, title: string, blurb: string, badges: Status[], body: ReactNode) => <section className="panel report-panel"><div className="panel-heading"><div><div className="eyebrow">{eyebrow}</div><h2>{title}</h2></div></div><p className="chart-caption">{blurb}</p><Badges items={badges}/>{body}</section>
  return <>
    <h2 className="report-title">Model report card</h2>
    {error && <div className="alert info">{error}</div>}
    {!error && !report && <div className="alert info">Loading the report…</div>}
    {report && <>
      <p className="muted">How well EVOLVE-NET's own trained models do. Generated {new Date(report.created_at).toLocaleString()}.</p>
      {report.stale && <div className="alert error">This report is stale: a model file has changed since it was generated. Run python scripts/evaluate_system_models.py again.</div>}
      {report.library_warning && <div className="alert info">{report.library_warning}</div>}
      {card('OUR MODEL A', 'Meta-controller', 'Picks the starting search strategy for a new problem.', controllerStatus(report.controller, report.stale), <Controller data={report.controller}/>)}
      {card('OUR MODEL B', 'Surrogate', 'Guesses how a candidate network will perform before it is trained.', report.stale ? [{ id: 'stale', label: 'Report out of date', warning: true }] : [], <Surrogate data={report.surrogate}/>)}
      {card('OUR MODEL C', 'Reference CNN', `The network found for the ${report.reference_cnn.dataset_name === 'dataset' ? 'AIDERv2 demonstration' : report.reference_cnn.dataset_name || 'AIDERv2'} images.`, referenceStatus(report.reference_cnn, report.stale), <><Reference data={report.reference_cnn} inWorkspace={experimentIds.includes(report.reference_cnn.experiment_id)}/>{report.pilot?.strategies?.length > 0 && <Pilot data={report.pilot}/>}</>)}
    </>}
  </>
}
