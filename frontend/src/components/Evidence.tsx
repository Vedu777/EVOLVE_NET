import { Plot } from './Plot'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { CartesianGrid, ErrorBar, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { percent } from '../lib/format'
import type { Dataset, Experiment } from '../types'
import { BadgeChips } from './Badges'
import { ChartHint } from './Hint'
import { PageTitle, SummaryRow } from './ui'

type Interval = { n: number; mean: number | null; std: number | null; ci_low: number | null; ci_high: number | null }
type Strategy = Interval & { strategy: string; best: number; worst: number; best_seed: number; worst_seed: number; experiment_ids: string[] }
type Comparison = {
  run_count: number
  matched_settings: Record<string, number | null> | null
  strategies: Strategy[]
  pairs: { first: string; second: string; matched_seeds: number; difference: Interval; verdict: string }[]
  unmatched: { reason: string; run_count: number; strategies?: string[] }[]
}

const name = (strategy: string) => strategy.replaceAll('_', ' ')
const range = (value: Interval, show: (n: number) => string) => value.ci_low === null || value.ci_high === null ? 'insufficient data' : `${show(value.ci_low)} to ${show(value.ci_high)}`
const points = (value: number) => `${(value * 100).toFixed(1)} points`
const SETTINGS: [string, string][] = [['evaluation_budget', 'Candidates per run'], ['epochs', 'Epochs per candidate'], ['split_seed', 'Data split seed'], ['input_height', 'Image height'], ['input_width', 'Image width'], ['batch_size', 'Batch size'], ['max_batches', 'Batch cap']]

export function Evidence({ datasets, items, token }: { datasets: Dataset[]; items: Experiment[]; token: string | undefined }) {
  const [chosen, setChosen] = useState('')
  const datasetId = chosen || datasets[0]?.id || ''
  const [data, setData] = useState<Comparison>()
  const [error, setError] = useState('')
  useEffect(() => {
    setData(undefined); setError('')
    if (!datasetId) return
    let alive = true
    api<Comparison>(`/api/v1/analytics/strategy-comparison?dataset_id=${datasetId}`, {}, token).then(value => { if (alive) setData(value) }).catch(e => { if (alive) setError(e.message) })
    return () => { alive = false }
  }, [datasetId, token])
  const strategies = data?.strategies || []
  const plot = strategies.map((row, index) => ({ x: index, y: row.mean!, name: name(row.strategy), error: row.ci_low === null ? [0, 0] : [row.mean! - Math.max(0, row.ci_low), Math.min(1, row.ci_high!) - row.mean!] }))
  return <><PageTitle eyebrow="RESEARCH ANALYTICS / EVIDENCE" title="Does adaptive search help?" description="Compares search strategies only on runs with matching settings, and says so when the data is not enough." action={<Link to="/analytics" className="button ghost">Research analytics</Link>}/>
    <section className="panel dataset-form"><label>Dataset<select value={datasetId} onChange={event => setChosen(event.target.value)}>{datasets.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label></section>
    {error && <div className="alert error">{error}</div>}
    {data && !strategies.length && <div className="panel empty-state">No completed runs with a test score for this dataset yet. Use "Run on N seeds" with two or more strategies.</div>}
    {strategies.length > 0 && data?.matched_settings && <>
      {strategies.length < 2 && <div className="alert info">Only one strategy has matching runs, so there is nothing to compare yet. Run another strategy with the same settings and seeds.</div>}
      {!strategies.some(row => row.strategy === 'adaptive') && <div className="alert info">None of the matching runs used adaptive search, so this cannot yet say whether it helps.</div>}
      <section className="panel report-panel"><div className="eyebrow">TEST ACCURACY</div><h2>Strategies compared<ChartHint id="evidence"/></h2>
        <div className="table-wrap"><table><thead><tr><th>STRATEGY</th><th>SEEDS</th><th>MEAN</th><th>STD. DEV.</th><th>95% INTERVAL</th><th>BEST (SEED)</th><th>WORST (SEED)</th><th>CAUTIONS</th></tr></thead><tbody>{strategies.map(row => {
          const example = items.find(item => row.experiment_ids.includes(item.id))
          return <tr key={row.strategy}><td>{name(row.strategy)}</td><td>{row.n}</td><td>{percent(row.mean!)}</td><td>{row.std === null ? 'n/a' : points(row.std)}</td><td>{range(row, percent)}</td><td>{percent(row.best)} ({row.best_seed})</td><td>{percent(row.worst)} ({row.worst_seed})</td><td className="badge-cell">{example && <BadgeChips experiment={example} limit={2}/>}</td></tr>
        })}</tbody></table></div></section>
      <section className="panel chart-panel"><div className="eyebrow">HOW SURE ARE WE</div><h2>Mean test accuracy with 95% intervals<ChartHint id="intervals"/></h2><p className="chart-caption">Each dot is a strategy's average; the line through it is the interval. Strategies with fewer than three seeds have no line.</p>
        <div className="chart"><Plot width="100%" height={260}><ScatterChart margin={{ top: 12, right: 24, bottom: 10, left: 8 }}><CartesianGrid strokeDasharray="3 3"/><XAxis type="number" dataKey="x" domain={[-.5, Math.max(.5, strategies.length - .5)]} ticks={strategies.map((_, index) => index)} tickFormatter={(index: number) => plot[index]?.name || ''}/><YAxis type="number" dataKey="y" domain={[0, 1]} tickFormatter={(value: number) => `${Math.round(value * 100)}%`}/><Tooltip wrapperStyle={{outline:"none"}} formatter={(value: any, label: any) => [label === 'Mean accuracy' ? percent(Number(value)) : plot[Number(value)]?.name, label]}/><Scatter isAnimationActive={false} data={plot} dataKey="y" name="Mean accuracy" fill="var(--accent)" ><ErrorBar dataKey="error" direction="y" width={6} stroke="var(--accent)"/></Scatter></ScatterChart></Plot></div></section>
      {data.pairs.length > 0 && <section className="panel report-panel"><div className="eyebrow">SEED BY SEED</div><h2>Head to head<ChartHint id="pairs"/></h2>
        <div className="table-wrap"><table><thead><tr><th>PAIR</th><th>SHARED SEEDS</th><th>AVERAGE DIFFERENCE</th><th>95% INTERVAL</th><th>VERDICT</th></tr></thead><tbody>{data.pairs.map(pair => <tr key={`${pair.first}-${pair.second}`}><td>{name(pair.first)} minus {name(pair.second)}</td><td>{pair.matched_seeds}</td><td>{pair.difference.mean === null ? 'n/a' : points(pair.difference.mean)}</td><td>{range(pair.difference, points)}</td><td>{pair.verdict}</td></tr>)}</tbody></table></div></section>}
      <section className="panel report-panel"><div className="eyebrow">WHAT WAS KEPT THE SAME</div><h2>Matched settings</h2>
        <div className="architecture-metrics">{SETTINGS.map(([key, label]) => <SummaryRow key={key} label={label} value={data.matched_settings![key] === null ? 'not set' : String(data.matched_settings![key])}/>)}</div>
        {data.unmatched.length > 0 && <details className="help-details"><summary>{data.unmatched.reduce((sum, item) => sum + item.run_count, 0)} run(s) left out, and why</summary>{data.unmatched.map(item => <p key={item.reason}><b>{item.run_count} run(s){item.strategies ? ` of ${item.strategies.map(name).join(', ')}` : ''}:</b> {item.reason}.</p>)}</details>}
      </section>
    </>}
  </>
}
