import { useState } from 'react'
import { percent } from '../lib/format'
import { confusionFacts } from '../lib/summary'
import { ChartHint } from './Hint'

export type Matrix = { labels: string[]; matrix: number[][] }
export type ClassScore = { class: string; precision: number | null; recall: number | null; f1: number | null; support: number }

const score = (value: number | null) => value === null ? 'n/a' : percent(value)

export function ConfusionMatrix({ data, perClass }: { data: Matrix; perClass?: ClassScore[] }) {
  const [asPercent, setAsPercent] = useState(false)
  const mistake = confusionFacts(data)?.mistake
  return <section className="panel report-panel">
    <div className="panel-heading"><div><div className="eyebrow">TEST SET · ACTUAL AGAINST PREDICTED</div><h2>Confusion matrix<ChartHint id="confusion"/></h2></div>
      <button type="button" className="button secondary" aria-pressed={asPercent} onClick={() => setAsPercent(value => !value)}>{asPercent ? 'Show counts' : 'Show % of actual class'}</button></div>
    <p className="chart-caption">{mistake ? `Most common mistake: ${mistake.actual} predicted as ${mistake.predicted}, ${mistake.count} ${mistake.count === 1 ? 'time' : 'times'}.` : 'No mistakes on the test images.'}</p>
    <div className="table-wrap"><table className="confusion-table">
      <thead><tr><th>ACTUAL \ PREDICTED</th>{data.labels.map(label => <th key={label}>{label}</th>)}</tr></thead>
      <tbody>{data.matrix.map((row, i) => {
        const total = row.reduce((sum, n) => sum + n, 0)
        return <tr key={data.labels[i]}><th scope="row">{data.labels[i]}</th>{row.map((count, j) => {
          const share = total ? count / total : 0
          return <td key={data.labels[j]} className={i === j ? 'diagonal' : ''} style={{ background: `color-mix(in srgb, var(${i === j ? '--green' : '--red'}) ${Math.round(share * 55)}%, transparent)` }}>{asPercent ? total ? percent(share) : 'n/a' : count}</td>
        })}</tr>
      })}</tbody>
    </table></div>
    {perClass && <><h3 className="subheading">Scores for each class<ChartHint id="perClass"/></h3>
      <div className="table-wrap"><table><thead><tr><th>CLASS</th><th>PRECISION</th><th>RECALL</th><th>F1</th><th>TEST IMAGES</th></tr></thead>
        <tbody>{perClass.map(row => <tr key={row.class}><td>{row.class}</td><td>{score(row.precision)}</td><td>{score(row.recall)}</td><td>{score(row.f1)}</td><td>{row.support}</td></tr>)}</tbody></table></div></>}
  </section>
}
