import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Experiment } from '../types'
import { percent } from '../lib/format'
import { ChartHint } from './Hint'
import { SummaryRow } from './ui'

const gigabytes = (bytes: number) => `${(bytes / 1024 ** 3).toFixed(2)} GB`

export function LiveProgress({ experiment }: { experiment: Experiment }) {
  if (experiment.status !== 'running' && experiment.status !== 'cancel_requested') return null
  const progress = experiment.progress || {}
  const scores: number[] = progress.candidate_accuracies || []
  return <section className="panel chart-panel"><div className="eyebrow">LIVE</div><h2>Running now<ChartHint id="live"/></h2>
    <div className="architecture-metrics">
      <SummaryRow label="Current candidate" value={progress.current_candidate || 'Starting'}/>
      <SummaryRow label="Epoch" value={progress.epoch ? `${progress.epoch} of ${progress.epochs_total}` : 'Waiting for the first epoch'}/>
      <SummaryRow label="Validation accuracy this epoch" value={progress.epoch_val_accuracy != null ? percent(progress.epoch_val_accuracy) : 'n/a'}/>
      {progress.gpu_memory_used_bytes != null && <SummaryRow label="GPU memory in use" value={`${gigabytes(progress.gpu_memory_used_bytes)} of ${gigabytes(progress.gpu_memory_total_bytes)}`}/>}
      {progress.gpu_utilization != null && <SummaryRow label="GPU busy" value={`${progress.gpu_utilization}%`}/>}
    </div>
    {scores.length > 0 && <><p className="chart-caption">Validation accuracy of each finished candidate, in the order they finished.</p><ResponsiveContainer width="100%" height={200}><LineChart data={scores.map((accuracy, index) => ({ candidate: index + 1, accuracy }))}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="candidate"/><YAxis domain={[0, 1]}/><Tooltip/><Line type="monotone" dataKey="accuracy" stroke="#8b7cff" name="Validation accuracy" isAnimationActive={false}/></LineChart></ResponsiveContainer></>}
  </section>
}
